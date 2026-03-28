"""v5_diagnostics.py — Project 2293 / watermark decode diagnostic kit.

Works with:
  phone_video_decode_pipeline_v5_stream.py  (source-of-truth pipeline)
  runner_batch_v9_final.py
  fixed_quad.json
  session_manifest.json
  phone_video.mp4

Does NOT require --screen-segmentation-py.  screen_segmentation_v3_static_final.py
is NOT compatible with the v5 API and must never be passed here.

Diagnostic stages
-----------------
  1. pix_fmt / codec inspection
  2. channel statistics on in-memory rectified frames
  3. leader detection + coarse sync (with wide no-leader fallback)
  4. fine sync + micro-search by preamble
  5. channel permutation diagnostic (6 BGR permutations)
  6. quad quality check via run_quad_refine_search (no external seg module)
  7. summary, verdict, CSV / JSON artefacts

All artefacts are written to:
  output_dir/debug/         ← per-stage CSVs, PNGs, JSON
  output_dir/reports/sync/  ← sync CSVs and plots (written by pipeline functions)
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VERSION = "5.1.0"
DEFAULT_BITS: Tuple[int, ...] = (35, 64, 128, 256)
DEFAULT_LEADER_MODE = "black"


# ============================================================
# Logging / JSON helpers
# ============================================================

def log(msg: str, verbose: bool = True) -> None:
    if not verbose:
        return
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def to_jsonable(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if dataclasses.is_dataclass(obj):
        return {k: to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    return str(obj)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_jsonable(data), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ============================================================
# Config dataclasses
# ============================================================

@dataclass
class DiagnosticConfig:
    phone_video: Path
    fixed_quad_json: Path
    session_manifest_json: Path
    runner_py: Path
    pipeline_py: Path
    output_dir: Path
    target_width: int = 1920
    target_height: int = 1080
    bits_list: Tuple[int, ...] = DEFAULT_BITS
    leader_mode: str = DEFAULT_LEADER_MODE
    verbose: bool = True

    # Extra videos to include in the pix_fmt/codec inspection.
    inspect_videos: List[Path] = field(default_factory=list)

    # Channel stats
    channel_stats_max_sec: float = 20.0
    channel_stats_samples: int = 8

    # Leader / sync (mirrors SyncConfig fields)
    leader_scan_max_sec: float = 20.0
    leader_sample_fps: float = 5.0
    black_leader_threshold: float = 0.55
    black_leader_min_run_sec: float = 1.0
    green_leader_threshold: float = 0.30
    green_leader_min_run_sec: float = 1.0

    coarse_search_range_sec: float = 6.0
    coarse_search_step_sec: float = 0.25
    coarse_match_window_sec: float = 5.0
    coarse_match_sample_count: int = 6
    coarse_match_downscale_w: int = 320
    coarse_match_downscale_h: int = 180
    noleader_scan_step_sec: float = 1.0

    fine_search_range_sec: float = 1.5
    fine_search_step_sec: float = 0.20
    micro_search_range_sec: float = 0.60
    micro_search_step_sec: float = 0.05
    pilot_max_frames: int = 2500

    # Quad quality: run_quad_refine_search on the pilot segment
    # Uses the pipeline's default QuadRefineConfig (±6px dx/dy, ±0.75% scale, ±2px skew).
    # max_candidates caps how many candidates are evaluated.
    quad_refine_max_candidates: int = 75
    quad_refine_pilot_max_frames: int = 1500


@dataclass
class DiagnosticVerdict:
    level: str                                    # "ok" | "warning" | "critical"
    summary: str
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)


@dataclass
class DiagnosticRunResult:
    config: DiagnosticConfig
    output_debug_dir: Path
    pixfmt_csv: Path
    channel_stats_csv: Path
    channel_diag_csv: Path
    leader_scan_csv: Path
    coarse_sync_csv: Path
    fine_sync_csv: Path
    micro_sync_csv: Path
    quad_probe_csv: Path
    summary_json: Path
    summary_csv: Path
    verdict: DiagnosticVerdict


# ============================================================
# Pipeline module loader
# ============================================================

def import_module_from_path(module_name: str, module_path: Path):
    p = Path(module_path)
    spec = importlib.util.spec_from_file_location(module_name, str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {p}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# ============================================================
# Input validation
# ============================================================

def ensure_inputs(cfg: DiagnosticConfig) -> None:
    required = {
        "phone_video": cfg.phone_video,
        "fixed_quad_json": cfg.fixed_quad_json,
        "session_manifest_json": cfg.session_manifest_json,
        "runner_py": cfg.runner_py,
        "pipeline_py": cfg.pipeline_py,
    }
    missing = {k: str(v) for k, v in required.items() if not Path(v).exists()}
    if missing:
        raise FileNotFoundError(
            "Required inputs not found:\n"
            + json.dumps(missing, ensure_ascii=False, indent=2)
        )


def prepare_debug_dir(output_dir: Path) -> Path:
    debug_dir = Path(output_dir) / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / "reports" / "sync").mkdir(parents=True, exist_ok=True)
    return debug_dir


# ============================================================
# Pipeline config builders
# ============================================================

def build_pipe_configs(cfg: DiagnosticConfig, pipe_mod):
    """Construct PipelineConfig, SyncConfig, DecodeConfig from DiagnosticConfig.

    All SyncConfig fields including noleader_scan_step_sec are forwarded.
    No seg module is passed — the pipeline uses its internal fallback geometry.
    """
    pipe_cfg = pipe_mod.PipelineConfig(
        phone_video=cfg.phone_video,
        fixed_quad_json=cfg.fixed_quad_json,
        session_manifest_json=cfg.session_manifest_json,
        runner_py=cfg.runner_py,
        output_dir=cfg.output_dir,
        screen_segmentation_py=None,            # never use external seg module
        target_width=cfg.target_width,
        target_height=cfg.target_height,
        bits_list=tuple(int(x) for x in cfg.bits_list),
        leader_mode=cfg.leader_mode,
        verbose=cfg.verbose,
    )
    sync_cfg = pipe_mod.SyncConfig(
        leader_scan_max_sec=cfg.leader_scan_max_sec,
        leader_sample_fps=cfg.leader_sample_fps,
        black_leader_threshold=cfg.black_leader_threshold,
        black_leader_min_run_sec=cfg.black_leader_min_run_sec,
        green_leader_threshold=cfg.green_leader_threshold,
        green_leader_min_run_sec=cfg.green_leader_min_run_sec,
        coarse_search_range_sec=cfg.coarse_search_range_sec,
        coarse_search_step_sec=cfg.coarse_search_step_sec,
        coarse_match_window_sec=cfg.coarse_match_window_sec,
        coarse_match_sample_count=cfg.coarse_match_sample_count,
        coarse_match_downscale_w=cfg.coarse_match_downscale_w,
        coarse_match_downscale_h=cfg.coarse_match_downscale_h,
        noleader_scan_step_sec=cfg.noleader_scan_step_sec,     # patched field
        fine_search_range_sec=cfg.fine_search_range_sec,
        fine_search_step_sec=cfg.fine_search_step_sec,
        micro_search_range_sec=cfg.micro_search_range_sec,
        micro_search_step_sec=cfg.micro_search_step_sec,
        pilot_max_frames=cfg.pilot_max_frames,
    )
    decode_cfg = pipe_mod.DecodeConfig(max_frames_decode=None)
    return pipe_cfg, sync_cfg, decode_cfg


def build_refine_config(cfg: DiagnosticConfig, pipe_mod):
    """Construct a QuadRefineConfig for the diagnostic quad quality check.

    Uses pipeline defaults for the search grid; overrides max_candidates and
    pilot_max_frames from DiagnosticConfig to keep the diagnostic fast.
    """
    return pipe_mod.QuadRefineConfig(
        enable_quad_refine=True,
        max_candidates=cfg.quad_refine_max_candidates,
        pilot_bits=35,
        pilot_max_frames=cfg.quad_refine_pilot_max_frames,
    )


# ============================================================
# Stage 1: pix_fmt / codec inspection
# ============================================================

def inspect_videos(
    cfg: DiagnosticConfig,
    pipe_mod,
    segments: Sequence[Any],
    debug_dir: Path,
) -> Tuple[pd.DataFrame, Path]:
    """Probe codec and pixel format for phone_video and all segment src_mp4s."""
    rows: List[Dict[str, Any]] = []
    seen: Dict[str, Path] = {"phone_video": Path(cfg.phone_video)}
    for extra in cfg.inspect_videos:
        seen[f"extra::{Path(extra).name}"] = Path(extra)
    for seg in segments:
        src = getattr(seg, "src_mp4", None)
        if src is not None and Path(src).exists():
            seen[f"segment_src_bits{int(seg.bits)}"] = Path(src)

    for label, path in seen.items():
        try:
            meta = pipe_mod.probe_video(path)
            rows.append({
                "label": label,
                "path": str(path),
                "width": meta.width,
                "height": meta.height,
                "fps": meta.fps,
                "pix_fmt": meta.pix_fmt,
                "codec_name": meta.codec_name,
                "duration": meta.duration,
                "frame_count": meta.frame_count,
                "warning_gbrp": bool(str(meta.pix_fmt).lower() == "gbrp"),
                "warning_rgb_codec": bool(
                    str(meta.codec_name).lower() in {"h264rgb", "libx264rgb"}
                ),
            })
        except Exception as exc:
            rows.append({
                "label": label,
                "path": str(path),
                "error": str(exc),
                "warning_gbrp": False,
                "warning_rgb_codec": False,
            })

    df = pd.DataFrame(rows)
    out_csv = debug_dir / "pixfmt_codec_report.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return df, out_csv


# ============================================================
# Stage 2: channel statistics
# ============================================================

def make_sample_times(duration: float, max_sec: float, n: int) -> List[float]:
    dur = max(0.0, min(float(duration), float(max_sec)))
    if dur <= 0.25:
        return [0.0]
    if n <= 1:
        return [min(0.5, dur)]
    start = min(0.5, dur)
    end = max(start, dur - 0.5)
    return [float(x) for x in np.linspace(start, end, num=n)]


def collect_channel_stats(
    cfg: DiagnosticConfig,
    pipe_mod,
    H: np.ndarray,
    video_meta: Any,
    debug_dir: Path,
) -> Tuple[pd.DataFrame, Path, Path]:
    """Sample rectified frames and compute per-channel mean/std + leader scores."""
    rows: List[Dict[str, Any]] = []
    times = make_sample_times(
        video_meta.duration, cfg.channel_stats_max_sec, cfg.channel_stats_samples
    )
    for t_sec in times:
        try:
            frame = pipe_mod.read_rectified_frame_at_time(
                cfg.phone_video, H, cfg.target_width, cfg.target_height, t_sec
            )
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rows.append({
                "t_sec": float(t_sec),
                "b_mean": float(frame[:, :, 0].mean()),
                "g_mean": float(frame[:, :, 1].mean()),
                "r_mean": float(frame[:, :, 2].mean()),
                "b_std": float(frame[:, :, 0].std()),
                "g_std": float(frame[:, :, 1].std()),
                "r_std": float(frame[:, :, 2].std()),
                "gray_mean": float(gray.mean()),
                "gray_std": float(gray.std()),
                "black_score": float(pipe_mod.black_leader_score(frame)),
                "green_score": float(pipe_mod.green_leader_score(frame)),
                "error": "",
            })
        except Exception as exc:
            rows.append({"t_sec": float(t_sec), "error": str(exc)})

    df = pd.DataFrame(rows)
    csv_path = debug_dir / "channel_statistics.csv"
    plot_path = debug_dir / "channel_statistics.png"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    try:
        clean = df[df["error"].fillna("") == ""]
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        axes[0].plot(clean["t_sec"], clean["b_mean"], "o-", label="B mean")
        axes[0].plot(clean["t_sec"], clean["g_mean"], "o-", label="G mean")
        axes[0].plot(clean["t_sec"], clean["r_mean"], "o-", label="R mean")
        axes[0].set_ylabel("channel mean")
        axes[0].set_title("Rectified frame channel means (in-memory, no intermediate export)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        axes[1].plot(clean["t_sec"], clean["black_score"], "o-", label="black_score")
        axes[1].plot(clean["t_sec"], clean["green_score"], "o-", label="green_score")
        axes[1].set_xlabel("time, sec")
        axes[1].set_ylabel("score")
        axes[1].set_title("Black / green leader scores on sampled rectified frames")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(str(plot_path), dpi=160, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        plt.close("all")

    return df, csv_path, plot_path


# ============================================================
# Stage 3: leader plots
# ============================================================

def save_leader_plot(
    leader_df: pd.DataFrame,
    leader_runs: Sequence[Any],
    out_png: Path,
    leader_mode: str,
) -> None:
    if leader_df.empty:
        return
    try:
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(
            leader_df["t"], leader_df["leader_score"],
            alpha=0.35, label="leader_score",
        )
        ax.plot(
            leader_df["t"], leader_df["leader_score_smooth"],
            linewidth=2.0, label="leader_score_smooth",
        )
        for run in leader_runs:
            ax.axvspan(float(run.start_sec), float(run.end_sec), alpha=0.15)
        ax.set_xlabel("time, sec")
        ax.set_ylabel("leader score")
        ax.set_title(f"Leader detection ({leader_mode})")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(str(out_png), dpi=160, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        plt.close("all")


# ============================================================
# Stage 5: channel permutation plot
# ============================================================

def save_channel_perm_plot(channel_df: pd.DataFrame, out_png: Path) -> None:
    if channel_df.empty:
        return
    try:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(
            channel_df["label"].astype(str),
            channel_df["preamble_corr"].astype(float),
        )
        ax.set_ylabel("preamble_corr")
        ax.set_title("Channel permutation diagnostic (6 BGR permutations)")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(str(out_png), dpi=160, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        plt.close("all")


# ============================================================
# Stage 6: quad quality check — native, no external seg module
# ============================================================

def run_quad_quality_check_native(
    cfg: DiagnosticConfig,
    pipe_mod,
    runner_mod,
    fixed_quad: Any,
    video_meta: Any,
    pilot_seg: Any,
    best_t0: float,
    refine_cfg: Any,
    decode_cfg: Any,
    debug_dir: Path,
) -> Tuple[Dict[str, Any], Path, Optional[Path]]:
    """Quad quality check that requires no external segmentation module.

    Runs two complementary measurements:

    (a) Temporal stability scan: samples N=quad_refine_pilot_max_frames worth
        of early frames via the fixed quad homography and measures how stable
        the rectified image is (edge density std, consecutive edge map correlation).
        A well-estimated quad on a static scene → high correlation, low variance.

    (b) Decode-based quality: calls run_quad_refine_search on the pilot segment
        with the fixed quad as the base.  Outputs the best preamble_corr and
        raw_ber_before for the ±dx/±dy/±scale/±skew neighbourhood.  This is the
        direct decode-relevant quad quality metric.

    Returns a dict whose keys are consumed by build_verdict and the summary CSV.
    """
    H_fixed = pipe_mod.compute_homography_any(fixed_quad, cfg.target_width, cfg.target_height)

    # ── (a) Temporal stability ──────────────────────────────────────────────
    stability_rows: List[Dict[str, Any]] = []
    probe_times = make_sample_times(
        min(video_meta.duration, float(cfg.quad_refine_pilot_max_frames) / max(video_meta.fps, 1.0)),
        min(video_meta.duration, 30.0),
        min(20, cfg.quad_refine_pilot_max_frames // 100 + 1),
    )
    edge_maps_list: List[np.ndarray] = []
    for t_sec in probe_times:
        try:
            frame = pipe_mod.read_rectified_frame_at_time(
                cfg.phone_video, H_fixed, cfg.target_width, cfg.target_height, t_sec
            )
            em = pipe_mod.edge_map(frame, 320, 180).astype(np.float32)
            gray_mean = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
            edge_density = float((em > 0).mean())
            stability_rows.append({
                "t_sec": float(t_sec),
                "gray_mean": gray_mean,
                "edge_density": edge_density,
            })
            edge_maps_list.append(em)
        except Exception as exc:
            stability_rows.append({"t_sec": float(t_sec), "error": str(exc)})

    stab_df = pd.DataFrame(stability_rows)
    stab_csv = debug_dir / "quad_stability_probe.csv"
    stab_df.to_csv(stab_csv, index=False, encoding="utf-8-sig")

    gray_mean_std = float("nan")
    edge_density_std = float("nan")
    consecutive_corr_mean = float("nan")
    consecutive_corr_min = float("nan")
    if not stab_df.empty and "gray_mean" in stab_df.columns:
        clean = stab_df[stab_df.get("error", pd.Series([""] * len(stab_df))).fillna("") == ""]
        if not clean.empty:
            gray_mean_std = float(clean["gray_mean"].std())
            edge_density_std = float(clean["edge_density"].std())
    if len(edge_maps_list) >= 2:
        corrs = [
            float(pipe_mod.corrcoef_flat(edge_maps_list[i], edge_maps_list[i + 1]))
            for i in range(len(edge_maps_list) - 1)
        ]
        consecutive_corr_mean = float(np.mean(corrs)) if corrs else float("nan")
        consecutive_corr_min = float(np.min(corrs)) if corrs else float("nan")

    stability_ok = (
        not math.isnan(consecutive_corr_mean)
        and consecutive_corr_mean >= 0.70
        and not math.isnan(edge_density_std)
        and edge_density_std <= 0.05
    )

    # ── (b) Decode-based quad refinement ────────────────────────────────────
    refine_result = None
    refine_table_csv: Optional[Path] = None
    refine_err = ""
    quad_refine_dir = debug_dir / "quad_refine"
    quad_refine_dir.mkdir(parents=True, exist_ok=True)
    try:
        refine_result = pipe_mod.run_quad_refine_search(
            runner_mod=runner_mod,
            phone_video=cfg.phone_video,
            base_quad=fixed_quad,
            target_width=cfg.target_width,
            target_height=cfg.target_height,
            video_meta=video_meta,
            pilot_seg=pilot_seg,
            best_t0=best_t0,
            refine_cfg=refine_cfg,
            decode_cfg=decode_cfg,
            out_dir=quad_refine_dir,
            verbose=cfg.verbose,
        )
        if refine_result.table_csv:
            refine_table_csv = Path(refine_result.table_csv)
    except Exception as exc:
        refine_err = str(exc)
        log(f"[diag/quad] run_quad_refine_search failed: {exc}", cfg.verbose)

    best_preamble_corr = (
        float(refine_result.best_preamble_corr)
        if refine_result is not None and refine_result.best_preamble_corr is not None
        else float("nan")
    )
    best_raw_ber = (
        float(refine_result.best_raw_ber_before)
        if refine_result is not None and refine_result.best_raw_ber_before is not None
        else float("nan")
    )
    best_quad_from_refine = (
        refine_result.best_quad if refine_result is not None else fixed_quad
    )
    quad_shifted = (
        refine_result.enabled
        and refine_result.best_quad != fixed_quad
        if refine_result is not None
        else False
    )

    # ── Plot: stability + refine summary ─────────────────────────────────────
    metrics_plot: Optional[Path] = debug_dir / "quad_quality_summary.png"
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Left: temporal stability metrics
        labels_stab = ["gray_mean_std", "edge_density_std", "consec_corr_mean"]
        values_stab = [
            gray_mean_std if not math.isnan(gray_mean_std) else 0.0,
            edge_density_std if not math.isnan(edge_density_std) else 0.0,
            consecutive_corr_mean if not math.isnan(consecutive_corr_mean) else 0.0,
        ]
        axes[0].bar(labels_stab, values_stab)
        axes[0].set_title("Temporal stability of fixed quad rectification")
        axes[0].grid(True, axis="y", alpha=0.3)

        # Right: refine candidate scatter if we have the CSV
        if refine_table_csv is not None and refine_table_csv.exists():
            try:
                rdf = pd.read_csv(refine_table_csv)
                axes[1].scatter(
                    rdf["preamble_corr"].astype(float),
                    rdf["raw_ber_before"].astype(float),
                    s=16, alpha=0.7,
                )
                if not math.isnan(best_preamble_corr):
                    axes[1].axvline(best_preamble_corr, color="red", linestyle="--", alpha=0.7,
                                    label=f"best={best_preamble_corr:.3f}")
                    axes[1].legend()
            except Exception:
                axes[1].text(0.5, 0.5, "refine data unavailable", ha="center", transform=axes[1].transAxes)
        else:
            axes[1].text(0.5, 0.5, "refine data unavailable", ha="center", transform=axes[1].transAxes)
        axes[1].set_xlabel("preamble_corr")
        axes[1].set_ylabel("raw_ber_before")
        axes[1].set_title("Quad refine candidate decode quality")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(str(metrics_plot), dpi=160, bbox_inches="tight")
        plt.close(fig)
    except Exception:
        plt.close("all")
        metrics_plot = None

    quality_dict: Dict[str, Any] = {
        "method": "native_temporal_stability_plus_refine",
        # Temporal stability
        "probe_frame_count": len(stability_rows),
        "consecutive_corr_mean": consecutive_corr_mean,
        "consecutive_corr_min": consecutive_corr_min,
        "gray_mean_std": gray_mean_std,
        "edge_density_std": edge_density_std,
        "stability_ok": stability_ok,
        # Decode-based refine
        "refine_best_preamble_corr": best_preamble_corr,
        "refine_best_raw_ber_before": best_raw_ber,
        "refine_quad_shifted": quad_shifted,
        "refine_best_quad": best_quad_from_refine,
        "refine_error": refine_err,
        # Compatibility aliases used by build_verdict
        "probe_candidate_count": len(stability_rows),
        "probe_detection_rate": consecutive_corr_mean,
    }
    save_json(debug_dir / "quad_quality.json", quality_dict)
    return quality_dict, stab_csv, metrics_plot


# ============================================================
# Stage 7: verdict
# ============================================================

def build_verdict(
    pixfmt_df: pd.DataFrame,
    channel_diag_df: pd.DataFrame,
    coarse: Any,
    fine: Any,
    micro: Any,
    quad_quality: Mapping[str, Any],
) -> DiagnosticVerdict:
    warnings: List[str] = []
    recommendations: List[str] = []

    # ── pix_fmt ──────────────────────────────────────────────────────────────
    if not pixfmt_df.empty and "warning_gbrp" in pixfmt_df.columns:
        if bool(pixfmt_df["warning_gbrp"].any()):
            warnings.append(
                "pix_fmt=gbrp detected in one or more inspected videos. "
                "This colour path corrupts the Cr channel and must not enter the decode path."
            )
            recommendations.append(
                "Ensure no intermediate libx264rgb/gbrp encoding exists in the playback "
                "pipeline.  Use in-memory rectification (stream pipeline) or "
                "ffv1 / yuv444p for QC export only."
            )

    # ── leader / coarse sync ─────────────────────────────────────────────────
    if coarse.selected_leader is None:
        warnings.append(
            "No valid leader run detected.  Coarse sync used wide content-match "
            "fallback scan; reliability may be reduced."
        )
        recommendations.append(
            "Verify black leader duration > 2s at playback start and correct fixed_quad."
        )

    # ── fine / micro sync ────────────────────────────────────────────────────
    if float(fine.best_preamble_corr) < 0.60:
        warnings.append(
            f"Fine sync weak: preamble_corr={fine.best_preamble_corr:.4f} "
            f"(threshold 0.60).  BER will likely be high."
        )
    if float(micro.best_preamble_corr) < 0.65:
        warnings.append(
            f"Micro-search peak uncertain: preamble_corr={micro.best_preamble_corr:.4f} "
            f"(threshold 0.65)."
        )
        recommendations.append(
            "Verify session_t0, leader position, and quad geometry. "
            "Run quad refine search with wider dx/dy grid."
        )

    # ── channel permutation ──────────────────────────────────────────────────
    if not channel_diag_df.empty and "perm" in channel_diag_df.columns:
        best_perm = tuple(int(x) for x in str(channel_diag_df.iloc[0]["perm"]))
        if best_perm != (0, 1, 2):
            warnings.append(
                f"Best channel permutation is {best_perm}, not (0,1,2) BGR. "
                "This is applied automatically in Stage 8 decode since the last patch."
            )
            recommendations.append(
                "Verify original watermarked video was encoded without gbrp/libx264rgb. "
                "If channel permutation != (0,1,2) consistently, investigate encode path."
            )

    # ── quad quality (native) ────────────────────────────────────────────────
    consec_corr = float(quad_quality.get("consecutive_corr_mean", float("nan")))
    stability_ok = bool(quad_quality.get("stability_ok", True))
    refine_preamble = float(quad_quality.get("refine_best_preamble_corr", float("nan")))

    if not math.isnan(consec_corr) and consec_corr < 0.70:
        warnings.append(
            f"Temporal stability of rectified frames is low: "
            f"consecutive_corr_mean={consec_corr:.4f} (threshold 0.70). "
            "Camera may have moved or fixed_quad is inaccurate."
        )
        recommendations.append(
            "Re-estimate fixed_quad from a still frame. "
            "Ensure camera is tripod-mounted and stationary during recording."
        )
    if not math.isnan(refine_preamble) and refine_preamble < 0.60:
        warnings.append(
            f"Quad refine best preamble_corr={refine_preamble:.4f} "
            "(threshold 0.60 for quad-only improvement). "
            "Geometry correction alone may not be sufficient."
        )

    # ── verdict level ────────────────────────────────────────────────────────
    is_critical = (
        any("gbrp" in w.lower() for w in warnings)
        or float(micro.best_preamble_corr) < 0.55
        or (not math.isnan(consec_corr) and consec_corr < 0.50)
    )

    if warnings:
        if is_critical:
            level = "critical"
            summary = (
                "Critical issues detected in decode path or synchronisation. "
                "BER will be at or near 0.50 (random noise)."
            )
        else:
            level = "warning"
            summary = (
                "Notable issues detected; decode path needs attention before "
                "BER can be considered reliable."
            )
    else:
        level = "ok"
        summary = (
            "No critical issues found. v5 stream pipeline appears suitable "
            "for tripod/static decode experiments."
        )

    if level == "ok":
        recommendations.append(
            "Proceed to full decode runs and compare BER/preamble_corr "
            "across payload sizes 35/64/128/256."
        )

    return DiagnosticVerdict(
        level=level,
        summary=summary,
        warnings=warnings,
        recommendations=recommendations,
    )


def print_verdict(verdict: DiagnosticVerdict) -> None:
    print("=" * 72)
    print("V5 DIAGNOSTIC VERDICT")
    print("=" * 72)
    print(f"LEVEL: {verdict.level.upper()}")
    print(verdict.summary)
    if verdict.warnings:
        print("\nWARNINGS:")
        for w in verdict.warnings:
            print(f"  - {w}")
    if verdict.recommendations:
        print("\nRECOMMENDATIONS:")
        for r in verdict.recommendations:
            print(f"  - {r}")
    print("=" * 72)


# ============================================================
# Main diagnostic orchestrator
# ============================================================

def run_diagnostics(cfg: DiagnosticConfig) -> DiagnosticRunResult:
    ensure_inputs(cfg)
    debug_dir = prepare_debug_dir(cfg.output_dir)

    # Load pipeline module — no seg module needed.
    uid = uuid.uuid4().hex[:8]
    pipe_mod = import_module_from_path(f"v5_pipeline_mod_diag_{uid}", cfg.pipeline_py)

    pipe_cfg, sync_cfg, decode_cfg = build_pipe_configs(cfg, pipe_mod)
    refine_cfg = build_refine_config(cfg, pipe_mod)
    runner_mod = pipe_mod.load_runner_module(cfg.runner_py)

    video_meta = pipe_mod.probe_video(cfg.phone_video)
    manifest = pipe_mod.load_manifest(cfg.session_manifest_json)
    # Pass manifest_path so cross-machine artifact paths resolve correctly.
    segments = pipe_mod.extract_content_segments(
        manifest,
        cfg.bits_list,
        manifest_path=Path(cfg.session_manifest_json),
    )
    first_seg = segments[0]

    # Geometry — always use internal pipeline fallback, no seg module.
    fixed_quad = pipe_mod.load_fixed_quad_any(cfg.fixed_quad_json, seg_mod=None)
    H_fixed = pipe_mod.compute_homography_any(
        fixed_quad, cfg.target_width, cfg.target_height, seg_mod=None
    )

    # fps drift correction — set the pipeline global so all seek calculations use it
    pipe_mod._FPS_RATIO = pipe_mod.load_fps_ratio(cfg.fixed_quad_json, manifest)
    log(f"[fps] ratio={pipe_mod._FPS_RATIO:.6f} applied to all segment timestamps", cfg.verbose)

    # ── Stage 1: pix_fmt / codec ─────────────────────────────────────────────
    log("[diag] stage 1/7: pix_fmt and codec inspection", cfg.verbose)
    pixfmt_df, pixfmt_csv = inspect_videos(cfg, pipe_mod, segments, debug_dir)

    # ── Stage 2: channel statistics ──────────────────────────────────────────
    log("[diag] stage 2/7: channel statistics on in-memory rectified frames", cfg.verbose)
    channel_stats_df, channel_stats_csv, channel_stats_png = collect_channel_stats(
        cfg, pipe_mod, H_fixed, video_meta, debug_dir
    )

    # ── Stage 3: leader detection + coarse sync ──────────────────────────────
    log("[diag] stage 3/7: leader detection and coarse sync", cfg.verbose)
    leader_df, leader_runs = pipe_mod.detect_leader_runs(
        phone_video=cfg.phone_video,
        H=H_fixed,
        target_width=cfg.target_width,
        target_height=cfg.target_height,
        video_meta=video_meta,
        sync_cfg=sync_cfg,
        leader_mode=cfg.leader_mode,
        verbose=cfg.verbose,
    )
    leader_scan_csv = debug_dir / "leader_scan.csv"
    leader_df.to_csv(leader_scan_csv, index=False, encoding="utf-8-sig")
    save_json(debug_dir / "leader_runs.json", {"leader_runs": leader_runs})
    leader_scan_png = debug_dir / "leader_scan.png"
    save_leader_plot(leader_df, leader_runs, leader_scan_png, cfg.leader_mode)

    # Pass video_meta to enable the wide no-leader fallback scan.
    coarse = pipe_mod.run_coarse_sync(
        phone_video=cfg.phone_video,
        H=H_fixed,
        target_width=cfg.target_width,
        target_height=cfg.target_height,
        segments=segments,
        sync_cfg=sync_cfg,
        leader_df=leader_df,
        leader_runs=leader_runs,
        output_dirs={"sync": debug_dir},
        verbose=cfg.verbose,
        video_meta=video_meta,
    )
    coarse_sync_csv = (
        Path(coarse.content_match_table_csv)
        if coarse.content_match_table_csv
        else debug_dir / "coarse_sync_content_match.csv"
    )

    # ── Stage 4: fine sync + micro-search ────────────────────────────────────
    log("[diag] stage 4/7: fine sync and micro-search by preamble", cfg.verbose)
    fine = pipe_mod.run_sync_search(
        phase_name="fine",
        runner_mod=runner_mod,
        phone_video=cfg.phone_video,
        H=H_fixed,
        target_width=cfg.target_width,
        target_height=cfg.target_height,
        video_meta=video_meta,
        seg=first_seg,
        base_t0=coarse.coarse_t0,
        search_range_sec=cfg.fine_search_range_sec,
        step_sec=cfg.fine_search_step_sec,
        max_frames=cfg.pilot_max_frames,
        decode_cfg=decode_cfg,
        output_dir=debug_dir,
        verbose=cfg.verbose,
    )
    micro = pipe_mod.run_sync_search(
        phase_name="micro",
        runner_mod=runner_mod,
        phone_video=cfg.phone_video,
        H=H_fixed,
        target_width=cfg.target_width,
        target_height=cfg.target_height,
        video_meta=video_meta,
        seg=first_seg,
        base_t0=fine.best_t0,
        search_range_sec=cfg.micro_search_range_sec,
        step_sec=cfg.micro_search_step_sec,
        max_frames=cfg.pilot_max_frames,
        decode_cfg=decode_cfg,
        output_dir=debug_dir,
        verbose=cfg.verbose,
    )

    # ── Stage 5: channel permutation diagnostic ───────────────────────────────
    log("[diag] stage 5/7: channel permutation diagnostic", cfg.verbose)
    best_perm, channel_diag_csv = pipe_mod.run_channel_diagnostic(
        runner_mod=runner_mod,
        phone_video=cfg.phone_video,
        H=H_fixed,
        target_width=cfg.target_width,
        target_height=cfg.target_height,
        video_meta=video_meta,
        seg=first_seg,
        t0=micro.best_t0,
        decode_cfg=decode_cfg,
        max_frames=min(cfg.pilot_max_frames, 2000),
        out_dir=debug_dir,
        verbose=cfg.verbose,
    )
    channel_diag_df = pd.read_csv(channel_diag_csv)
    save_channel_perm_plot(channel_diag_df, debug_dir / "channel_permutation.png")

    # ── Stage 6: quad quality check (native — no external seg module) ─────────
    log("[diag] stage 6/7: quad quality check (native temporal stability + refine)", cfg.verbose)
    quad_quality, quad_probe_csv, quad_metrics_png = run_quad_quality_check_native(
        cfg=cfg,
        pipe_mod=pipe_mod,
        runner_mod=runner_mod,
        fixed_quad=fixed_quad,
        video_meta=video_meta,
        pilot_seg=first_seg,
        best_t0=micro.best_t0,
        refine_cfg=refine_cfg,
        decode_cfg=decode_cfg,
        debug_dir=debug_dir,
    )

    # ── Stage 7: summary + verdict ────────────────────────────────────────────
    log("[diag] stage 7/7: summary and verdict", cfg.verbose)

    summary = {
        "version": VERSION,
        "created_at": _now_iso(),
        "config": cfg,
        "best_channel_permutation": best_perm,
        "video_meta": video_meta,
        "pixfmt_report_csv": str(pixfmt_csv),
        "channel_statistics_csv": str(channel_stats_csv),
        "channel_statistics_png": str(channel_stats_png),
        "leader_scan_csv": str(leader_scan_csv),
        "leader_scan_png": str(leader_scan_png),
        "coarse_sync": coarse,
        "fine_sync": fine,
        "micro_sync": micro,
        "channel_diagnostic_csv": str(channel_diag_csv),
        "quad_quality": quad_quality,
        "quad_probe_csv": str(quad_probe_csv),
        "quad_quality_metrics_png": str(quad_metrics_png) if quad_metrics_png else None,
    }

    verdict = build_verdict(
        pixfmt_df=pixfmt_df,
        channel_diag_df=channel_diag_df,
        coarse=coarse,
        fine=fine,
        micro=micro,
        quad_quality=quad_quality,
    )
    summary["verdict"] = verdict

    summary_json = debug_dir / "v5_diagnostic_summary.json"
    save_json(summary_json, summary)

    summary_csv = debug_dir / "v5_diagnostic_summary.csv"
    pd.DataFrame([{
        "verdict_level": verdict.level,
        "verdict_summary": verdict.summary,
        "best_channel_permutation": "".join(map(str, best_perm)),
        "coarse_t0": float(coarse.coarse_t0),
        "coarse_method": str(coarse.method),
        "fine_best_t0": float(fine.best_t0),
        "fine_best_preamble_corr": float(fine.best_preamble_corr),
        "fine_best_raw_ber_before": float(fine.best_raw_ber_before),
        "micro_best_t0": float(micro.best_t0),
        "micro_best_preamble_corr": float(micro.best_preamble_corr),
        "micro_best_raw_ber_before": float(micro.best_raw_ber_before),
        "leader_runs_count": len(coarse.leader_runs),
        "quad_stability_ok": bool(quad_quality.get("stability_ok", False)),
        "quad_consecutive_corr_mean": float(quad_quality.get("consecutive_corr_mean", float("nan"))),
        "quad_edge_density_std": float(quad_quality.get("edge_density_std", float("nan"))),
        "quad_refine_best_preamble_corr": float(quad_quality.get("refine_best_preamble_corr", float("nan"))),
        "quad_refine_best_raw_ber_before": float(quad_quality.get("refine_best_raw_ber_before", float("nan"))),
        "quad_refine_quad_shifted": bool(quad_quality.get("refine_quad_shifted", False)),
        "warnings_count": len(verdict.warnings),
    }]).to_csv(summary_csv, index=False, encoding="utf-8-sig")

    print_verdict(verdict)

    return DiagnosticRunResult(
        config=cfg,
        output_debug_dir=debug_dir,
        pixfmt_csv=pixfmt_csv,
        channel_stats_csv=channel_stats_csv,
        channel_diag_csv=channel_diag_csv,
        leader_scan_csv=leader_scan_csv,
        coarse_sync_csv=coarse_sync_csv,
        fine_sync_csv=Path(fine.table_csv),
        micro_sync_csv=Path(micro.table_csv),
        quad_probe_csv=quad_probe_csv,
        summary_json=summary_json,
        summary_csv=summary_csv,
        verdict=verdict,
    )


# ============================================================
# CLI
# ============================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Project 2293 / v5 diagnostics — requires no external seg module"
    )
    p.add_argument("--phone-video", required=True)
    p.add_argument("--fixed-quad-json", required=True)
    p.add_argument("--session-manifest-json", required=True)
    p.add_argument("--runner-py", required=True)
    p.add_argument("--pipeline-py", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--inspect-video", action="append", default=[],
                   help="Extra video path to include in pix_fmt inspection (repeatable)")

    p.add_argument("--target-width", type=int, default=1920)
    p.add_argument("--target-height", type=int, default=1080)
    p.add_argument("--bits", nargs="+", type=int, default=list(DEFAULT_BITS))
    p.add_argument("--leader-mode", choices=["black", "green_legacy"],
                   default=DEFAULT_LEADER_MODE)

    p.add_argument("--channel-stats-max-sec", type=float, default=20.0)
    p.add_argument("--channel-stats-samples", type=int, default=8)

    p.add_argument("--leader-scan-max-sec", type=float, default=20.0)
    p.add_argument("--leader-sample-fps", type=float, default=5.0)
    p.add_argument("--black-leader-threshold", type=float, default=0.55)
    p.add_argument("--black-leader-min-run-sec", type=float, default=1.0)
    p.add_argument("--green-leader-threshold", type=float, default=0.30)
    p.add_argument("--green-leader-min-run-sec", type=float, default=1.0)

    p.add_argument("--coarse-search-range-sec", type=float, default=6.0)
    p.add_argument("--coarse-search-step-sec", type=float, default=0.25)
    p.add_argument("--coarse-match-window-sec", type=float, default=5.0)
    p.add_argument("--coarse-match-sample-count", type=int, default=6)
    p.add_argument("--coarse-match-downscale-w", type=int, default=320)
    p.add_argument("--coarse-match-downscale-h", type=int, default=180)
    p.add_argument("--noleader-scan-step-sec", type=float, default=1.0,
                   help="Step size for wide content-match scan when no leader is found")

    p.add_argument("--fine-search-range-sec", type=float, default=1.5)
    p.add_argument("--fine-search-step-sec", type=float, default=0.20)
    p.add_argument("--micro-search-range-sec", type=float, default=0.60)
    p.add_argument("--micro-search-step-sec", type=float, default=0.05)
    p.add_argument("--pilot-max-frames", type=int, default=2500)

    p.add_argument("--quad-refine-max-candidates", type=int, default=75,
                   help="Max candidates for the diagnostic quad refine search (default 75)")
    p.add_argument("--quad-refine-pilot-max-frames", type=int, default=1500,
                   help="Max frames for each quad refine candidate decode (default 1500)")

    p.add_argument("--quiet", action="store_true")
    return p


def config_from_args(args: argparse.Namespace) -> DiagnosticConfig:
    return DiagnosticConfig(
        phone_video=Path(args.phone_video),
        fixed_quad_json=Path(args.fixed_quad_json),
        session_manifest_json=Path(args.session_manifest_json),
        runner_py=Path(args.runner_py),
        pipeline_py=Path(args.pipeline_py),
        output_dir=Path(args.output_dir),
        target_width=int(args.target_width),
        target_height=int(args.target_height),
        bits_list=tuple(int(x) for x in args.bits),
        leader_mode=str(args.leader_mode),
        verbose=not bool(args.quiet),
        inspect_videos=[Path(x) for x in args.inspect_video],
        channel_stats_max_sec=float(args.channel_stats_max_sec),
        channel_stats_samples=int(args.channel_stats_samples),
        leader_scan_max_sec=float(args.leader_scan_max_sec),
        leader_sample_fps=float(args.leader_sample_fps),
        black_leader_threshold=float(args.black_leader_threshold),
        black_leader_min_run_sec=float(args.black_leader_min_run_sec),
        green_leader_threshold=float(args.green_leader_threshold),
        green_leader_min_run_sec=float(args.green_leader_min_run_sec),
        coarse_search_range_sec=float(args.coarse_search_range_sec),
        coarse_search_step_sec=float(args.coarse_search_step_sec),
        coarse_match_window_sec=float(args.coarse_match_window_sec),
        coarse_match_sample_count=int(args.coarse_match_sample_count),
        coarse_match_downscale_w=int(args.coarse_match_downscale_w),
        coarse_match_downscale_h=int(args.coarse_match_downscale_h),
        noleader_scan_step_sec=float(args.noleader_scan_step_sec),
        fine_search_range_sec=float(args.fine_search_range_sec),
        fine_search_step_sec=float(args.fine_search_step_sec),
        micro_search_range_sec=float(args.micro_search_range_sec),
        micro_search_step_sec=float(args.micro_search_step_sec),
        pilot_max_frames=int(args.pilot_max_frames),
        quad_refine_max_candidates=int(args.quad_refine_max_candidates),
        quad_refine_pilot_max_frames=int(args.quad_refine_pilot_max_frames),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    result = run_diagnostics(cfg)
    print(f"DEBUG_DIR    = {result.output_debug_dir}")
    print(f"SUMMARY_JSON = {result.summary_json}")
    print(f"SUMMARY_CSV  = {result.summary_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

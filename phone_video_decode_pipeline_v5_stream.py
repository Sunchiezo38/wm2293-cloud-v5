from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VERSION = "5.1.0"

# Module-level fps drift correction ratio, set by run_pipeline from manifest/fixed_quad.
_FPS_RATIO: float = 1.0
SUPPORTED_BITS: Tuple[int, ...] = (35, 64, 128, 256)
SUPPORTED_LEADERS: Tuple[str, ...] = ("black", "green_legacy")
INMEM_SCHEME = "inmemrect://"

Point = Tuple[float, float]
Quad = Tuple[Point, Point, Point, Point]


# ============================================================
# Logging / JSON
# ============================================================

def log(msg: str, verbose: bool = True) -> None:
    if not verbose:
        return
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")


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
    path.write_text(json.dumps(to_jsonable(data), ensure_ascii=False, indent=2), encoding="utf-8")


# ============================================================
# Dataclasses
# ============================================================
@dataclass
class PipelineConfig:
    phone_video: Path
    fixed_quad_json: Path
    session_manifest_json: Path
    runner_py: Path
    output_dir: Path
    screen_segmentation_py: Optional[Path] = None
    target_width: int = 1920
    target_height: int = 1080
    bits_list: Tuple[int, ...] = SUPPORTED_BITS
    leader_mode: str = "black"
    verbose: bool = True


@dataclass
class SyncConfig:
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

    # Step size for the wide preliminary scan when no leader is detected.
    # At 1.0s steps a 120s video costs ~120 content_match_score calls before
    # the normal ±coarse_search_range_sec fine-pass takes over.
    noleader_scan_step_sec: float = 1.0

    fine_search_range_sec: float = 1.5
    fine_search_step_sec: float = 0.20
    micro_search_range_sec: float = 0.60
    micro_search_step_sec: float = 0.05
    pilot_max_frames: int = 2500


@dataclass
class QuadRefineConfig:
    enable_quad_refine: bool = True
    dx_values: Tuple[float, ...] = (-6.0, -3.0, 0.0, 3.0, 6.0)
    dy_values: Tuple[float, ...] = (-6.0, -3.0, 0.0, 3.0, 6.0)
    scale_values: Tuple[float, ...] = (0.9925, 1.0, 1.0075)
    # Skew values default to a small ±2px sweep.  The full grid is
    # 5×5×3×3×3 = 675 candidates; max_candidates controls how many
    # are actually evaluated (sorted by distance from identity first).
    top_skew_values: Tuple[float, ...] = (-2.0, 0.0, 2.0)
    bottom_skew_values: Tuple[float, ...] = (-2.0, 0.0, 2.0)
    max_candidates: int = 225
    pilot_bits: int = 35
    pilot_max_frames: int = 2200


@dataclass
class DecodeConfig:
    max_frames_decode: Optional[int] = None
    save_payload_txt: bool = True
    save_png_previews: bool = True
    save_summary_csv: bool = True
    save_run_manifest: bool = True
    verbose_every: int = 12000


@dataclass
class QCConfig:
    save_plots: bool = True
    save_preview_frames: bool = True
    preview_every_n_frames: int = 600
    export_rectified_qc_video: bool = False
    qc_codec: str = "ffv1"  # ffv1 | h264_yuv444p
    qc_video_name: str = "qc_rectified.mkv"
    ffmpeg_bin: str = "ffmpeg"
    ffmpeg_preset: str = "ultrafast"
    ffmpeg_crf: int = 0


@dataclass
class VideoMeta:
    width: int
    height: int
    fps: float
    pix_fmt: str
    codec_name: str
    duration: float
    frame_count: int


@dataclass
class SegmentSpec:
    bits: int
    start: float
    end: float
    duration: float
    payload_raw_txt: Path
    payload_meta_json: Path
    src_mp4: Optional[Path] = None


@dataclass
class LeaderRun:
    kind: str
    start_sec: float
    end_sec: float
    duration_sec: float
    score: float


@dataclass
class CoarseSyncResult:
    leader_runs: List[LeaderRun]
    selected_leader: Optional[LeaderRun]
    leader_anchor_sec: Optional[float]
    leader_based_t0: Optional[float]
    content_match_table_csv: Optional[str]
    best_content_match_score: Optional[float]
    coarse_t0: float
    method: str
    warnings: List[str] = field(default_factory=list)


@dataclass
class FineSyncResult:
    base_t0: float
    best_t0: float
    best_offset: float
    best_preamble_corr: float
    best_raw_ber_before: float
    phase: str
    table_csv: str
    table_json: str
    plot_png: Optional[str] = None


@dataclass
class QuadRefineCandidate:
    dx: float
    dy: float
    scale: float
    top_skew: float
    bottom_skew: float
    quad: Quad
    preamble_corr: float
    raw_ber_before: float


@dataclass
class QuadRefineResult:
    enabled: bool
    base_quad: Quad
    best_quad: Quad
    table_csv: Optional[str]
    table_json: Optional[str]
    plot_png: Optional[str]
    best_preamble_corr: Optional[float]
    best_raw_ber_before: Optional[float]


@dataclass
class DecodeBitsResult:
    bits: int
    segment_start_sec: float
    segment_end_sec: float
    segment_start_frame: int
    segment_end_frame: int
    raw_ber_before: Optional[float]
    raw_ber_after: Optional[float]
    coded_ber_before: Optional[float]
    coded_ber_after: Optional[float]
    crc_ok_before: Optional[bool]
    crc_ok_after: Optional[bool]
    xor_zero_before: Optional[bool]
    xor_zero_after: Optional[bool]
    payload_success: Optional[bool]
    packet_success: Optional[bool]
    recover_status: Optional[str]
    recovery_flips: Optional[int]
    preamble_corr: Optional[float]
    payload_rec_txt: Optional[str]
    wm_gt_png: Optional[str]
    wm_rec_png: Optional[str]
    wm_xor_png: Optional[str]


@dataclass
class PipelineRunResult:
    phone_video: str
    fixed_quad_json: str
    session_manifest_json: str
    runner_py: str
    output_dir: str
    video_meta: VideoMeta
    leader_mode: str
    coarse_sync: CoarseSyncResult
    fine_sync: FineSyncResult
    micro_sync: FineSyncResult
    quad_refine: QuadRefineResult
    bits_results: List[DecodeBitsResult]
    final_summary_csv: str
    run_manifest_json: str
    warnings: List[str] = field(default_factory=list)


@dataclass
class InMemoryRectifiedSpec:
    source_video: Path
    start_frame: int
    end_frame: Optional[int]
    H: np.ndarray
    target_width: int
    target_height: int
    channel_order: Tuple[int, int, int] = (0, 1, 2)


# ============================================================
# Dynamic import helpers
# ============================================================

def import_module_from_path(module_name: str, module_path: Path):
    module_path = Path(module_path)
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_runner_module(runner_py: Path):
    """Load runner_batch_v9_final.py (or compatible) dynamically.

    Required symbols: WMConfig, encode_payload_bits_v9, decode_soft_scores_v9,
    recover_payload_from_scores_v9.

    Expected ALGO_VERSION: contains 'v2' (i.e. VWM-R9-production-first-direct-v2-recovery).
    runner_batch_v9_nightly.py satisfies this at runtime because its second
    ALGO_VERSION assignment (the V9 patch block) overwrites the first.
    Truly old pre-v2 runners will trigger a RuntimeWarning but are not hard-blocked.
    """
    import warnings as _warnings
    runner_py = Path(runner_py)
    if not runner_py.exists():
        raise FileNotFoundError(f"runner file not found: {runner_py}")
    mod = import_module_from_path(f"runner_v9_{uuid.uuid4().hex[:8]}", runner_py)
    required = [
        "WMConfig",
        "encode_payload_bits_v9",
        "decode_soft_scores_v9",
        "recover_payload_from_scores_v9",
    ]
    missing = [name for name in required if not hasattr(mod, name)]
    if missing:
        raise RuntimeError(f"runner module missing required symbols: {missing}")
    # Version check: both runner_batch_v9_final.py and runner_batch_v9_nightly.py
    # resolve to ALGO_VERSION containing 'v2' at runtime.  Any older runner that
    # does not will produce degraded CRC-guided recovery.
    algo_ver = str(getattr(mod, "ALGO_VERSION", "unknown"))
    if "v2" not in algo_ver:
        _warnings.warn(
            f"Runner ALGO_VERSION={algo_ver!r} does not contain 'v2'. "
            "Expected runner_batch_v9_final.py (VWM-R9-production-first-direct-v2-recovery). "
            "CRC-guided recovery and multi-pool flip search may be degraded.",
            RuntimeWarning,
            stacklevel=2,
        )
    log(f"[runner] loaded {runner_py.name}  ALGO_VERSION={algo_ver!r}", True)
    return mod


def load_screen_segmentation_module(screen_segmentation_py: Optional[Path]):
    """Load the optional screen segmentation module.

    The pipeline works fully without this module — all geometry operations fall back
    to internal implementations (load_fixed_quad_any, compute_homography_any,
    warp_frame_with_h_any).  Only pass --screen-segmentation-py when the module
    implements the v5 API:
        load_fixed_quad_json, compute_homography, warp_frame_with_homography

    screen_segmentation_v3_static_final.py does NOT implement this API and must
    NOT be passed here.  Attempting to do so will raise RuntimeError below.
    """
    if screen_segmentation_py is None:
        return None
    p = Path(screen_segmentation_py)
    if not p.exists():
        raise FileNotFoundError(f"screen segmentation file not found: {p}")
    mod = import_module_from_path(f"screen_seg_v5_{uuid.uuid4().hex[:8]}", p)
    # Verify the three symbols this pipeline actually calls on seg_mod.
    # If any are missing the caller would get an AttributeError deep inside a
    # rectification call.  Better to fail here with a clear message.
    _required_seg_symbols = ("load_fixed_quad_json", "compute_homography", "warp_frame_with_homography")
    missing = [s for s in _required_seg_symbols if not hasattr(mod, s)]
    if missing:
        raise RuntimeError(
            f"Screen segmentation module '{p.name}' is missing required v5 API symbols: {missing}\n"
            "  This pipeline requires a v4-compatible segmentation module.\n"
            "  screen_segmentation_v3_static_final.py is NOT compatible.\n"
            "  Run without --screen-segmentation-py to use the internal fallback path."
        )
    return mod


# ============================================================
# Paths / output dirs
# ============================================================

def prepare_output_dirs(output_dir: Path) -> Dict[str, Path]:
    output_dir = Path(output_dir)
    dirs = {
        "root": output_dir,
        "reports": output_dir / "reports",
        "debug": output_dir / "debug",
        "sync": output_dir / "reports" / "sync",
        "quad": output_dir / "reports" / "quad_refine",
        "decode": output_dir / "reports" / "decode",
        "payloads": output_dir / "payloads",
        "previews": output_dir / "decode_previews",
        "qc": output_dir / "qc",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


# ============================================================
# Video / manifest utilities
# ============================================================

def ffprobe_json(video_path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_streams", "-show_format",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True, encoding="utf-8")
    return json.loads(out)


def probe_video(video_path: Path) -> VideoMeta:
    info = ffprobe_json(video_path)
    streams = info.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise RuntimeError(f"No video stream found in {video_path}")
    fr = str(v.get("avg_frame_rate", "0/0"))
    fps = 30.0
    try:
        a, b = fr.split("/")
        if float(b) != 0:
            fps = float(a) / float(b)
    except Exception:
        pass
    duration = float(info.get("format", {}).get("duration", 0.0) or 0.0)
    frame_count_raw = v.get("nb_frames")
    if frame_count_raw is not None and str(frame_count_raw).isdigit():
        frame_count = int(frame_count_raw)
    else:
        frame_count = int(round(duration * fps)) if duration > 0 and fps > 0 else 0
    return VideoMeta(
        width=int(v["width"]),
        height=int(v["height"]),
        fps=float(fps),
        pix_fmt=str(v.get("pix_fmt", "unknown")),
        codec_name=str(v.get("codec_name", "unknown")),
        duration=float(duration),
        frame_count=int(frame_count),
    )


def load_manifest(path: Path) -> Dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        return {"segments": raw}
    raise RuntimeError(f"Unsupported manifest structure in {path}")


def _resolve_manifest_path(raw_str: str, manifest_path: Path, field_name: str, bits: int) -> Path:
    """Resolve a path from session_manifest.json with fallback to manifest-relative lookup.

    Priority:
      1. raw_str as-is (absolute or already valid relative path)
      2. manifest_path.parent / Path(raw_str).name  (same filename, sibling to manifest)
    Raises FileNotFoundError with a clear message if both fail.
    """
    p = Path(raw_str)
    if p.exists():
        return p
    alt = Path(manifest_path).parent / p.name
    if alt.exists():
        return alt
    raise FileNotFoundError(
        f"bits{bits} {field_name} not found.\n"
        f"  original path : {p}\n"
        f"  fallback tried: {alt}\n"
        f"  manifest      : {manifest_path}\n"
        "  Ensure payload artifacts are co-located with or reachable from the manifest."
    )


def extract_content_segments(
    manifest: Mapping[str, Any],
    bits_list: Sequence[int],
    manifest_path: Optional[Path] = None,
) -> List[SegmentSpec]:
    """Extract content SegmentSpecs from a session_manifest.

    manifest_path is used as a base for resolving relative/missing artifact paths.
    Pass pipe_cfg.session_manifest_json here so cross-machine manifests resolve correctly.
    """
    rows = manifest.get("segments", [])
    want = {int(x) for x in bits_list}
    out: List[SegmentSpec] = []
    for row in rows:
        kind = str(row.get("kind", "content"))
        if kind != "content" and "bits" not in row:
            continue
        bits_raw = row.get("bits")
        if bits_raw is None:
            continue
        bits = int(bits_raw)
        if bits not in want:
            continue
        payload_raw_txt = row.get("payload_raw_txt")
        payload_meta_json = row.get("payload_meta_json")
        if not payload_raw_txt or not payload_meta_json:
            raise RuntimeError(f"Manifest row for bits{bits} missing payload paths")
        # Resolve paths; fall back to manifest-relative lookup when absolute paths are stale.
        if manifest_path is not None:
            resolved_raw_txt = _resolve_manifest_path(payload_raw_txt, manifest_path, "payload_raw_txt", bits)
            resolved_meta_json = _resolve_manifest_path(payload_meta_json, manifest_path, "payload_meta_json", bits)
        else:
            resolved_raw_txt = Path(payload_raw_txt)
            resolved_meta_json = Path(payload_meta_json)
        src_mp4 = row.get("src_mp4")
        out.append(
            SegmentSpec(
                bits=bits,
                start=float(row["start"]),
                end=float(row["end"]),
                duration=float(row["end"]) - float(row["start"]),
                payload_raw_txt=resolved_raw_txt,
                payload_meta_json=resolved_meta_json,
                src_mp4=Path(src_mp4) if src_mp4 else None,
            )
        )
    out.sort(key=lambda x: (x.start, x.bits))
    if not out:
        raise RuntimeError(f"No content segments found for bits={sorted(want)}")
    return out


# ============================================================
# Fixed quad / geometry
# ============================================================

def _as_quad(raw: Any) -> Quad:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.shape != (4, 2):
        raise ValueError(f"Quad must be shape (4,2), got {arr.shape}")
    return (
        (float(arr[0, 0]), float(arr[0, 1])),
        (float(arr[1, 0]), float(arr[1, 1])),
        (float(arr[2, 0]), float(arr[2, 1])),
        (float(arr[3, 0]), float(arr[3, 1])),
    )


def load_fixed_quad_any(path: Path, seg_mod=None) -> Quad:
    if seg_mod is not None and hasattr(seg_mod, "load_fixed_quad_json"):
        loaded = seg_mod.load_fixed_quad_json(Path(path))
        fixed_quad = getattr(loaded, "fixed_quad", None)
        if fixed_quad is not None:
            return _as_quad(fixed_quad)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and "fixed_quad" in raw:
        return _as_quad(raw["fixed_quad"])
    return _as_quad(raw)


def load_fps_ratio(fixed_quad_path: Path, manifest: Mapping[str, Any]) -> float:
    """Load fps_ratio from manifest or fixed_quad.json (manifest takes precedence)."""
    ratio = float(manifest.get("fps_ratio", 0.0))
    if ratio > 0.0:
        return ratio
    try:
        fq = json.loads(Path(fixed_quad_path).read_text(encoding="utf-8"))
        if isinstance(fq, Mapping):
            ratio = float(fq.get("fps_drift", {}).get("fps_ratio", 0.0))
            if ratio > 0.0:
                return ratio
    except Exception:
        pass
    return 1.0


def compute_homography_any(quad: Quad, target_width: int, target_height: int, seg_mod=None) -> np.ndarray:
    if seg_mod is not None and hasattr(seg_mod, "compute_homography"):
        return np.asarray(seg_mod.compute_homography(quad, target_width, target_height), dtype=np.float64)
    src = np.asarray(quad, dtype=np.float32)
    dst = np.array(
        [[0.0, 0.0], [float(target_width - 1), 0.0], [float(target_width - 1), float(target_height - 1)], [0.0, float(target_height - 1)]],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None:
        H = cv2.getPerspectiveTransform(src, dst)
    return np.asarray(H, dtype=np.float64)


def warp_frame_with_h_any(frame_bgr: np.ndarray, H: np.ndarray, target_width: int, target_height: int, seg_mod=None) -> np.ndarray:
    if seg_mod is not None and hasattr(seg_mod, "warp_frame_with_homography"):
        return seg_mod.warp_frame_with_homography(frame_bgr, H, target_width, target_height)
    return cv2.warpPerspective(
        frame_bgr,
        H,
        (int(target_width), int(target_height)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def quad_center(quad: Quad) -> np.ndarray:
    return np.mean(np.asarray(quad, dtype=np.float64), axis=0)


def refine_quad(base_quad: Quad, dx: float = 0.0, dy: float = 0.0, scale: float = 1.0, top_skew: float = 0.0, bottom_skew: float = 0.0) -> Quad:
    arr = np.asarray(base_quad, dtype=np.float64)
    c = quad_center(base_quad)
    shifted = arr.copy()
    shifted[:, 0] += dx
    shifted[:, 1] += dy
    shifted = c + (shifted - c) * float(scale)
    # skew along x-axis: top row opposite to bottom row
    shifted[0, 0] += top_skew
    shifted[1, 0] -= top_skew
    shifted[3, 0] += bottom_skew
    shifted[2, 0] -= bottom_skew
    return _as_quad(shifted)


# ============================================================
# Image similarity / diagnostics helpers
# ============================================================

def resize_gray(frame_bgr: np.ndarray, w: int, h: int) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (int(w), int(h)), interpolation=cv2.INTER_AREA)
    return gray.astype(np.float32)


def edge_map(frame_bgr: np.ndarray, w: int, h: int) -> np.ndarray:
    gray = resize_gray(frame_bgr, w, h)
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    edges = cv2.Canny(gray_u8, 50, 150)
    return edges.astype(np.float32)


def corrcoef_flat(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32).ravel()
    b = b.astype(np.float32).ravel()
    a -= float(a.mean())
    b -= float(b.mean())
    da = float(np.linalg.norm(a))
    db = float(np.linalg.norm(b))
    if da < 1e-9 or db < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (da * db))


def black_leader_score(frame_bgr: np.ndarray) -> float:
    h, w = frame_bgr.shape[:2]
    crop = frame_bgr[int(0.12 * h):int(0.88 * h), int(0.12 * w):int(0.88 * w)]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = float(gray.mean())
    std = float(gray.std())
    darkness = max(0.0, 1.0 - mean / 255.0)
    uniform = float(math.exp(-std / 18.0))
    return float(darkness * uniform)


def green_leader_score(frame_bgr: np.ndarray) -> float:
    h, w = frame_bgr.shape[:2]
    crop = frame_bgr[int(0.12 * h):int(0.88 * h), int(0.12 * w):int(0.88 * w)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh = hsv[:, :, 0]
    ss = hsv[:, :, 1]
    vv = hsv[:, :, 2]
    green_mask = ((hh >= 35) & (hh <= 95) & (ss >= 70) & (vv >= 45)).astype(np.uint8)
    green_ratio = float(green_mask.mean())
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    spatial_std = float(gray.std())
    uniform_bonus = float(math.exp(-spatial_std / 18.0))
    return float(green_ratio * uniform_bonus)


# ============================================================
# In-memory rectified stream for runner
# ============================================================

_INMEM_REGISTRY: Dict[str, InMemoryRectifiedSpec] = {}


def make_inmem_uri() -> str:
    return f"{INMEM_SCHEME}{uuid.uuid4().hex}"


class InMemoryRectifiedVideoCapture:
    def __init__(self, spec: InMemoryRectifiedSpec):
        self.spec = spec
        self.cap = cv2.VideoCapture(str(spec.source_video))
        self.opened = self.cap.isOpened()
        self.local_pos = 0
        self.total_frames = max(0, (spec.end_frame - spec.start_frame) if spec.end_frame is not None else 10**12)
        if self.opened:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, float(spec.start_frame))

    def isOpened(self) -> bool:
        return bool(self.opened)

    def read(self):
        if not self.opened:
            return False, None
        if self.spec.end_frame is not None and self.local_pos >= self.total_frames:
            return False, None
        ok, frame = self.cap.read()
        if not ok:
            return False, None
        frame = warp_frame_with_h_any(frame, self.spec.H, self.spec.target_width, self.spec.target_height)
        if self.spec.channel_order != (0, 1, 2):
            frame = frame[:, :, list(self.spec.channel_order)].copy()
        self.local_pos += 1
        return True, frame

    def release(self):
        try:
            self.cap.release()
        finally:
            self.opened = False

    def get(self, prop: int):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.spec.target_width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.spec.target_height)
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return float(self.local_pos)
        if prop == cv2.CAP_PROP_POS_MSEC:
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            return float(self.local_pos / max(fps, 1e-9) * 1000.0)
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            if self.spec.end_frame is not None:
                return float(self.total_frames)
            return self.cap.get(prop)
        return self.cap.get(prop)

    def set(self, prop: int, value: float):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            frame_local = max(0, int(round(float(value))))
            if self.spec.end_frame is not None:
                frame_local = min(frame_local, self.total_frames)
            self.local_pos = frame_local
            return self.cap.set(cv2.CAP_PROP_POS_FRAMES, float(self.spec.start_frame + frame_local))
        if prop == cv2.CAP_PROP_POS_MSEC:
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            frame_local = int(round(float(value) / 1000.0 * fps)) if fps > 0 else 0
            return self.set(cv2.CAP_PROP_POS_FRAMES, frame_local)
        return self.cap.set(prop, value)

    def __getattr__(self, name: str):
        return getattr(self.cap, name)


@contextlib.contextmanager
def patched_videocapture_for_runner(runner_mod, spec: InMemoryRectifiedSpec):
    uri = make_inmem_uri()
    _INMEM_REGISTRY[uri] = spec

    orig_cv2_videocapture = cv2.VideoCapture
    orig_runner_videocapture = None
    if hasattr(runner_mod, "cv2"):
        orig_runner_videocapture = runner_mod.cv2.VideoCapture

    def factory(path, *args, **kwargs):
        path_str = str(path)
        if path_str in _INMEM_REGISTRY:
            return InMemoryRectifiedVideoCapture(_INMEM_REGISTRY[path_str])
        return orig_cv2_videocapture(path, *args, **kwargs)

    cv2.VideoCapture = factory
    if hasattr(runner_mod, "cv2"):
        runner_mod.cv2.VideoCapture = factory
    try:
        yield uri
    finally:
        cv2.VideoCapture = orig_cv2_videocapture
        if hasattr(runner_mod, "cv2") and orig_runner_videocapture is not None:
            runner_mod.cv2.VideoCapture = orig_runner_videocapture
        _INMEM_REGISTRY.pop(uri, None)


# ============================================================
# Runner helpers
# ============================================================

def load_bits_txt(path: Path) -> np.ndarray:
    s = Path(path).read_text(encoding="utf-8").strip()
    return np.array([1 if ch == "1" else 0 for ch in s], dtype=np.uint8)


def bits_to_str_local(bits: np.ndarray) -> str:
    return "".join("1" if int(x) else "0" for x in bits.astype(np.uint8).ravel())


def bits_to_png_local(bits: np.ndarray, out_path: Path, scale: int = 10) -> None:
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    side = int(math.ceil(math.sqrt(bits.size)))
    canvas = np.zeros((side * side,), dtype=np.uint8)
    canvas[: bits.size] = bits * 255
    img = canvas.reshape(side, side)
    img = cv2.resize(img, (side * scale, side * scale), interpolation=cv2.INTER_NEAREST)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def encode_packet_from_meta(runner_mod, payload_raw: np.ndarray, meta: Mapping[str, Any]):
    return runner_mod.encode_payload_bits_v9(
        payload_raw=payload_raw,
        payload_len=int(payload_raw.size),
        use_crc=bool(meta.get("crc_enabled", True)),
    )


# ============================================================
# Frame readers for sync/content matching
# ============================================================

def read_rectified_frame_at_time(phone_video: Path, H: np.ndarray, target_width: int, target_height: int, t_sec: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(phone_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {phone_video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t_sec) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame at {t_sec:.3f}s from {phone_video}")
    return warp_frame_with_h_any(frame, H, target_width, target_height)


def read_reference_frame_at_time(ref_video: Path, t_sec: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(ref_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open reference video {ref_video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t_sec) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame at {t_sec:.3f}s from {ref_video}")
    return frame


# ============================================================
# Leader detection
# ============================================================

def detect_leader_runs(
    phone_video: Path,
    H: np.ndarray,
    target_width: int,
    target_height: int,
    video_meta: VideoMeta,
    sync_cfg: SyncConfig,
    leader_mode: str,
    verbose: bool,
) -> Tuple[pd.DataFrame, List[LeaderRun]]:
    sample_fps = float(sync_cfg.leader_sample_fps)
    max_sec = min(float(sync_cfg.leader_scan_max_sec), float(video_meta.duration))
    cap = cv2.VideoCapture(str(phone_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {phone_video}")
    step = max(1, int(round(video_meta.fps / max(sample_fps, 1e-6))))
    max_frames = int(max_sec * video_meta.fps)

    rows: List[Dict[str, Any]] = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i > max_frames:
            break
        if i % step == 0:
            rect = warp_frame_with_h_any(frame, H, target_width, target_height)
            if leader_mode == "black":
                score = black_leader_score(rect)
            else:
                score = green_leader_score(rect)
            rows.append({"t": float(i / video_meta.fps), "leader_score": float(score)})
        i += 1
    cap.release()
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Leader scan produced no samples")
    # smooth with small box filter
    vals = df["leader_score"].to_numpy(dtype=np.float32)
    if vals.size >= 3:
        ker = np.ones((5,), dtype=np.float32) / 5.0
        sm = np.convolve(vals, ker, mode="same")
    else:
        sm = vals
    df["leader_score_smooth"] = sm
    if leader_mode == "black":
        thr = float(sync_cfg.black_leader_threshold)
        min_run = float(sync_cfg.black_leader_min_run_sec)
    else:
        thr = float(sync_cfg.green_leader_threshold)
        min_run = float(sync_cfg.green_leader_min_run_sec)
    df["is_leader"] = df["leader_score_smooth"] >= thr
    runs: List[LeaderRun] = []
    start_idx: Optional[int] = None
    best_score = 0.0
    for idx, flag in enumerate(df["is_leader"].tolist()):
        sc = float(df.iloc[idx]["leader_score_smooth"])
        if flag and start_idx is None:
            start_idx = idx
            best_score = sc
        elif flag and start_idx is not None:
            best_score = max(best_score, sc)
        elif (not flag) and start_idx is not None:
            s = float(df.iloc[start_idx]["t"])
            e = float(df.iloc[idx - 1]["t"])
            dur = e - s
            if dur >= min_run:
                runs.append(LeaderRun(kind=leader_mode, start_sec=s, end_sec=e, duration_sec=dur, score=best_score))
            start_idx = None
            best_score = 0.0
    if start_idx is not None:
        s = float(df.iloc[start_idx]["t"])
        e = float(df.iloc[len(df) - 1]["t"])
        dur = e - s
        if dur >= min_run:
            runs.append(LeaderRun(kind=leader_mode, start_sec=s, end_sec=e, duration_sec=dur, score=best_score))
    log(f"[leader] mode={leader_mode} runs={len(runs)}", verbose)
    return df, runs


def select_first_valid_leader_run(runs: Sequence[LeaderRun]) -> Optional[LeaderRun]:
    return runs[0] if runs else None


# ============================================================
# Coarse sync by content matching
# ============================================================

def content_match_score(
    phone_video: Path,
    H: np.ndarray,
    target_width: int,
    target_height: int,
    candidate_t0: float,
    seg: SegmentSpec,
    sync_cfg: SyncConfig,
) -> float:
    if seg.src_mp4 is None or not seg.src_mp4.exists():
        return float("nan")
    max_window = max(0.5, min(float(sync_cfg.coarse_match_window_sec), float(seg.duration) - 0.2))
    if max_window <= 0.2:
        return float("nan")
    times = np.linspace(0.3, max_window, num=max(2, int(sync_cfg.coarse_match_sample_count)), endpoint=False)
    scores: List[float] = []
    for dt in times:
        t_phone = candidate_t0 + (float(seg.start) + float(dt)) * _FPS_RATIO
        if t_phone < 0:
            continue
        try:
            f_phone = read_rectified_frame_at_time(phone_video, H, target_width, target_height, t_phone)
            f_ref = read_reference_frame_at_time(seg.src_mp4, float(dt))
        except Exception:
            continue
        a = edge_map(f_phone, sync_cfg.coarse_match_downscale_w, sync_cfg.coarse_match_downscale_h)
        b = edge_map(f_ref, sync_cfg.coarse_match_downscale_w, sync_cfg.coarse_match_downscale_h)
        scores.append(corrcoef_flat(a, b))
    if not scores:
        return float("nan")
    return float(np.nanmean(scores))


def run_coarse_sync(
    phone_video: Path,
    H: np.ndarray,
    target_width: int,
    target_height: int,
    segments: Sequence[SegmentSpec],
    sync_cfg: SyncConfig,
    leader_df: pd.DataFrame,
    leader_runs: Sequence[LeaderRun],
    output_dirs: Mapping[str, Path],
    verbose: bool,
    video_meta: Optional[VideoMeta] = None,
) -> CoarseSyncResult:
    """Compute a coarse t0 anchor using leader detection + content matching.

    When a leader run is found, t0 is anchored on its end timestamp then
    refined over ±coarse_search_range_sec by content matching.

    When NO leader is found, a wide preliminary scan is run at
    sync_cfg.noleader_scan_step_sec steps across the full video to find
    the best rough anchor.  Without this wide scan, coarse_t0 defaults to
    t=0 which can be many seconds wrong, placing the fine-sync window
    entirely outside the real signal.  The wide scan feeds the same
    ±coarse_search_range_sec / coarse_search_step_sec refinement pass
    as the leader-based path.
    """
    first_seg = segments[0]
    selected_leader = select_first_valid_leader_run(leader_runs)
    warnings: List[str] = []
    leader_anchor_sec: Optional[float] = None
    leader_based_t0: Optional[float] = None

    if selected_leader is not None:
        leader_anchor_sec = float(selected_leader.end_sec)
        leader_based_t0 = float(leader_anchor_sec - first_seg.start * _FPS_RATIO)
    else:
        warnings.append("No valid leader run found.")
        # Wide preliminary content-match scan to locate a better anchor.
        wide_scan_performed = False
        if (
            video_meta is not None
            and video_meta.duration > 0.0
            and first_seg.src_mp4 is not None
            and Path(first_seg.src_mp4).exists()
        ):
            step = max(0.5, float(sync_cfg.noleader_scan_step_sec))
            # t0 range: phone_video starts at t=0, content starts at t0 + first_seg.start*ratio.
            # So t0 must satisfy: t0 + first_seg.start*ratio >= 0
            # And the segment must end before video ends: t0 + first_seg.end*ratio <= duration
            t0_lo = max(-float(first_seg.start * _FPS_RATIO), 0.0)
            t0_hi = max(t0_lo + step, float(video_meta.duration) - float(first_seg.end * _FPS_RATIO))
            wide_t0_candidates = np.arange(t0_lo, t0_hi + step / 2.0, step)
            best_wide_score = -1e18
            best_wide_t0 = float(t0_lo)
            for candidate_t0 in wide_t0_candidates:
                score = content_match_score(
                    phone_video, H, target_width, target_height,
                    float(candidate_t0), first_seg, sync_cfg,
                )
                if not math.isnan(score) and score > best_wide_score:
                    best_wide_score = float(score)
                    best_wide_t0 = float(candidate_t0)
            leader_based_t0 = best_wide_t0
            wide_scan_performed = True
            msg = (
                f"Wide noleader scan: best_t0={best_wide_t0:.3f}s  "
                f"score={best_wide_score:.4f}  step={step:.2f}s  "
                f"candidates={len(wide_t0_candidates)}"
            )
            warnings.append(msg)
            log(f"[coarse-sync/noleader] {msg}", verbose)
        if not wide_scan_performed:
            leader_based_t0 = -float(first_seg.start * _FPS_RATIO)
            warnings.append(
                "Wide scan skipped (no video_meta or src_mp4 unavailable); "
                "defaulting leader_based_t0=0 - first_seg.start."
            )

    search_offsets = np.arange(
        -sync_cfg.coarse_search_range_sec,
        sync_cfg.coarse_search_range_sec + sync_cfg.coarse_search_step_sec / 2.0,
        sync_cfg.coarse_search_step_sec,
    )
    rows: List[Dict[str, Any]] = []
    best_score = -1e18
    best_t0 = float(leader_based_t0)
    for off in search_offsets:
        candidate_t0 = float(leader_based_t0 + off)
        score = content_match_score(phone_video, H, target_width, target_height, candidate_t0, first_seg, sync_cfg)
        rows.append({"offset": float(off), "candidate_t0": candidate_t0, "content_match_score": score})
        if not math.isnan(score) and score > best_score:
            best_score = float(score)
            best_t0 = candidate_t0

    table = pd.DataFrame(rows)
    table_csv = output_dirs["sync"] / "coarse_sync_content_match.csv"
    table.to_csv(table_csv, index=False, encoding="utf-8-sig")
    save_json(output_dirs["sync"] / "leader_runs.json", {"leader_runs": leader_runs, "leader_scan": leader_df.to_dict(orient="records")})

    method = "leader+content_match" if selected_leader is not None else "noleader_wide+content_match"
    if math.isnan(best_score):
        warnings.append("Reference content matching unavailable or failed; coarse_t0 = leader_based_t0")
        best_score_out: Optional[float] = None
        method = "leader_only" if selected_leader is not None else "noleader_fallback"
    else:
        best_score_out = best_score
    log(f"[coarse-sync] method={method} coarse_t0={best_t0:.3f} best_score={best_score_out}", verbose)
    return CoarseSyncResult(
        leader_runs=list(leader_runs),
        selected_leader=selected_leader,
        leader_anchor_sec=leader_anchor_sec,
        leader_based_t0=leader_based_t0,
        content_match_table_csv=str(table_csv),
        best_content_match_score=best_score_out,
        coarse_t0=float(best_t0),
        method=method,
        warnings=warnings,
    )


# ============================================================
# Decode core using runner on in-memory rectified stream
# ============================================================

def decode_segment_with_runner_stream(
    runner_mod,
    phone_video: Path,
    H: np.ndarray,
    target_width: int,
    target_height: int,
    payload_raw: np.ndarray,
    payload_meta: Mapping[str, Any],
    segment_start_frame: int,
    segment_end_frame: int,
    max_frames: Optional[int],
    decode_cfg: DecodeConfig,
    channel_order: Tuple[int, int, int] = (0, 1, 2),
):
    packet = encode_packet_from_meta(runner_mod, payload_raw=payload_raw, meta=payload_meta)
    cfg = runner_mod.WMConfig(**payload_meta["cfg"])
    shot_plan_path = Path(payload_meta["shot_plan_json"])
    if not shot_plan_path.exists():
        raise FileNotFoundError(f"shot_plan_json not found: {shot_plan_path}")
    shot_plan = json.loads(shot_plan_path.read_text(encoding="utf-8"))
    spec = InMemoryRectifiedSpec(
        source_video=Path(phone_video),
        start_frame=int(max(0, segment_start_frame)),
        end_frame=int(max(0, segment_end_frame)),
        H=np.asarray(H, dtype=np.float64),
        target_width=int(target_width),
        target_height=int(target_height),
        channel_order=channel_order,
    )
    kwargs = dict(
        shot_plan=shot_plan,
        embed_len=int(packet["embed"].size),
        cfg=cfg,
        max_frames=max_frames,
    )
    sig = inspect.signature(runner_mod.decode_soft_scores_v9)
    if "verbose_every" in sig.parameters:
        kwargs["verbose_every"] = int(decode_cfg.verbose_every)
    with patched_videocapture_for_runner(runner_mod, spec) as uri:
        kwargs["wm_mp4"] = uri
        scores = runner_mod.decode_soft_scores_v9(**kwargs)
    rec = runner_mod.recover_payload_from_scores_v9(
        score_vec=scores,
        packet_meta=packet,
        payload_raw=payload_raw,
        cfg=cfg,
    )
    return packet, rec


# ============================================================
# Fine sync / micro-search
# ============================================================

def evaluate_t0_candidate(
    runner_mod,
    phone_video: Path,
    H: np.ndarray,
    target_width: int,
    target_height: int,
    video_meta: VideoMeta,
    seg: SegmentSpec,
    candidate_t0: float,
    decode_cfg: DecodeConfig,
    max_frames: int,
) -> Dict[str, Any]:
    payload_raw = load_bits_txt(seg.payload_raw_txt)
    payload_meta = json.loads(seg.payload_meta_json.read_text(encoding="utf-8"))
    start_sec = float(candidate_t0 + seg.start * _FPS_RATIO)
    end_sec = float(candidate_t0 + seg.end * _FPS_RATIO)
    start_frame = int(round(max(0.0, start_sec) * video_meta.fps))
    end_frame = int(round(min(video_meta.duration, end_sec) * video_meta.fps))
    if end_frame <= start_frame + 2:
        return {
            "candidate_t0": float(candidate_t0),
            "start_sec": start_sec,
            "preamble_corr": -1.0,
            "raw_ber_before": 1.0,
            "recover_status": "INVALID_RANGE",
        }
    _, rec = decode_segment_with_runner_stream(
        runner_mod=runner_mod,
        phone_video=phone_video,
        H=H,
        target_width=target_width,
        target_height=target_height,
        payload_raw=payload_raw,
        payload_meta=payload_meta,
        segment_start_frame=start_frame,
        segment_end_frame=end_frame,
        max_frames=max_frames,
        decode_cfg=decode_cfg,
    )
    return {
        "candidate_t0": float(candidate_t0),
        "start_sec": start_sec,
        "preamble_corr": float(rec.get("preamble_corr", -1.0)),
        "raw_ber_before": float(rec.get("raw_ber_before", 1.0)),
        "recover_status": rec.get("recover_status"),
    }


def select_best_sync_row(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        raise RuntimeError("Empty sync candidate table")
    df2 = df.copy()
    df2["preamble_corr_rank"] = df2["preamble_corr"].fillna(-1.0)
    df2["raw_ber_rank"] = df2["raw_ber_before"].fillna(1.0)
    df2 = df2.sort_values(by=["preamble_corr_rank", "raw_ber_rank"], ascending=[False, True]).reset_index(drop=True)
    return df2.iloc[0]


def save_sync_plot(df: pd.DataFrame, out_png: Path, title: str) -> None:
    if df.empty:
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    x = df["offset"] if "offset" in df.columns else (df["candidate_t0"] - float(df.iloc[0]["candidate_t0"]))
    ax1.plot(x, df["preamble_corr"], "o-", markersize=4)
    ax1.axhline(0.5, color="gray", linestyle="--", alpha=0.4)
    ax1.set_ylabel("preamble_corr")
    ax1.set_title(title)
    ax1.grid(True, alpha=0.3)
    ax2.plot(x, df["raw_ber_before"], "o-", markersize=4, color="red")
    ax2.axhline(0.5, color="gray", linestyle="--", alpha=0.4)
    ax2.set_ylabel("raw_ber_before")
    ax2.set_xlabel("offset, sec")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_sync_search(
    phase_name: str,
    runner_mod,
    phone_video: Path,
    H: np.ndarray,
    target_width: int,
    target_height: int,
    video_meta: VideoMeta,
    seg: SegmentSpec,
    base_t0: float,
    search_range_sec: float,
    step_sec: float,
    max_frames: int,
    decode_cfg: DecodeConfig,
    output_dir: Path,
    verbose: bool,
) -> FineSyncResult:
    offsets = np.arange(-search_range_sec, search_range_sec + step_sec / 2, step_sec)
    rows: List[Dict[str, Any]] = []
    for off in offsets:
        cand_t0 = float(base_t0 + off)
        row = evaluate_t0_candidate(
            runner_mod=runner_mod,
            phone_video=phone_video,
            H=H,
            target_width=target_width,
            target_height=target_height,
            video_meta=video_meta,
            seg=seg,
            candidate_t0=cand_t0,
            decode_cfg=decode_cfg,
            max_frames=max_frames,
        )
        row["offset"] = float(off)
        rows.append(row)
    df = pd.DataFrame(rows)
    best = select_best_sync_row(df)
    csv_path = output_dir / f"{phase_name}_sync.csv"
    json_path = output_dir / f"{phase_name}_sync.json"
    plot_path = output_dir / f"{phase_name}_sync.png"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    save_json(json_path, df.to_dict(orient="records"))
    save_sync_plot(df, plot_path, title=f"{phase_name} sync")
    log(
        f"[{phase_name}] base_t0={base_t0:.3f} best_t0={float(best['candidate_t0']):.3f} best_preamble={float(best['preamble_corr']):.4f} best_raw_ber={float(best['raw_ber_before']):.4f}",
        verbose,
    )
    return FineSyncResult(
        base_t0=float(base_t0),
        best_t0=float(best["candidate_t0"]),
        best_offset=float(best["offset"]),
        best_preamble_corr=float(best["preamble_corr"]),
        best_raw_ber_before=float(best["raw_ber_before"]),
        phase=phase_name,
        table_csv=str(csv_path),
        table_json=str(json_path),
        plot_png=str(plot_path),
    )


# ============================================================
# Channel diagnostic (optional but useful)
# ============================================================

def run_channel_diagnostic(
    runner_mod,
    phone_video: Path,
    H: np.ndarray,
    target_width: int,
    target_height: int,
    video_meta: VideoMeta,
    seg: SegmentSpec,
    t0: float,
    decode_cfg: DecodeConfig,
    max_frames: int,
    out_dir: Path,
    verbose: bool,
) -> Tuple[Tuple[int, int, int], Path]:
    payload_raw = load_bits_txt(seg.payload_raw_txt)
    payload_meta = json.loads(seg.payload_meta_json.read_text(encoding="utf-8"))
    start_frame = int(round(max(0.0, t0 + seg.start * _FPS_RATIO) * video_meta.fps))
    end_frame = int(round(min(video_meta.duration, t0 + seg.end * _FPS_RATIO) * video_meta.fps))
    perms = {
        (0, 1, 2): "BGR",
        (0, 2, 1): "BRG",
        (1, 0, 2): "GBR",
        (1, 2, 0): "GRB",
        (2, 0, 1): "RBG",
        (2, 1, 0): "RGB",
    }
    rows = []
    for perm, name in perms.items():
        _, rec = decode_segment_with_runner_stream(
            runner_mod=runner_mod,
            phone_video=phone_video,
            H=H,
            target_width=target_width,
            target_height=target_height,
            payload_raw=payload_raw,
            payload_meta=payload_meta,
            segment_start_frame=start_frame,
            segment_end_frame=end_frame,
            max_frames=max_frames,
            decode_cfg=decode_cfg,
            channel_order=perm,
        )
        rows.append({
            "perm": "".join(map(str, perm)),
            "label": name,
            "preamble_corr": float(rec.get("preamble_corr", -1.0)),
            "raw_ber_before": float(rec.get("raw_ber_before", 1.0)),
            "crc_ok_before": bool(rec.get("crc_ok_before", False)),
            "recover_status": rec.get("recover_status"),
        })
    df = pd.DataFrame(rows).sort_values(by=["preamble_corr", "raw_ber_before"], ascending=[False, True]).reset_index(drop=True)
    csv_path = out_dir / "channel_diagnostic.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    best_perm = tuple(int(x) for x in df.iloc[0]["perm"])
    log(f"[channel-diagnostic] best={df.iloc[0]['label']} preamble={df.iloc[0]['preamble_corr']:.4f}", verbose)
    return best_perm, csv_path


# ============================================================
# Quad refinement
# ============================================================

def generate_quad_candidates(base_quad: Quad, cfg: QuadRefineConfig) -> List[Tuple[float, float, float, float, float, Quad]]:
    """Generate all (dx, dy, scale, top_skew, bottom_skew, quad) refinement candidates.

    Candidates are sorted by L2 distance from the identity perturbation
    (dx=0, dy=0, scale=1.0, skews=0) before max_candidates truncation.
    This guarantees that when the full grid exceeds max_candidates, the most
    central and statistically most-likely-correct candidates are always evaluated
    regardless of enumeration order.

    Scale deviation is weighted by 100 to make a 1%-scale change (~10px on 1080p)
    comparable in cost to a 10px translation.
    """
    candidates: List[Tuple[float, float, float, float, float, Quad]] = []
    for dx in cfg.dx_values:
        for dy in cfg.dy_values:
            for sc in cfg.scale_values:
                for top_skew in cfg.top_skew_values:
                    for bottom_skew in cfg.bottom_skew_values:
                        q = refine_quad(base_quad, dx=dx, dy=dy, scale=sc, top_skew=top_skew, bottom_skew=bottom_skew)
                        candidates.append((dx, dy, sc, top_skew, bottom_skew, q))
    # Sort by weighted L2 distance from identity so truncation keeps the best candidates.
    candidates.sort(
        key=lambda c: c[0] ** 2 + c[1] ** 2 + (c[2] - 1.0) ** 2 * 100.0 + c[3] ** 2 + c[4] ** 2
    )
    if len(candidates) > cfg.max_candidates:
        candidates = candidates[: cfg.max_candidates]
    return candidates


def run_quad_refine_search(
    runner_mod,
    phone_video: Path,
    base_quad: Quad,
    target_width: int,
    target_height: int,
    video_meta: VideoMeta,
    pilot_seg: SegmentSpec,
    best_t0: float,
    refine_cfg: QuadRefineConfig,
    decode_cfg: DecodeConfig,
    out_dir: Path,
    verbose: bool,
) -> QuadRefineResult:
    if not refine_cfg.enable_quad_refine:
        return QuadRefineResult(
            enabled=False,
            base_quad=base_quad,
            best_quad=base_quad,
            table_csv=None,
            table_json=None,
            plot_png=None,
            best_preamble_corr=None,
            best_raw_ber_before=None,
        )
    payload_raw = load_bits_txt(pilot_seg.payload_raw_txt)
    payload_meta = json.loads(pilot_seg.payload_meta_json.read_text(encoding="utf-8"))
    start_frame = int(round(max(0.0, best_t0 + pilot_seg.start * _FPS_RATIO) * video_meta.fps))
    end_frame = int(round(min(video_meta.duration, best_t0 + pilot_seg.end * _FPS_RATIO) * video_meta.fps))
    rows: List[Dict[str, Any]] = []
    candidates = generate_quad_candidates(base_quad, refine_cfg)
    log(f"[quad-refine] candidates={len(candidates)}", verbose)
    for dx, dy, sc, top_skew, bottom_skew, quad in candidates:
        H = compute_homography_any(quad, target_width, target_height)
        _, rec = decode_segment_with_runner_stream(
            runner_mod=runner_mod,
            phone_video=phone_video,
            H=H,
            target_width=target_width,
            target_height=target_height,
            payload_raw=payload_raw,
            payload_meta=payload_meta,
            segment_start_frame=start_frame,
            segment_end_frame=end_frame,
            max_frames=refine_cfg.pilot_max_frames,
            decode_cfg=decode_cfg,
        )
        rows.append({
            "dx": float(dx),
            "dy": float(dy),
            "scale": float(sc),
            "top_skew": float(top_skew),
            "bottom_skew": float(bottom_skew),
            "quad": quad,
            "preamble_corr": float(rec.get("preamble_corr", -1.0)),
            "raw_ber_before": float(rec.get("raw_ber_before", 1.0)),
        })
    df = pd.DataFrame(rows)
    df2 = df.copy()
    df2 = df2.sort_values(by=["preamble_corr", "raw_ber_before"], ascending=[False, True]).reset_index(drop=True)
    best = df2.iloc[0]
    csv_path = out_dir / "quad_refine_results.csv"
    json_path = out_dir / "quad_refine_results.json"
    plot_path = out_dir / "quad_refine_results.png"
    df2.to_csv(csv_path, index=False, encoding="utf-8-sig")
    save_json(json_path, df2.to_dict(orient="records"))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(df2["preamble_corr"], df2["raw_ber_before"], s=16)
    ax.set_xlabel("preamble_corr")
    ax.set_ylabel("raw_ber_before")
    ax.set_title("Quad refine candidates")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    best_quad = _as_quad(best["quad"])
    save_json(out_dir / "best_refined_quad.json", {"best_quad": best_quad, "best_row": best.to_dict()})
    log(f"[quad-refine] best preamble={float(best['preamble_corr']):.4f} raw_ber={float(best['raw_ber_before']):.4f}", verbose)
    return QuadRefineResult(
        enabled=True,
        base_quad=base_quad,
        best_quad=best_quad,
        table_csv=str(csv_path),
        table_json=str(json_path),
        plot_png=str(plot_path),
        best_preamble_corr=float(best["preamble_corr"]),
        best_raw_ber_before=float(best["raw_ber_before"]),
    )


# ============================================================
# Full decode / artifacts
# ============================================================

def save_decode_artifacts(runner_mod, decode_dir: Path, bits: int, payload_raw: np.ndarray, payload_rec: np.ndarray) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    bits_dir = decode_dir / f"bits{bits}"
    bits_dir.mkdir(parents=True, exist_ok=True)
    payload_rec_txt = bits_dir / "payload_rec.txt"
    wm_gt_png = bits_dir / "wm_gt.png"
    wm_rec_png = bits_dir / "wm_rec.png"
    wm_xor_png = bits_dir / "wm_xor.png"

    payload_rec_txt.write_text(bits_to_str_local(payload_rec), encoding="utf-8")
    xor = (payload_raw.astype(np.uint8) ^ payload_rec.astype(np.uint8)).astype(np.uint8)
    if hasattr(runner_mod, "bits_to_png"):
        runner_mod.bits_to_png(payload_raw, wm_gt_png, scale=10)
        runner_mod.bits_to_png(payload_rec, wm_rec_png, scale=10)
        runner_mod.bits_to_png(xor, wm_xor_png, scale=10)
    else:
        bits_to_png_local(payload_raw, wm_gt_png, scale=10)
        bits_to_png_local(payload_rec, wm_rec_png, scale=10)
        bits_to_png_local(xor, wm_xor_png, scale=10)
    return str(payload_rec_txt), str(wm_gt_png), str(wm_rec_png), str(wm_xor_png)


def decode_one_segment_streaming(
    runner_mod,
    phone_video: Path,
    best_quad: Quad,
    target_width: int,
    target_height: int,
    video_meta: VideoMeta,
    seg: SegmentSpec,
    best_t0: float,
    decode_cfg: DecodeConfig,
    decode_out_dir: Path,
    verbose: bool,
    channel_order: Tuple[int, int, int] = (0, 1, 2),
) -> DecodeBitsResult:
    H = compute_homography_any(best_quad, target_width, target_height)
    payload_raw = load_bits_txt(seg.payload_raw_txt)
    payload_meta = json.loads(seg.payload_meta_json.read_text(encoding="utf-8"))
    start_sec = float(best_t0 + seg.start * _FPS_RATIO)
    end_sec = float(best_t0 + seg.end * _FPS_RATIO)
    start_frame = int(round(max(0.0, start_sec) * video_meta.fps))
    end_frame = int(round(min(video_meta.duration, end_sec) * video_meta.fps))
    _, rec = decode_segment_with_runner_stream(
        runner_mod=runner_mod,
        phone_video=phone_video,
        H=H,
        target_width=target_width,
        target_height=target_height,
        payload_raw=payload_raw,
        payload_meta=payload_meta,
        segment_start_frame=start_frame,
        segment_end_frame=end_frame,
        max_frames=decode_cfg.max_frames_decode,
        decode_cfg=decode_cfg,
        channel_order=channel_order,
    )
    payload_rec = np.asarray(rec.get("payload_rec", payload_raw), dtype=np.uint8)
    payload_rec_txt = wm_gt_png = wm_rec_png = wm_xor_png = None
    if decode_cfg.save_payload_txt or decode_cfg.save_png_previews:
        payload_rec_txt, wm_gt_png, wm_rec_png, wm_xor_png = save_decode_artifacts(
            runner_mod=runner_mod,
            decode_dir=decode_out_dir,
            bits=seg.bits,
            payload_raw=payload_raw,
            payload_rec=payload_rec,
        )
    log(f"[decode bits{seg.bits}] preamble={rec.get('preamble_corr')} raw_ber={rec.get('raw_ber_before')}", verbose)
    return DecodeBitsResult(
        bits=int(seg.bits),
        segment_start_sec=float(start_sec),
        segment_end_sec=float(end_sec),
        segment_start_frame=int(start_frame),
        segment_end_frame=int(end_frame),
        raw_ber_before=float(rec.get("raw_ber_before")) if rec.get("raw_ber_before") is not None else None,
        raw_ber_after=float(rec.get("raw_ber_after", rec.get("raw_ber"))) if rec.get("raw_ber_after", rec.get("raw_ber")) is not None else None,
        coded_ber_before=float(rec.get("coded_ber_before")) if rec.get("coded_ber_before") is not None else None,
        coded_ber_after=float(rec.get("coded_ber_after", rec.get("coded_ber"))) if rec.get("coded_ber_after", rec.get("coded_ber")) is not None else None,
        crc_ok_before=bool(rec.get("crc_ok_before")) if rec.get("crc_ok_before") is not None else None,
        crc_ok_after=bool(rec.get("crc_ok_after", rec.get("crc_ok"))) if rec.get("crc_ok_after", rec.get("crc_ok")) is not None else None,
        xor_zero_before=bool(rec.get("xor_zero_before")) if rec.get("xor_zero_before") is not None else None,
        xor_zero_after=bool(rec.get("xor_zero_after", rec.get("xor_zero"))) if rec.get("xor_zero_after", rec.get("xor_zero")) is not None else None,
        payload_success=bool(rec.get("payload_success", rec.get("xor_zero"))) if rec.get("payload_success", rec.get("xor_zero")) is not None else None,
        packet_success=bool(rec.get("packet_success", rec.get("crc_ok"))) if rec.get("packet_success", rec.get("crc_ok")) is not None else None,
        recover_status=rec.get("recover_status"),
        recovery_flips=int(rec.get("recovery_flips")) if rec.get("recovery_flips") is not None else None,
        preamble_corr=float(rec.get("preamble_corr")) if rec.get("preamble_corr") is not None else None,
        payload_rec_txt=payload_rec_txt,
        wm_gt_png=wm_gt_png,
        wm_rec_png=wm_rec_png,
        wm_xor_png=wm_xor_png,
    )


def save_final_summary(bits_results: Sequence[DecodeBitsResult], path: Path) -> None:
    df = pd.DataFrame([to_jsonable(x) for x in bits_results])
    df.sort_values(by=["bits"], inplace=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


# ============================================================
# QC helpers (separate from decode path)
# ============================================================

class SafeFFmpegWriter:
    def __init__(self, output_path: Path, width: int, height: int, fps: float, codec: str, ffmpeg_bin: str, preset: str, crf: int):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        if codec == "ffv1":
            cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.width}x{self.height}", "-r", f"{self.fps:.6f}", "-i", "-",
                "-an", "-c:v", "ffv1", str(self.output_path),
            ]
        elif codec == "h264_yuv444p":
            cmd = [
                ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.width}x{self.height}", "-r", f"{self.fps:.6f}", "-i", "-",
                "-an", "-vf", "format=yuv444p", "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv444p", str(self.output_path),
            ]
        else:
            raise ValueError(f"Unsupported QC codec: {codec}")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.closed = False

    def write(self, frame_bgr: np.ndarray) -> None:
        if self.closed:
            raise RuntimeError("writer already closed")
        frame = np.asarray(frame_bgr)
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        assert self.proc.stdin is not None
        self.proc.stdin.write(frame.tobytes())

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        err = self.proc.stderr.read() if self.proc.stderr is not None else b""
        self.proc.wait()
        if self.proc.returncode != 0:
            raise RuntimeError(err.decode("utf-8", errors="ignore"))


def save_qc_artifacts(
    phone_video: Path,
    H: np.ndarray,
    target_width: int,
    target_height: int,
    video_meta: VideoMeta,
    qc_cfg: QCConfig,
    qc_dir: Path,
    verbose: bool,
) -> None:
    if not qc_cfg.save_preview_frames and not qc_cfg.export_rectified_qc_video:
        return
    cap = cv2.VideoCapture(str(phone_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {phone_video}")
    writer = None
    if qc_cfg.export_rectified_qc_video:
        writer = SafeFFmpegWriter(
            output_path=qc_dir / qc_cfg.qc_video_name,
            width=target_width,
            height=target_height,
            fps=video_meta.fps,
            codec=qc_cfg.qc_codec,
            ffmpeg_bin=qc_cfg.ffmpeg_bin,
            preset=qc_cfg.ffmpeg_preset,
            crf=qc_cfg.ffmpeg_crf,
        )
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rect = warp_frame_with_h_any(frame, H, target_width, target_height)
            if writer is not None:
                writer.write(rect)
            if qc_cfg.save_preview_frames and idx % max(1, qc_cfg.preview_every_n_frames) == 0:
                cv2.imwrite(str(qc_dir / f"rect_{idx:06d}.jpg"), rect)
            idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.close()
    log(f"[qc] frames_processed={idx}", verbose)


# ============================================================
# Main orchestration
# ============================================================

def build_configs_from_args(args) -> Tuple[PipelineConfig, SyncConfig, QuadRefineConfig, DecodeConfig, QCConfig]:
    pipe = PipelineConfig(
        phone_video=Path(args.phone_video),
        fixed_quad_json=Path(args.fixed_quad_json),
        session_manifest_json=Path(args.session_manifest_json),
        runner_py=Path(args.runner_py),
        output_dir=Path(args.output_dir),
        screen_segmentation_py=Path(args.screen_segmentation_py) if args.screen_segmentation_py else None,
        target_width=int(args.target_width),
        target_height=int(args.target_height),
        bits_list=tuple(int(x) for x in args.bits),
        leader_mode=str(args.leader_mode),
        verbose=not bool(args.quiet),
    )
    sync = SyncConfig(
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
    )
    refine = QuadRefineConfig(
        enable_quad_refine=not bool(args.disable_quad_refine),
        dx_values=tuple(float(x) for x in args.refine_dx_values),
        dy_values=tuple(float(x) for x in args.refine_dy_values),
        scale_values=tuple(float(x) for x in args.refine_scale_values),
        top_skew_values=tuple(float(x) for x in args.refine_top_skew_values),
        bottom_skew_values=tuple(float(x) for x in args.refine_bottom_skew_values),
        max_candidates=int(args.refine_max_candidates),
        pilot_bits=int(args.refine_pilot_bits),
        pilot_max_frames=int(args.refine_pilot_max_frames),
    )
    decode = DecodeConfig(
        max_frames_decode=int(args.max_frames_decode) if args.max_frames_decode is not None else None,
        save_payload_txt=True,
        save_png_previews=True,
        save_summary_csv=True,
        save_run_manifest=True,
        verbose_every=int(args.runner_verbose_every),
    )
    qc = QCConfig(
        save_plots=True,
        save_preview_frames=bool(args.qc_preview_frames),
        preview_every_n_frames=int(args.qc_preview_every_n_frames),
        export_rectified_qc_video=bool(args.export_qc_video),
        qc_codec=str(args.qc_codec),
        qc_video_name=str(args.qc_video_name),
        ffmpeg_bin=str(args.ffmpeg_bin),
        ffmpeg_preset=str(args.ffmpeg_preset),
        ffmpeg_crf=int(args.ffmpeg_crf),
    )
    return pipe, sync, refine, decode, qc


def run_pipeline(
    pipe_cfg: PipelineConfig,
    sync_cfg: SyncConfig,
    refine_cfg: QuadRefineConfig,
    decode_cfg: DecodeConfig,
    qc_cfg: QCConfig,
) -> PipelineRunResult:
    verbose = pipe_cfg.verbose
    out_dirs = prepare_output_dirs(pipe_cfg.output_dir)
    runner_mod = load_runner_module(pipe_cfg.runner_py)
    seg_mod = load_screen_segmentation_module(pipe_cfg.screen_segmentation_py)

    if pipe_cfg.leader_mode not in SUPPORTED_LEADERS:
        raise ValueError(f"leader_mode must be one of {SUPPORTED_LEADERS}")

    phone_video = Path(pipe_cfg.phone_video)
    if not phone_video.exists():
        raise FileNotFoundError(f"phone video not found: {phone_video}")
    video_meta = probe_video(phone_video)
    manifest = load_manifest(pipe_cfg.session_manifest_json)
    segments = extract_content_segments(
        manifest,
        pipe_cfg.bits_list,
        manifest_path=Path(pipe_cfg.session_manifest_json),
    )
    first_seg = segments[0]
    fixed_quad = load_fixed_quad_any(pipe_cfg.fixed_quad_json, seg_mod=seg_mod)
    H_fixed = compute_homography_any(fixed_quad, pipe_cfg.target_width, pipe_cfg.target_height, seg_mod=seg_mod)

    global _FPS_RATIO
    _FPS_RATIO = load_fps_ratio(pipe_cfg.fixed_quad_json, manifest)
    log(f"[fps] applying drift correction: ratio={_FPS_RATIO:.6f}", verbose)

    log(f"[bootstrap] video={phone_video}", verbose)
    log(f"[bootstrap] runner={pipe_cfg.runner_py}", verbose)
    log(f"[bootstrap] bits={list(pipe_cfg.bits_list)}", verbose)

    # leader detection in-memory on original phone video
    leader_df, leader_runs = detect_leader_runs(
        phone_video=phone_video,
        H=H_fixed,
        target_width=pipe_cfg.target_width,
        target_height=pipe_cfg.target_height,
        video_meta=video_meta,
        sync_cfg=sync_cfg,
        leader_mode=pipe_cfg.leader_mode,
        verbose=verbose,
    )

    coarse = run_coarse_sync(
        phone_video=phone_video,
        H=H_fixed,
        target_width=pipe_cfg.target_width,
        target_height=pipe_cfg.target_height,
        segments=segments,
        sync_cfg=sync_cfg,
        leader_df=leader_df,
        leader_runs=leader_runs,
        output_dirs=out_dirs,
        verbose=verbose,
        video_meta=video_meta,
    )

    # fine sync by preamble
    fine = run_sync_search(
        phase_name="fine",
        runner_mod=runner_mod,
        phone_video=phone_video,
        H=H_fixed,
        target_width=pipe_cfg.target_width,
        target_height=pipe_cfg.target_height,
        video_meta=video_meta,
        seg=first_seg,
        base_t0=coarse.coarse_t0,
        search_range_sec=sync_cfg.fine_search_range_sec,
        step_sec=sync_cfg.fine_search_step_sec,
        max_frames=sync_cfg.pilot_max_frames,
        decode_cfg=decode_cfg,
        output_dir=out_dirs["sync"],
        verbose=verbose,
    )

    # micro-search around fine best_t0
    micro = run_sync_search(
        phase_name="micro",
        runner_mod=runner_mod,
        phone_video=phone_video,
        H=H_fixed,
        target_width=pipe_cfg.target_width,
        target_height=pipe_cfg.target_height,
        video_meta=video_meta,
        seg=first_seg,
        base_t0=fine.best_t0,
        search_range_sec=sync_cfg.micro_search_range_sec,
        step_sec=sync_cfg.micro_search_step_sec,
        max_frames=sync_cfg.pilot_max_frames,
        decode_cfg=decode_cfg,
        output_dir=out_dirs["sync"],
        verbose=verbose,
    )

    # channel diagnostic around best t0 (diagnostic only, but keep note)
    channel_perm, channel_diag_csv = run_channel_diagnostic(
        runner_mod=runner_mod,
        phone_video=phone_video,
        H=H_fixed,
        target_width=pipe_cfg.target_width,
        target_height=pipe_cfg.target_height,
        video_meta=video_meta,
        seg=first_seg,
        t0=micro.best_t0,
        decode_cfg=decode_cfg,
        max_frames=min(sync_cfg.pilot_max_frames, 2000),
        out_dir=out_dirs["sync"],
        verbose=verbose,
    )

    # quad refinement on pilot segment, after micro sync
    quad_refine = run_quad_refine_search(
        runner_mod=runner_mod,
        phone_video=phone_video,
        base_quad=fixed_quad,
        target_width=pipe_cfg.target_width,
        target_height=pipe_cfg.target_height,
        video_meta=video_meta,
        pilot_seg=next((s for s in segments if s.bits == refine_cfg.pilot_bits), first_seg),
        best_t0=micro.best_t0,
        refine_cfg=refine_cfg,
        decode_cfg=decode_cfg,
        out_dir=out_dirs["quad"],
        verbose=verbose,
    )

    best_quad = quad_refine.best_quad if quad_refine.enabled else fixed_quad

    # full decode — use best channel permutation from the diagnostic
    # channel_perm is (0,1,2) when the diagnostic found no better ordering
    bits_results: List[DecodeBitsResult] = []
    for seg in segments:
        res = decode_one_segment_streaming(
            runner_mod=runner_mod,
            phone_video=phone_video,
            best_quad=best_quad,
            target_width=pipe_cfg.target_width,
            target_height=pipe_cfg.target_height,
            video_meta=video_meta,
            seg=seg,
            best_t0=micro.best_t0,
            decode_cfg=decode_cfg,
            decode_out_dir=out_dirs["previews"],
            verbose=verbose,
            channel_order=channel_perm,
        )
        bits_results.append(res)

    final_summary_csv = out_dirs["root"] / "final_summary.csv"
    save_final_summary(bits_results, final_summary_csv)

    # optional QC path: separate, never used for decode decisions
    if qc_cfg.save_preview_frames or qc_cfg.export_rectified_qc_video:
        H_best = compute_homography_any(best_quad, pipe_cfg.target_width, pipe_cfg.target_height, seg_mod=seg_mod)
        save_qc_artifacts(
            phone_video=phone_video,
            H=H_best,
            target_width=pipe_cfg.target_width,
            target_height=pipe_cfg.target_height,
            video_meta=video_meta,
            qc_cfg=qc_cfg,
            qc_dir=out_dirs["qc"],
            verbose=verbose,
        )

    warnings: List[str] = []
    warnings.extend(coarse.warnings)
    if channel_perm != (0, 1, 2):
        warnings.append(f"Channel diagnostic suggests best permutation={channel_perm}")

    run_result = PipelineRunResult(
        phone_video=str(pipe_cfg.phone_video),
        fixed_quad_json=str(pipe_cfg.fixed_quad_json),
        session_manifest_json=str(pipe_cfg.session_manifest_json),
        runner_py=str(pipe_cfg.runner_py),
        output_dir=str(pipe_cfg.output_dir),
        video_meta=video_meta,
        leader_mode=pipe_cfg.leader_mode,
        coarse_sync=coarse,
        fine_sync=fine,
        micro_sync=micro,
        quad_refine=quad_refine,
        bits_results=bits_results,
        final_summary_csv=str(final_summary_csv),
        run_manifest_json=str(out_dirs["root"] / "run_manifest.json"),
        warnings=warnings,
    )
    save_json(out_dirs["root"] / "run_manifest.json", {
        "version": VERSION,
        "channel_diagnostic_csv": str(channel_diag_csv),
        "best_channel_permutation": channel_perm,
        "result": run_result,
    })
    return run_result


# ============================================================
# CLI
# ============================================================

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Project 2293 / watermark phone decode pipeline v5 stream")
    p.add_argument("--phone-video", required=True)
    p.add_argument("--fixed-quad-json", required=True)
    p.add_argument("--session-manifest-json", required=True)
    p.add_argument("--runner-py", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--screen-segmentation-py", default=None)

    p.add_argument("--target-width", type=int, default=1920)
    p.add_argument("--target-height", type=int, default=1080)
    p.add_argument("--bits", nargs="+", type=int, default=list(SUPPORTED_BITS))
    p.add_argument("--leader-mode", choices=list(SUPPORTED_LEADERS), default="black")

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
                   help="Step size (seconds) for the wide content-match scan when no leader "
                        "is detected. Larger values are faster but may miss a tight anchor.")

    p.add_argument("--fine-search-range-sec", type=float, default=1.5)
    p.add_argument("--fine-search-step-sec", type=float, default=0.20)
    p.add_argument("--micro-search-range-sec", type=float, default=0.60)
    p.add_argument("--micro-search-step-sec", type=float, default=0.05)
    p.add_argument("--pilot-max-frames", type=int, default=2500)

    p.add_argument("--disable-quad-refine", action="store_true")
    p.add_argument("--refine-dx-values", nargs="+", type=float, default=[-6.0, -3.0, 0.0, 3.0, 6.0])
    p.add_argument("--refine-dy-values", nargs="+", type=float, default=[-6.0, -3.0, 0.0, 3.0, 6.0])
    p.add_argument("--refine-scale-values", nargs="+", type=float, default=[0.9925, 1.0, 1.0075])
    p.add_argument("--refine-top-skew-values", nargs="+", type=float, default=[-2.0, 0.0, 2.0])
    p.add_argument("--refine-bottom-skew-values", nargs="+", type=float, default=[-2.0, 0.0, 2.0])
    p.add_argument("--refine-max-candidates", type=int, default=225)
    p.add_argument("--refine-pilot-bits", type=int, default=35)
    p.add_argument("--refine-pilot-max-frames", type=int, default=2200)

    p.add_argument("--max-frames-decode", type=int, default=None)
    p.add_argument("--runner-verbose-every", type=int, default=12000)

    p.add_argument("--qc-preview-frames", action="store_true")
    p.add_argument("--qc-preview-every-n-frames", type=int, default=600)
    p.add_argument("--export-qc-video", action="store_true")
    p.add_argument("--qc-codec", choices=["ffv1", "h264_yuv444p"], default="ffv1")
    p.add_argument("--qc-video-name", default="qc_rectified.mkv")
    p.add_argument("--ffmpeg-bin", default="ffmpeg")
    p.add_argument("--ffmpeg-preset", default="ultrafast")
    p.add_argument("--ffmpeg-crf", type=int, default=0)

    p.add_argument("--quiet", action="store_true")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    pipe_cfg, sync_cfg, refine_cfg, decode_cfg, qc_cfg = build_configs_from_args(args)
    result = run_pipeline(pipe_cfg, sync_cfg, refine_cfg, decode_cfg, qc_cfg)
    print(f"final_summary_csv = {result.final_summary_csv}")
    print(f"run_manifest_json = {result.run_manifest_json}")


if __name__ == "__main__":
    main()

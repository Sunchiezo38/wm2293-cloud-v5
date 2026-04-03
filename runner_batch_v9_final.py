from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


# =========================
# STABLE CV2
# =========================
cv2.setNumThreads(1)
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
DEFAULT_MODES = {"fhd": 1080, "hd": 720, "sd": 480}
DEFAULT_LENGTHS = [35, 64, 128, 256, 512, 1024]
SYNC_PREAMBLE_BITS = "1110001001001010111000100100101"  # 31 bits, fixed deterministic preamble


# =========================
# UTIL
# =========================
def ts() -> str:
    return time.strftime("%H:%M:%S")


def log(tag: str, msg: str) -> None:
    print(f"[{ts()}] [{tag}] {msg}", flush=True)


def sanitize_name(s: str) -> str:
    s = s.replace("｜", "|")
    s = re.sub(r"[^\w\-\.\(\) ]+", "_", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:160] if len(s) > 160 else s


def ensure_even(x: int) -> int:
    return x if (x % 2 == 0) else (x - 1)


def list_videos(raw_dir: Path) -> List[Path]:
    vids = []
    for p in raw_dir.iterdir():
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            vids.append(p)
    vids.sort()
    return vids


def ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH")
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe not found in PATH")


def ffmpeg_cmd(args: List[str]) -> None:
    ensure_ffmpeg()
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"] + args
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + p.stderr.decode("utf-8", errors="ignore"))


# =========================
# VIDEO / IO
# =========================
def ffprobe_video(video_path: Path) -> Dict[str, Any]:
    ensure_ffmpeg()
    cmd = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_streams", "-show_format",
        str(video_path),
    ]
    data = json.loads(subprocess.check_output(cmd, text=True, encoding="utf-8"))
    v = next(s for s in data["streams"] if s.get("codec_type") == "video")
    fr = v.get("avg_frame_rate", "0/0")
    a, b = fr.split("/")
    fps = float(a) / float(b) if float(b) != 0 else 30.0
    return {
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": fps,
        "pix_fmt": v.get("pix_fmt", "unknown"),
        "duration": float(data["format"].get("duration", 0.0)),
        "codec_name": v.get("codec_name", "unknown"),
    }


def ensure_scaled_video(src: Path, dst: Path, height: int, crf: int = 18) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd([
        "-y", "-i", str(src),
        "-vf", f"scale=-2:{int(height)}",
        "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p", "-crf", str(crf),
        str(dst),
    ])


def ffmpeg_pipe_writer(out_mp4: Path, w: int, h: int, fps: float, crf: int) -> subprocess.Popen:
    ensure_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}",
        "-r", f"{fps:.6f}",
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


# =========================
# PAYLOAD
# =========================
def payload_shape(L: int) -> Tuple[int, int]:
    if L == 35:
        return (5, 7)
    if L == 64:
        return (8, 8)
    if L == 128:
        return (8, 16)
    if L == 256:
        return (16, 16)
    if L == 512:
        return (16, 32)
    if L == 1024:
        return (32, 32)
    h = int(math.floor(math.sqrt(L)))
    w = int(math.ceil(L / h))
    return (h, w)


def bits_to_str(bits: np.ndarray) -> str:
    return "".join(map(str, bits.astype(np.uint8).ravel().tolist()))


def str_to_bits(s: str) -> np.ndarray:
    return np.array([1 if ch == "1" else 0 for ch in s.strip()], dtype=np.uint8)


def bits_to_png(bits01: np.ndarray, out_png: Path, scale: int = 10) -> None:
    if Image is None:
        return
    bits01 = bits01.astype(np.uint8).ravel()
    h, w = payload_shape(int(bits01.size))
    img = np.zeros((h * w,), dtype=np.uint8)
    img[: bits01.size] = bits01 * 255
    img = img.reshape(h, w)
    img = np.kron(img, np.ones((scale, scale), dtype=np.uint8))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(out_png)


def bits_ber(gt: np.ndarray, rec: np.ndarray) -> float:
    gt = gt.astype(np.uint8).ravel()
    rec = rec.astype(np.uint8).ravel()
    return float(np.mean(gt != rec))


def sha256_bits(bits: np.ndarray) -> str:
    return hashlib.sha256(bits.astype(np.uint8).tobytes()).hexdigest()


def crc32_bits(bits: np.ndarray) -> np.ndarray:
    packed = np.packbits(bits.astype(np.uint8))
    crc = zlib.crc32(packed.tobytes()) & 0xFFFFFFFF
    return np.array([(crc >> (31 - i)) & 1 for i in range(32)], dtype=np.uint8)


def gen_payload(L: int, seed: int = 2293) -> np.ndarray:
    rng = np.random.default_rng(seed + L * 101)
    return rng.integers(0, 2, size=(L,), dtype=np.uint8)


def build_sync_preamble() -> np.ndarray:
    return str_to_bits(SYNC_PREAMBLE_BITS)


def encode_payload_bits(payload_raw: np.ndarray, rep: int = 3, use_crc: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    payload_raw = payload_raw.astype(np.uint8).ravel()
    coded = payload_raw.copy()
    if use_crc:
        coded = np.concatenate([coded, crc32_bits(payload_raw)])
    if rep > 1:
        coded = np.repeat(coded, rep)
    preamble = build_sync_preamble()
    embed_bits = np.concatenate([preamble, coded]).astype(np.uint8)
    return coded.astype(np.uint8), embed_bits


def decode_payload_bits(embed_rec: np.ndarray, raw_len: int, rep: int = 3, use_crc: bool = True) -> Tuple[np.ndarray, bool, np.ndarray, float]:
    embed_rec = embed_rec.astype(np.uint8).ravel()
    preamble = build_sync_preamble()
    if len(embed_rec) < len(preamble):
        raise RuntimeError("decoded embed sequence is shorter than sync preamble")

    preamble_rec = embed_rec[: len(preamble)]
    preamble_corr = 1.0 - bits_ber(preamble, preamble_rec)

    coded = embed_rec[len(preamble):]
    if rep > 1:
        n = (len(coded) // rep) * rep
        coded = coded[:n].reshape(-1, rep)
        coded = (coded.mean(axis=1) >= 0.5).astype(np.uint8)

    need = raw_len + (32 if use_crc else 0)
    if len(coded) < need:
        raise RuntimeError(f"decoded coded payload too short: got={len(coded)}, need={need}")

    coded = coded[:need]
    payload = coded[:raw_len].astype(np.uint8)
    crc_ok = True
    if use_crc:
        crc_gt = crc32_bits(payload)
        crc_rec = coded[raw_len: raw_len + 32]
        crc_ok = bool(np.array_equal(crc_gt, crc_rec))
    return payload, crc_ok, coded.astype(np.uint8), float(preamble_corr)


# =========================
# COLOR / ROI / PN
# =========================
def bgr_to_ycrcb_float(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    return ycc[:, :, 0], ycc[:, :, 1], ycc[:, :, 2]


def set_ycrcb_float(y: np.ndarray, cr: np.ndarray, cb: np.ndarray) -> np.ndarray:
    ycc = np.stack([
        np.clip(y, 0, 255),
        np.clip(cr, 0, 255),
        np.clip(cb, 0, 255),
    ], axis=2).astype(np.uint8)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def make_anchor_rois(H: int, W: int, roi_frac: float, n_rois: int = 5) -> List[Tuple[slice, slice]]:
    side = ensure_even(int(round(min(H, W) * roi_frac)))
    side = max(32, side)
    half = side // 2
    anchors = [
        (0.50, 0.50),
        (0.35, 0.35),
        (0.65, 0.35),
        (0.65, 0.65),
        (0.35, 0.65),
    ]
    out = []
    for ax, ay in anchors[: max(1, n_rois)]:
        cx = int(round(W * ax))
        cy = int(round(H * ay))
        x0 = max(0, min(W - side, cx - half))
        y0 = max(0, min(H - side, cy - half))
        out.append((slice(y0, y0 + side), slice(x0, x0 + side)))
    return out


def make_pn(side: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    P = rng.integers(0, 2, size=(side, side), dtype=np.int8)
    P = (P * 2 - 1).astype(np.float32)
    P /= (np.linalg.norm(P) + 1e-12)
    return P


def make_pn_bank(side: int, n_rois: int, seed: int) -> List[np.ndarray]:
    return [make_pn(side, seed + 1009 * k) for k in range(max(1, n_rois))]


def pick_stride(L: int) -> int:
    cand = [5, 7, 9, 11, 13, 17, 19, 23, 29, 31]
    for s in cand:
        if math.gcd(s, L) == 1:
            return s
    for s in range(3, 199, 2):
        if math.gcd(s, L) == 1:
            return s
    return 1


# =========================
# SHOT ANALYSIS
# =========================
@dataclass
class ShotParams:
    shot_id: int
    start_frame: int
    end_frame: int
    st: float
    motion: float
    gamma_cr: float
    gamma_y_pilot: float
    seg_len: int
    roi_frac: float
    n_rois: int


@dataclass
class WMConfig:
    seg_len_base: int
    roi_frac_base: float
    pn_seed: int
    gamma_y_pilot: float = 0.18
    rep: int = 3
    use_crc: bool = True
    n_rois: int = 5
    pilot_period: int = 8



def _small_features(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    _, cr, cb = bgr_to_ycrcb_float(small)
    cr8 = np.clip(cr, 0, 255).astype(np.uint8)
    hist = cv2.calcHist([cr8], [0], None, [32], [0, 256]).ravel().astype(np.float32)
    hist /= (hist.sum() + 1e-12)
    feat = np.concatenate([hist, gray.reshape(-1).astype(np.float32) / 255.0])
    return feat, gray


def analyze_video_shots(video_path: Path,
                        base_cfg: WMConfig,
                        payload_len: int,
                        max_frames: Optional[int] = None,
                        sample_step: int = 5,
                        min_shot_frames: int = 45) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video for shot analysis: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_frames is not None and max_frames > 0:
        total = min(total, int(max_frames)) if total > 0 else int(max_frames)

    sample_indices: List[int] = []
    diffs: List[float] = []
    acts: List[float] = []
    motions: List[float] = []

    prev_feat = None
    prev_gray = None
    frame_idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if total and frame_idx >= total:
            break
        if frame_idx % sample_step == 0:
            feat, gray = _small_features(fr)
            _, cr, cb = bgr_to_ycrcb_float(fr)
            acts.append(float(0.5 * np.std(cr) + 0.5 * np.std(cb)))
            if prev_feat is None:
                diffs.append(0.0)
                motions.append(0.0)
            else:
                d = float(np.mean(np.abs(feat - prev_feat)))
                m = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))) / 255.0
                diffs.append(d)
                motions.append(m)
            prev_feat = feat
            prev_gray = gray
            sample_indices.append(frame_idx)
        frame_idx += 1
    cap.release()

    if not sample_indices:
        raise RuntimeError("shot analysis collected no samples")

    diffs_np = np.asarray(diffs, dtype=np.float32)
    med = float(np.median(diffs_np))
    mad = float(np.median(np.abs(diffs_np - med))) + 1e-9
    thr = med + 4.0 * mad

    boundaries = [0]
    last_boundary = 0
    for i in range(1, len(sample_indices)):
        if diffs[i] >= thr and (sample_indices[i] - last_boundary) >= min_shot_frames:
            boundaries.append(sample_indices[i])
            last_boundary = sample_indices[i]
    end_frame = frame_idx - 1 if frame_idx > 0 else sample_indices[-1]
    boundaries.append(max(0, end_frame))

    # normalize boundaries
    boundaries = sorted(set(boundaries))
    shots: List[ShotParams] = []

    # percentile anchors for adaptive mapping
    acts_all = np.asarray(acts, dtype=np.float32)
    q1 = float(np.percentile(acts_all, 33))
    q2 = float(np.percentile(acts_all, 66))

    def gamma_from_activity(st: float) -> float:
        if st <= q1:
            return 1.2
        if st <= q2:
            return 1.8
        return 2.4

    def seg_len_from_activity(st: float, base: int) -> int:
        if payload_len >= 512:
            base = max(base + 1, 7)
        if st <= q1:
            return max(base + 1, 6)
        if st <= q2:
            return max(base, 5)
        return max(base - 1, 4)

    def roi_frac_from_activity(st: float, base: float) -> float:
        if payload_len <= 64:
            grow = 1.0
        elif payload_len <= 256:
            grow = 1.08
        elif payload_len == 512:
            grow = 1.18
        else:
            grow = 1.28
        if st <= q1:
            f = base * grow
        elif st <= q2:
            f = base * (grow * 0.95)
        else:
            f = base * (grow * 0.90)
        return float(min(0.34, max(0.18, f)))

    for sid in range(len(boundaries) - 1):
        a = int(boundaries[sid])
        b = int(boundaries[sid + 1])
        if b <= a:
            continue
        idxs = [k for k, fr_idx in enumerate(sample_indices) if a <= fr_idx < b]
        if not idxs:
            continue
        st = float(np.median([acts[k] for k in idxs]))
        motion = float(np.median([motions[k] for k in idxs]))
        shots.append(ShotParams(
            shot_id=sid,
            start_frame=a,
            end_frame=b,
            st=st,
            motion=motion,
            gamma_cr=gamma_from_activity(st),
            gamma_y_pilot=base_cfg.gamma_y_pilot,
            seg_len=seg_len_from_activity(st, base_cfg.seg_len_base),
            roi_frac=roi_frac_from_activity(st, base_cfg.roi_frac_base),
            n_rois=base_cfg.n_rois,
        ))

    if not shots:
        shots.append(ShotParams(
            shot_id=0,
            start_frame=0,
            end_frame=max(1, end_frame),
            st=float(np.median(acts_all)),
            motion=float(np.median(np.asarray(motions, dtype=np.float32))),
            gamma_cr=1.8,
            gamma_y_pilot=base_cfg.gamma_y_pilot,
            seg_len=max(base_cfg.seg_len_base, 5),
            roi_frac=float(min(0.34, max(0.18, base_cfg.roi_frac_base))),
            n_rois=base_cfg.n_rois,
        ))

    return {
        "video": str(video_path),
        "fps": fps,
        "total_frames_analyzed": frame_idx,
        "sample_step": sample_step,
        "diff_threshold": thr,
        "shots": [asdict(s) for s in shots],
    }


def shot_for_frame(shot_plan: Dict[str, Any], frame_idx: int) -> ShotParams:
    shots = shot_plan["shots"]
    for d in shots:
        if int(d["start_frame"]) <= frame_idx < int(d["end_frame"]):
            return ShotParams(**d)
    return ShotParams(**shots[-1])


# =========================
# METRICS
# =========================
def compute_psnr_sample(src_video: Path, wm_video: Path, n_samples: int = 24) -> float:
    cap_a = cv2.VideoCapture(str(src_video))
    cap_b = cv2.VideoCapture(str(wm_video))
    if not cap_a.isOpened() or not cap_b.isOpened():
        return float("nan")

    total = int(min(cap_a.get(cv2.CAP_PROP_FRAME_COUNT) or 0, cap_b.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    if total <= 0:
        cap_a.release(); cap_b.release()
        return float("nan")

    idxs = np.linspace(0, max(0, total - 2), min(n_samples, max(1, total - 1)), dtype=int)
    vals = []
    for idx in idxs:
        cap_a.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        cap_b.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok1, a = cap_a.read()
        ok2, b = cap_b.read()
        if not ok1 or not ok2:
            continue
        a = a.astype(np.float32)
        b = b.astype(np.float32)
        mse = float(np.mean((a - b) ** 2))
        if mse <= 1e-12:
            continue
        vals.append(10.0 * math.log10((255.0 * 255.0) / mse))
    cap_a.release(); cap_b.release()
    return float(np.mean(vals)) if vals else float("nan")


# =========================
# ARTIFACTS
# =========================
def save_payload_artifacts(out_dir: Path,
                           payload_raw: np.ndarray,
                           payload_coded: np.ndarray,
                           payload_embed: np.ndarray,
                           shot_plan: Dict[str, Any],
                           cfg: WMConfig,
                           src_video: Path,
                           scaled_video: Path,
                           out_mp4: Path,
                           mode: str) -> Dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_txt = out_dir / "payload_raw.txt"
    coded_txt = out_dir / "payload_coded.txt"
    embed_txt = out_dir / "payload_embed.txt"
    meta_json = out_dir / "payload_meta.json"
    shot_json = out_dir / "shot_plan.json"

    raw_txt.write_text(bits_to_str(payload_raw), encoding="utf-8")
    coded_txt.write_text(bits_to_str(payload_coded), encoding="utf-8")
    embed_txt.write_text(bits_to_str(payload_embed), encoding="utf-8")
    shot_json.write_text(json.dumps(shot_plan, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "algorithm_version": ALGO_VERSION,
        "src_video": str(src_video),
        "scaled_video": str(scaled_video),
        "out_mp4": str(out_mp4),
        "mode": mode,
        "payload_len_raw": int(payload_raw.size),
        "payload_len_coded": int(payload_coded.size),
        "payload_len_embed": int(payload_embed.size),
        "seed": int(cfg.pn_seed),
        "sha256_raw": sha256_bits(payload_raw),
        "sha256_coded": sha256_bits(payload_coded),
        "sha256_embed": sha256_bits(payload_embed),
        "crc_enabled": bool(cfg.use_crc),
        "rep": int(cfg.rep),
        "sync_preamble_bits": SYNC_PREAMBLE_BITS,
        "cfg": asdict(cfg),
        "shot_plan_json": str(shot_json),
    }
    meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "payload_raw_txt": raw_txt,
        "payload_coded_txt": coded_txt,
        "payload_embed_txt": embed_txt,
        "payload_meta_json": meta_json,
        "shot_plan_json": shot_json,
    }


def save_run_manifest(out_json: Path, payload_artifacts: Dict[str, Path], extra: Dict[str, Any]) -> None:
    manifest = {"algorithm_version": ALGO_VERSION}
    manifest.update({k: str(v) if isinstance(v, Path) else v for k, v in payload_artifacts.items()})
    manifest.update(extra)
    out_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


# =========================
# EMBED / DIRECT DECODE
# =========================
def _prepare_rois_and_pn(H: int, W: int, shot: ShotParams, seed: int) -> Tuple[List[Tuple[slice, slice]], List[np.ndarray]]:
    rois = make_anchor_rois(H, W, shot.roi_frac, shot.n_rois)
    side = rois[0][0].stop - rois[0][0].start
    pn_bank = make_pn_bank(side, len(rois), seed)
    return rois, pn_bank


def embed_video_r9(scaled_mp4: Path,
                   out_mp4: Path,
                   payload_embed: np.ndarray,
                   shot_plan: Dict[str, Any],
                   cfg: WMConfig,
                   crf_out: int,
                   max_frames: Optional[int] = None,
                   verbose_every: int = 5000,
                   gamma_boost: float = 1.0) -> None:
    cap = cv2.VideoCapture(str(scaled_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open scaled video: {scaled_mp4}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, fr0 = cap.read()
    if not ok:
        raise RuntimeError(f"empty scaled video: {scaled_mp4}")

    H, W = fr0.shape[:2]
    Lembed = int(payload_embed.size)
    bits_pm = (payload_embed.astype(np.int8) * 2 - 1).astype(np.int8)
    stride = pick_stride(Lembed)
    proc = ffmpeg_pipe_writer(out_mp4, W, H, fps, crf_out)
    if proc.stdin is None:
        raise RuntimeError("ffmpeg stdin is None")

    frame = fr0
    frame_idx = 0
    while True:
        shot = shot_for_frame(shot_plan, frame_idx)
        rois, pn_bank = _prepare_rois_and_pn(H, W, shot, cfg.pn_seed)

        seg = frame_idx // shot.seg_len
        i_in = frame_idx % shot.seg_len
        bi = (seg * stride) % Lembed
        b = int(bits_pm[bi])
        sgn = 1 if (i_in % 2 == 0) else -1

        y, cr, cb = bgr_to_ycrcb_float(frame)
        for (ys, xs), P in zip(rois, pn_bank):
            roi_cr = cr[ys, xs]
            alpha_cr = gamma_boost * shot.gamma_cr * (float(np.std(roi_cr)) + 1e-6)
            cr[ys, xs] = roi_cr + (alpha_cr * b * sgn) * P
            if (bi % cfg.pilot_period) == 0:
                roi_y = y[ys, xs]
                alpha_y = shot.gamma_y_pilot * (float(np.std(roi_y)) + 1e-6)
                y[ys, xs] = roi_y + (alpha_y * sgn) * P

        out_bgr = set_ycrcb_float(y, cr, cb)
        proc.stdin.write(out_bgr.tobytes())
        frame_idx += 1

        if verbose_every and frame_idx % verbose_every == 0:
            log("embed", f"{out_mp4.name}: frames={frame_idx}")

        if max_frames is not None and frame_idx >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break

    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr is not None else b""
    proc.wait()
    cap.release()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg encode failed:\n" + err.decode("utf-8", errors="ignore"))



def decode_direct_r9(wm_mp4: Path,
                     payload_raw: np.ndarray,
                     shot_plan: Dict[str, Any],
                     cfg: WMConfig,
                     max_frames: Optional[int] = None,
                     verbose_every: int = 8000) -> Tuple[np.ndarray, bool, np.ndarray, float]:
    cap = cv2.VideoCapture(str(wm_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open watermark video: {wm_mp4}")
    ok, fr0 = cap.read()
    if not ok:
        raise RuntimeError(f"empty watermark video: {wm_mp4}")

    H, W = fr0.shape[:2]
    payload_coded_ref, payload_embed_ref = encode_payload_bits(payload_raw, rep=cfg.rep, use_crc=cfg.use_crc)
    Lembed = int(payload_embed_ref.size)
    scores = np.zeros((Lembed,), dtype=np.float64)
    stride = pick_stride(Lembed)

    _, cr_prev, _ = bgr_to_ycrcb_float(fr0)
    frame_idx = 1
    while True:
        ok, fr = cap.read()
        if not ok:
            break

        shot = shot_for_frame(shot_plan, frame_idx)
        rois, pn_bank = _prepare_rois_and_pn(H, W, shot, cfg.pn_seed)
        _, cr, _ = bgr_to_ycrcb_float(fr)

        z_sum = 0.0
        for (ys, xs), P in zip(rois, pn_bank):
            dcr = cr[ys, xs] - cr_prev[ys, xs]
            z_sum += float(np.sum(dcr * P))

        seg = frame_idx // shot.seg_len
        i_in = frame_idx % shot.seg_len
        bi = (seg * stride) % Lembed
        sgn = 1 if (i_in % 2 == 0) else -1
        scores[bi] += (2.0 * sgn) * z_sum

        cr_prev = cr
        frame_idx += 1
        if verbose_every and frame_idx % verbose_every == 0:
            log("decode", f"{wm_mp4.name}: frames={frame_idx}")
        if max_frames is not None and frame_idx >= max_frames:
            break

    cap.release()
    embed_rec = (scores >= 0.0).astype(np.uint8)
    raw_rec, crc_ok, coded_rec, preamble_corr = decode_payload_bits(
        embed_rec,
        raw_len=int(payload_raw.size),
        rep=cfg.rep,
        use_crc=cfg.use_crc,
    )
    return raw_rec, crc_ok, coded_rec, preamble_corr


# =========================
# ONE CASE
# =========================
def process_one_case(project_root: Path,
                     out_root: Path,
                     src: Path,
                     mode: str,
                     height: int,
                     payload_len: int,
                     cfg: WMConfig,
                     crf_scaled: int,
                     crf_out: int,
                     overwrite: bool,
                     max_frames_embed: Optional[int],
                     max_frames_shot: Optional[int]) -> Dict[str, Any]:
    vkey = sanitize_name(src.stem)
    mode_dir = out_root / mode / vkey
    preview_dir = mode_dir / "preview" / f"bits{payload_len}"
    preview_dir.mkdir(parents=True, exist_ok=True)

    scaled_dir = project_root / "data" / "processed" / "scaled_r9" / mode
    scaled_mp4 = scaled_dir / f"{vkey}__{mode}.mp4"
    ensure_scaled_video(src, scaled_mp4, height=height, crf=crf_scaled)

    shot_plan = analyze_video_shots(
        scaled_mp4,
        base_cfg=cfg,
        payload_len=payload_len,
        max_frames=max_frames_shot,
        sample_step=5,
        min_shot_frames=45,
    )

    out_mp4 = mode_dir / f"{vkey}__{mode}__bits{payload_len}.mp4"
    payload_raw = gen_payload(payload_len, seed=cfg.pn_seed)
    payload_coded, payload_embed = encode_payload_bits(payload_raw, rep=cfg.rep, use_crc=cfg.use_crc)
    art = save_payload_artifacts(
        preview_dir, payload_raw, payload_coded, payload_embed,
        shot_plan, cfg, src, scaled_mp4, out_mp4, mode,
    )

    run_manifest = preview_dir / "run_manifest.json"
    try:
        if overwrite or not out_mp4.exists():
            embed_video_r9(
                scaled_mp4=scaled_mp4,
                out_mp4=out_mp4,
                payload_embed=payload_embed,
                shot_plan=shot_plan,
                cfg=cfg,
                crf_out=crf_out,
                max_frames=max_frames_embed,
                verbose_every=8000,
            )

        payload_rec, crc_ok, coded_rec, preamble_corr = decode_direct_r9(
            wm_mp4=out_mp4,
            payload_raw=payload_raw,
            shot_plan=shot_plan,
            cfg=cfg,
            max_frames=max_frames_embed,
            verbose_every=12000,
        )

        ber = bits_ber(payload_raw, payload_rec)
        xor = (payload_raw ^ payload_rec).astype(np.uint8)
        bits_to_png(payload_raw, preview_dir / "wm_gt.png", scale=10)
        bits_to_png(payload_rec, preview_dir / "wm_rec.png", scale=10)
        bits_to_png(xor, preview_dir / "wm_xor.png", scale=10)
        (preview_dir / "payload_rec.txt").write_text(bits_to_str(payload_rec), encoding="utf-8")

        psnr_sample = compute_psnr_sample(scaled_mp4, out_mp4, n_samples=24)
        save_run_manifest(run_manifest, art, {
            "src_video": str(src),
            "scaled_mp4": str(scaled_mp4),
            "out_mp4": str(out_mp4),
            "mode": mode,
            "payload_len": int(payload_len),
            "height": int(height),
            "crc_ok": bool(crc_ok),
            "ber": float(ber),
            "preamble_corr": float(preamble_corr),
            "psnr_sample": float(psnr_sample),
        })

        log("OK", f"{mode} {src.name} bits{payload_len}: BER={ber:.6f} crc_ok={crc_ok} psnr={psnr_sample:.2f} preamble={preamble_corr:.3f}")
        return {
            "status": "OK",
            "stage": "done",
            "mode": mode,
            "height": height,
            "video_name": src.name,
            "video_key": vkey,
            "payload": f"bits{payload_len}",
            "payload_len": payload_len,
            "ber": ber,
            "crc_ok": crc_ok,
            "preamble_corr": preamble_corr,
            "psnr_sample": psnr_sample,
            "gamma_y_pilot": cfg.gamma_y_pilot,
            "seg_len_base": cfg.seg_len_base,
            "roi_frac_base": cfg.roi_frac_base,
            "n_rois": cfg.n_rois,
            "pilot_period": cfg.pilot_period,
            "rep": cfg.rep,
            "use_crc": cfg.use_crc,
            "scaled_mp4": str(scaled_mp4),
            "out_mp4": str(out_mp4),
            "preview_dir": str(preview_dir),
            "payload_raw_txt": str(art["payload_raw_txt"]),
            "payload_coded_txt": str(art["payload_coded_txt"]),
            "payload_embed_txt": str(art["payload_embed_txt"]),
            "payload_rec_txt": str(preview_dir / "payload_rec.txt"),
            "payload_meta_json": str(art["payload_meta_json"]),
            "shot_plan_json": str(art["shot_plan_json"]),
            "run_manifest_json": str(run_manifest),
            "payload_raw_sha256": sha256_bits(payload_raw),
            "payload_coded_sha256": sha256_bits(payload_coded),
            "payload_embed_sha256": sha256_bits(payload_embed),
            "err": "",
        }
    except Exception as e:
        save_run_manifest(run_manifest, art, {
            "src_video": str(src),
            "scaled_mp4": str(scaled_mp4),
            "out_mp4": str(out_mp4),
            "mode": mode,
            "payload_len": int(payload_len),
            "height": int(height),
            "error": str(e),
        })
        log("ERR", f"{mode} {src.name} bits{payload_len}: {e}")
        return {
            "status": "ERR",
            "stage": "case",
            "mode": mode,
            "height": height,
            "video_name": src.name,
            "video_key": vkey,
            "payload": f"bits{payload_len}",
            "payload_len": payload_len,
            "ber": None,
            "crc_ok": None,
            "preamble_corr": None,
            "psnr_sample": None,
            "gamma_y_pilot": cfg.gamma_y_pilot,
            "seg_len_base": cfg.seg_len_base,
            "roi_frac_base": cfg.roi_frac_base,
            "n_rois": cfg.n_rois,
            "pilot_period": cfg.pilot_period,
            "rep": cfg.rep,
            "use_crc": cfg.use_crc,
            "scaled_mp4": str(scaled_mp4),
            "out_mp4": str(out_mp4),
            "preview_dir": str(preview_dir),
            "payload_raw_txt": str(art["payload_raw_txt"]),
            "payload_coded_txt": str(art["payload_coded_txt"]),
            "payload_embed_txt": str(art["payload_embed_txt"]),
            "payload_rec_txt": str(preview_dir / "payload_rec.txt"),
            "payload_meta_json": str(art["payload_meta_json"]),
            "shot_plan_json": str(art["shot_plan_json"]),
            "run_manifest_json": str(run_manifest),
            "payload_raw_sha256": sha256_bits(payload_raw),
            "payload_coded_sha256": sha256_bits(payload_coded),
            "payload_embed_sha256": sha256_bits(payload_embed),
            "err": str(e),
        }


# =========================
# BATCH RUNNER
# =========================
def run_batch_r9(project_root: Path,
                 out_root: Optional[Path] = None,
                 modes: Optional[Dict[str, int]] = None,
                 lengths: Optional[List[int]] = None,
                 crf_scaled: int = 18,
                 crf_out: int = 14,
                 seg_len_base: int = 6,
                 roi_frac_base: float = 0.22,
                 pn_seed: int = 2293,
                 gamma_y_pilot: float = 0.18,
                 rep: int = 3,
                 use_crc: bool = True,
                 n_rois: int = 5,
                 pilot_period: int = 8,
                 overwrite: bool = True,
                 max_frames_embed: Optional[int] = None,
                 max_frames_shot: Optional[int] = None,
                 limit_videos: Optional[int] = None,
                 n_workers: int = 2) -> Dict[str, Any]:
    project_root = Path(project_root)
    raw_dir = project_root / "data" / "raw"
    if not raw_dir.exists():
        raise RuntimeError(f"no data/raw at {raw_dir}")

    vids = list_videos(raw_dir)
    if limit_videos is not None:
        vids = vids[: int(limit_videos)]
    if not vids:
        raise RuntimeError(f"no source videos in {raw_dir}")

    modes = dict(DEFAULT_MODES if modes is None else modes)
    lengths = list(DEFAULT_LENGTHS if lengths is None else lengths)

    if out_root is None:
        out_root = project_root / "data" / "processed" / "wm_r9_out"
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = WMConfig(
        seg_len_base=seg_len_base,
        roi_frac_base=roi_frac_base,
        pn_seed=pn_seed,
        gamma_y_pilot=gamma_y_pilot,
        rep=rep,
        use_crc=use_crc,
        n_rois=n_rois,
        pilot_period=pilot_period,
    )

    log("batch", f"START videos={len(vids)} modes={modes} lengths={lengths} workers={n_workers}")
    rows_all: List[Dict[str, Any]] = []
    futures = []

    with ThreadPoolExecutor(max_workers=max(1, int(n_workers))) as ex:
        for mode, height in modes.items():
            for src in vids:
                for L in lengths:
                    futures.append(ex.submit(
                        process_one_case,
                        project_root,
                        out_root,
                        src,
                        mode,
                        int(height),
                        int(L),
                        cfg,
                        int(crf_scaled),
                        int(crf_out),
                        bool(overwrite),
                        max_frames_embed,
                        max_frames_shot,
                    ))

        for fut in as_completed(futures):
            try:
                rows_all.append(fut.result())
            except Exception as e:
                log("ERR", f"worker crashed: {e}")

    rows_all.sort(key=lambda r: (str(r.get("mode", "")), str(r.get("video_name", "")), int(r.get("payload_len", 0))))
    summary_csv = out_root / "summary_all.csv"
    if rows_all:
        cols = list(rows_all[0].keys())
        with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows_all)

    batch_manifest = {
        "algorithm_version": ALGO_VERSION,
        "project_root": str(project_root),
        "out_root": str(out_root),
        "raw_dir": str(raw_dir),
        "videos": [str(v) for v in vids],
        "modes": modes,
        "lengths": lengths,
        "cfg": asdict(cfg),
        "summary_all_csv": str(summary_csv),
        "rows": len(rows_all),
        "ok_rows": int(sum(1 for r in rows_all if r.get("status") == "OK")),
        "err_rows": int(sum(1 for r in rows_all if r.get("status") != "OK")),
    }
    (out_root / "batch_manifest.json").write_text(json.dumps(batch_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log("batch", f"DONE rows={len(rows_all)} summary={summary_csv}")
    return {"out_root": str(out_root), "summary_all": str(summary_csv), "rows": len(rows_all)}


# =========================
# CLI
# =========================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VWM-R9 overnight batch runner: embed + direct decode for all source videos")
    p.add_argument("--project-root", type=str, default=r"E:\wm2293")
    p.add_argument("--out-root", type=str, default=r"E:\wm_out_r9")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--crf-scaled", type=int, default=18)
    p.add_argument("--crf-out", type=int, default=14)
    p.add_argument("--seg-len-base", type=int, default=6)
    p.add_argument("--roi-frac-base", type=float, default=0.22)
    p.add_argument("--pn-seed", type=int, default=2293)
    p.add_argument("--gamma-y-pilot", type=float, default=0.18)
    p.add_argument("--rep", type=int, default=3)
    p.add_argument("--no-crc", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-frames-embed", type=int, default=None)
    p.add_argument("--max-frames-shot", type=int, default=None)
    p.add_argument("--limit-videos", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_batch_r9(
        project_root=Path(args.project_root),
        out_root=Path(args.out_root),
        modes=DEFAULT_MODES,
        lengths=DEFAULT_LENGTHS,
        crf_scaled=int(args.crf_scaled),
        crf_out=int(args.crf_out),
        seg_len_base=int(args.seg_len_base),
        roi_frac_base=float(args.roi_frac_base),
        pn_seed=int(args.pn_seed),
        gamma_y_pilot=float(args.gamma_y_pilot),
        rep=int(args.rep),
        use_crc=not bool(args.no_crc),
        n_rois=5,
        pilot_period=8,
        overwrite=bool(args.overwrite),
        max_frames_embed=args.max_frames_embed,
        max_frames_shot=args.max_frames_shot,
        limit_videos=args.limit_videos,
        n_workers=int(args.workers),
    )


# =========================
# V9 PATCH: capacity + recovery + safer batch orchestration
# =========================
from itertools import combinations

ALGO_VERSION = "VWM-R9-production-first-direct-v2-recovery"

PROFILE_TABLE_V9 = {
    35:   {"rep": 3, "ecc_profile": "rep", "sync_budget": "high",   "service_tail_bits": 8,  "gamma_boost": 1.00, "max_flip_search": 8, "max_flip_order": 3, "target_rho": 0.82},
    64:   {"rep": 3, "ecc_profile": "rep", "sync_budget": "high",   "service_tail_bits": 8,  "gamma_boost": 1.02, "max_flip_search": 8, "max_flip_order": 3, "target_rho": 0.82},
    128:  {"rep": 2, "ecc_profile": "rep", "sync_budget": "medium", "service_tail_bits": 8,  "gamma_boost": 1.08, "max_flip_search": 10, "max_flip_order": 3, "target_rho": 0.86},
    256:  {"rep": 1, "ecc_profile": "rep", "sync_budget": "medium", "service_tail_bits": 8,  "gamma_boost": 1.18, "max_flip_search": 12, "max_flip_order": 3, "target_rho": 0.92},
    512:  {"rep": 1, "ecc_profile": "rep", "sync_budget": "low",    "service_tail_bits": 8,  "gamma_boost": 1.30, "max_flip_search": 12, "max_flip_order": 2, "target_rho": 0.92},
    1024: {"rep": 1, "ecc_profile": "rep", "sync_budget": "low",    "service_tail_bits": 8,  "gamma_boost": 1.40, "max_flip_search": 14, "max_flip_order": 2, "target_rho": 0.95},
}

PROFILE_TABLE_V9_PHONE = {
    35:  {"rep": 3, "ecc_profile": "rep", "sync_budget": "high",   "service_tail_bits": 8, "gamma_boost": 3.0, "max_flip_search": 8,  "max_flip_order": 3, "target_rho": 0.82},
    64:  {"rep": 3, "ecc_profile": "rep", "sync_budget": "high",   "service_tail_bits": 8, "gamma_boost": 3.2, "max_flip_search": 8,  "max_flip_order": 3, "target_rho": 0.82},
    128: {"rep": 2, "ecc_profile": "rep", "sync_budget": "medium", "service_tail_bits": 8, "gamma_boost": 3.5, "max_flip_search": 10, "max_flip_order": 3, "target_rho": 0.86},
    256: {"rep": 1, "ecc_profile": "rep", "sync_budget": "medium", "service_tail_bits": 8, "gamma_boost": 4.0, "max_flip_search": 12, "max_flip_order": 3, "target_rho": 0.92},
}

PROFILE_TABLE_V9_PHONE_V2 = {
    35:  {"rep": 3, "ecc_profile": "rep", "gamma_boost": 6.0, "max_flip_search": 8,  "max_flip_order": 3, "target_rho": 0.82},
    64:  {"rep": 3, "ecc_profile": "rep", "gamma_boost": 6.0, "max_flip_search": 8,  "max_flip_order": 3, "target_rho": 0.82},
    128: {"rep": 2, "ecc_profile": "rep", "gamma_boost": 6.0, "max_flip_search": 10, "max_flip_order": 3, "target_rho": 0.86},
    256: {"rep": 1, "ecc_profile": "rep", "gamma_boost": 6.0, "max_flip_search": 12, "max_flip_order": 3, "target_rho": 0.92},
}

_ACTIVE_PROFILE = "standard"


def get_profile_v9(payload_len: int, profile: str = "standard") -> Dict[str, Any]:
    p = profile if profile != "standard" else _ACTIVE_PROFILE
    if p == "phone_v2":
        return dict(PROFILE_TABLE_V9_PHONE_V2[payload_len])
    table = PROFILE_TABLE_V9_PHONE if p == "phone" else PROFILE_TABLE_V9
    if payload_len in table:
        return dict(table[payload_len])
    return {"rep": 1, "ecc_profile": "rep", "sync_budget": "medium", "service_tail_bits": 8,
            "gamma_boost": 1.10, "max_flip_search": 10, "max_flip_order": 2, "target_rho": 0.90}


def build_sync_preamble_v9(sync_budget: str = "medium") -> np.ndarray:
    base = str_to_bits(SYNC_PREAMBLE_BITS)
    if sync_budget == "high":
        return np.concatenate([base, 1 - base, base]).astype(np.uint8)
    if sync_budget == "medium":
        return np.concatenate([base, base]).astype(np.uint8)
    return base.astype(np.uint8)


def build_profile_id_bits(payload_len: int, rep: int, version_tag: int = 9) -> np.ndarray:
    # 4 bits length code + 3 bits rep + 5 bits version = 12 bits
    lens = {35: 0, 64: 1, 128: 2, 256: 3, 512: 4, 1024: 5}
    a = lens.get(int(payload_len), 15)
    vals = [
        (a >> 3) & 1, (a >> 2) & 1, (a >> 1) & 1, a & 1,
        (rep >> 2) & 1, (rep >> 1) & 1, rep & 1,
        (version_tag >> 4) & 1, (version_tag >> 3) & 1, (version_tag >> 2) & 1, (version_tag >> 1) & 1, version_tag & 1,
    ]
    return np.array(vals, dtype=np.uint8)


def build_service_tail_bits(length: int = 8) -> np.ndarray:
    base = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.uint8)
    if length <= 8:
        return base[:length].copy()
    reps = int(math.ceil(length / len(base)))
    return np.tile(base, reps)[:length].astype(np.uint8)


def encode_payload_bits_v9(payload_raw: np.ndarray, payload_len: int, use_crc: bool = True) -> Dict[str, Any]:
    prof = get_profile_v9(int(payload_len))
    rep = int(prof["rep"])
    coded = payload_raw.astype(np.uint8).ravel().copy()
    if use_crc:
        coded = np.concatenate([coded, crc32_bits(payload_raw)])
    coded_before_rep = coded.copy()
    if rep > 1:
        coded = np.repeat(coded, rep)
    preamble = build_sync_preamble_v9(prof["sync_budget"])
    profile_id = build_profile_id_bits(payload_len, rep)
    tail = build_service_tail_bits(int(prof["service_tail_bits"]))
    embed_bits = np.concatenate([preamble, profile_id, coded, tail]).astype(np.uint8)
    return {
        "profile": prof,
        "rep": rep,
        "preamble": preamble,
        "profile_id": profile_id,
        "tail": tail,
        "coded_before_rep": coded_before_rep.astype(np.uint8),
        "coded": coded.astype(np.uint8),
        "embed": embed_bits.astype(np.uint8),
    }


def _profile_adapted_cfg(cfg: WMConfig, payload_len: int) -> WMConfig:
    prof = get_profile_v9(payload_len)
    return WMConfig(
        seg_len_base=max(cfg.seg_len_base, 6 if payload_len <= 128 else 7 if payload_len <= 512 else 8),
        roi_frac_base=min(0.34, cfg.roi_frac_base * (1.00 if payload_len <= 64 else 1.06 if payload_len <= 256 else 1.12 if payload_len <= 512 else 1.18)),
        pn_seed=cfg.pn_seed,
        gamma_y_pilot=cfg.gamma_y_pilot,
        rep=int(prof["rep"]),
        use_crc=cfg.use_crc,
        n_rois=cfg.n_rois,
        pilot_period=cfg.pilot_period,
    )


def _safe_open_video(video_path: Path, retries: int = 5, delay_sec: float = 1.5) -> bool:
    for _ in range(max(1, int(retries))):
        cap = cv2.VideoCapture(str(video_path))
        ok = bool(cap.isOpened())
        if ok:
            ok2, _ = cap.read()
            cap.release()
            if ok2:
                return True
        else:
            cap.release()
        time.sleep(delay_sec)
    return False


def ensure_scaled_video_safe(src: Path, dst: Path, height: int, crf: int = 18, force_rebuild: bool = False) -> None:
    if force_rebuild and dst.exists():
        try:
            dst.unlink()
        except Exception:
            pass
    ensure_scaled_video(src, dst, height=height, crf=crf)
    if not _safe_open_video(dst, retries=3, delay_sec=1.0):
        # rebuild once from scratch
        try:
            if dst.exists():
                dst.unlink()
        except Exception:
            pass
        ensure_scaled_video(src, dst, height=height, crf=crf)
        if not _safe_open_video(dst, retries=6, delay_sec=1.2):
            raise RuntimeError(f"scaled video is unreadable after rebuild: {dst}")


def _fallback_shot_plan(video_path: Path, cfg: WMConfig, payload_len: int) -> Dict[str, Any]:
    meta = ffprobe_video(video_path)
    total_frames = max(1, int(round(meta["duration"] * meta["fps"])))
    prof = get_profile_v9(payload_len)
    gamma = 1.8
    seg_len = max(cfg.seg_len_base, 6 if payload_len <= 128 else 7)
    roi_frac = min(0.34, cfg.roi_frac_base * (1.0 if payload_len <= 64 else 1.08 if payload_len <= 256 else 1.15))
    shots = [ShotParams(
        shot_id=0,
        start_frame=0,
        end_frame=max(1, total_frames - 1),
        st=0.0,
        motion=0.0,
        gamma_cr=gamma,
        gamma_y_pilot=cfg.gamma_y_pilot,
        seg_len=seg_len,
        roi_frac=roi_frac,
        n_rois=cfg.n_rois,
    )]
    return {
        "video_path": str(video_path),
        "fps": float(meta["fps"]),
        "total_frames": total_frames,
        "shots": [asdict(x) for x in shots],
        "analysis_mode": "fallback_single_shot",
    }


def analyze_video_shots_v9(video_path: Path,
                           base_cfg: WMConfig,
                           payload_len: int,
                           max_frames: Optional[int] = None,
                           sample_step: int = 5,
                           min_shot_frames: int = 45) -> Dict[str, Any]:
    last_err = None
    for attempt in range(3):
        try:
            plan = analyze_video_shots(
                video_path,
                base_cfg=base_cfg,
                payload_len=payload_len,
                max_frames=max_frames,
                sample_step=sample_step,
                min_shot_frames=min_shot_frames,
            )
            plan["analysis_mode"] = "shot_adaptive"
            return plan
        except Exception as e:
            last_err = e
            time.sleep(1.0 + attempt * 0.8)
    log("WARN", f"shot analysis fallback for {video_path.name}: {last_err}")
    return _fallback_shot_plan(video_path, base_cfg, payload_len)


def capacity_gate_v9(video_meta: Dict[str, Any], packet_meta: Dict[str, Any], shot_plan: Dict[str, Any], payload_len: int) -> Dict[str, Any]:
    shots = shot_plan.get("shots", [])
    if not shots:
        raise RuntimeError("empty shot plan in capacity gate")
    total_segments = 0.0
    roi_eff = []
    seg_lens = []
    for sh in shots:
        a = int(sh["start_frame"])
        b = int(sh["end_frame"])
        n = max(0, b - a)
        k = max(1, int(sh["seg_len"]))
        total_segments += max(1, n // k)
        roi_eff.append(int(sh.get("n_rois", 1)))
        seg_lens.append(k)
    avg_roi = float(np.mean(roi_eff)) if roi_eff else 1.0
    avg_seg_len = float(np.mean(seg_lens)) if seg_lens else 1.0
    embed_len = int(packet_meta["embed_len"])
    # rho ~ service+payload load per available temporal observation and active ROI
    rho = float(embed_len / max(1.0, total_segments * avg_roi))
    prof = get_profile_v9(payload_len)
    target = float(prof["target_rho"])
    skip = rho > target
    reason = "SKIPPED_CAPACITY" if skip else ""
    return {
        "skip": bool(skip),
        "reason": reason,
        "n_segments": int(round(total_segments)),
        "avg_roi": avg_roi,
        "avg_seg_len": avg_seg_len,
        "capacity_ratio": rho,
        "target_rho": target,
    }


def decode_soft_scores_v9(wm_mp4: Path,
                          shot_plan: Dict[str, Any],
                          embed_len: int,
                          cfg: WMConfig,
                          max_frames: Optional[int] = None,
                          verbose_every: int = 12000) -> np.ndarray:
    cap = cv2.VideoCapture(str(wm_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open watermark video: {wm_mp4}")
    ok, fr0 = cap.read()
    if not ok:
        raise RuntimeError(f"empty watermark video: {wm_mp4}")
    H, W = fr0.shape[:2]
    scores = np.zeros((int(embed_len),), dtype=np.float64)
    stride = pick_stride(int(embed_len))
    _, cr_prev, _ = bgr_to_ycrcb_float(fr0)
    frame_idx = 1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        shot = shot_for_frame(shot_plan, frame_idx)
        rois, pn_bank = _prepare_rois_and_pn(H, W, shot, cfg.pn_seed)
        _, cr, _ = bgr_to_ycrcb_float(fr)
        z_sum = 0.0
        for (ys, xs), P in zip(rois, pn_bank):
            dcr = cr[ys, xs] - cr_prev[ys, xs]
            z_sum += float(np.sum(dcr * P))
        seg = frame_idx // max(1, shot.seg_len)
        i_in = frame_idx % max(1, shot.seg_len)
        bi = (seg * stride) % int(embed_len)
        sgn = 1 if (i_in % 2 == 0) else -1
        scores[bi] += (2.0 * sgn) * z_sum
        cr_prev = cr
        frame_idx += 1
        if verbose_every and frame_idx % verbose_every == 0:
            log("decode", f"{wm_mp4.name}: frames={frame_idx}")
        if max_frames is not None and frame_idx >= max_frames:
            break
    cap.release()
    return scores


def _coded_group_scores_from_embed_scores(score_vec: np.ndarray, packet_meta: Dict[str, Any], raw_len: int, rep: int) -> Tuple[np.ndarray, float, np.ndarray]:
    preamble = packet_meta["preamble"]
    pid = packet_meta["profile_id"]
    tail = packet_meta["tail"]
    preamble_scores = score_vec[:len(preamble)]
    preamble_rec = (preamble_scores >= 0.0).astype(np.uint8)
    preamble_corr = 1.0 - bits_ber(preamble.astype(np.uint8), preamble_rec)
    start = len(preamble) + len(pid)
    coded_len = raw_len + 32
    payload_part = score_vec[start:start + coded_len * rep]
    if len(payload_part) < coded_len * rep:
        raise RuntimeError(f"soft coded payload too short: got={len(payload_part)}, need={coded_len * rep}")
    group_scores = payload_part.reshape(coded_len, rep).sum(axis=1) if rep > 1 else payload_part[:coded_len].copy()
    return group_scores.astype(np.float64), float(preamble_corr), preamble_rec


def _crc_ok_from_payload_and_crc_bits(payload_bits: np.ndarray, crc_bits: np.ndarray) -> bool:
    return bool(np.array_equal(crc32_bits(payload_bits.astype(np.uint8)), crc_bits.astype(np.uint8)))


def _attempt_crc_guided_recovery(group_scores: np.ndarray,
                                raw_len: int,
                                max_flip_search: int = 8,
                                max_flip_order: int = 3) -> Tuple[np.ndarray, bool, str, int]:
    coded_bits = (group_scores >= 0.0).astype(np.uint8)
    payload = coded_bits[:raw_len].copy()
    crc_bits = coded_bits[raw_len:raw_len + 32].copy()
    if _crc_ok_from_payload_and_crc_bits(payload, crc_bits):
        return payload, True, "NO_NEED", 0

    payload_scores = np.abs(group_scores[:raw_len])
    crc_scores = np.abs(group_scores[raw_len:raw_len + 32])

    weak_payload = np.argsort(payload_scores)[:max(1, int(max_flip_search))].tolist()
    weak_crc_local = np.argsort(crc_scores)[:max(1, int(max_flip_search))].tolist()
    weak_crc = [raw_len + i for i in weak_crc_local]

    weak_union = []
    for idx in weak_crc + weak_payload:
        if idx not in weak_union:
            weak_union.append(int(idx))

    search_orders = []
    if weak_crc:
        search_orders.append(weak_crc)
    if weak_payload:
        search_orders.append(weak_payload)
    if weak_union:
        search_orders.append(weak_union)

    best_payload = payload.copy()
    for weak in search_orders:
        for k in range(1, min(max_flip_order, len(weak)) + 1):
            for combo in combinations(weak, k):
                cand = coded_bits.copy()
                for idx in combo:
                    cand[idx] ^= 1
                cand_payload = cand[:raw_len]
                cand_crc = cand[raw_len:raw_len + 32]
                if _crc_ok_from_payload_and_crc_bits(cand_payload, cand_crc):
                    changed_payload = int(np.sum(cand_payload != payload))
                    status = "CRC_FIX" if changed_payload == 0 else "PAYLOAD_FIX"
                    return cand_payload.astype(np.uint8), True, status, k

    return best_payload.astype(np.uint8), False, "FAIL", 0


def recover_payload_from_scores_v9(score_vec: np.ndarray,
                                   packet_meta: Dict[str, Any],
                                   payload_raw: np.ndarray,
                                   cfg: WMConfig) -> Dict[str, Any]:
    raw_len = int(payload_raw.size)
    rep = int(packet_meta["rep"])
    group_scores, preamble_corr, preamble_rec = _coded_group_scores_from_embed_scores(score_vec, packet_meta, raw_len, rep)
    coded_hard = (group_scores >= 0.0).astype(np.uint8)
    raw_direct = coded_hard[:raw_len].copy()
    coded_gt = packet_meta["coded_before_rep"].astype(np.uint8)
    coded_rec = coded_hard[:coded_gt.size].astype(np.uint8)
    coded_ber_before = bits_ber(coded_gt, coded_rec)
    raw_ber_before = bits_ber(payload_raw, raw_direct)
    crc_ok_before = _crc_ok_from_payload_and_crc_bits(raw_direct, coded_hard[raw_len:raw_len + 32])
    xor_zero_before = bool(np.array_equal(payload_raw.astype(np.uint8), raw_direct.astype(np.uint8)))

    if raw_ber_before == 0.0 and crc_ok_before:
        return {
            "payload_rec": raw_direct.astype(np.uint8),
            "coded_rec": coded_rec,
            "raw_ber_before": float(raw_ber_before),
            "raw_ber_after": float(raw_ber_before),
            "coded_ber_before": float(coded_ber_before),
            "coded_ber_after": float(coded_ber_before),
            "crc_ok_before": bool(crc_ok_before),
            "crc_ok_after": bool(crc_ok_before),
            "preamble_corr": float(preamble_corr),
            "recover_status": "NO_NEED",
            "recovery_flips": 0,
            "xor_zero_before": bool(xor_zero_before),
            "xor_zero_after": bool(xor_zero_before),
            "payload_success": True,
            "packet_success": True,
            "raw_ber": float(raw_ber_before),
            "coded_ber": float(coded_ber_before),
            "crc_ok": True,
            "xor_zero": True,
        }

    recovered, crc_ok_recovered, recover_status, flips = _attempt_crc_guided_recovery(
        group_scores,
        raw_len=raw_len,
        max_flip_search=int(packet_meta["profile"].get("max_flip_search", 8)),
        max_flip_order=int(packet_meta["profile"].get("max_flip_order", 3)),
    )
    payload_final = recovered if crc_ok_recovered else raw_direct
    raw_ber_after = bits_ber(payload_raw, payload_final)
    xor_zero_after = bool(np.array_equal(payload_raw.astype(np.uint8), payload_final.astype(np.uint8)))
    crc_ok_after = bool(crc_ok_recovered)

    if xor_zero_after and crc_ok_after:
        final_status = "FULL_OK" if recover_status == "NO_NEED" else str(recover_status)
    elif xor_zero_after and not crc_ok_after:
        final_status = "PAYLOAD_OK_CRC_BAD"
    else:
        final_status = str(recover_status)

    return {
        "payload_rec": payload_final.astype(np.uint8),
        "coded_rec": coded_rec,
        "raw_ber_before": float(raw_ber_before),
        "raw_ber_after": float(raw_ber_after),
        "coded_ber_before": float(coded_ber_before),
        "coded_ber_after": float(coded_ber_before),
        "crc_ok_before": bool(crc_ok_before),
        "crc_ok_after": bool(crc_ok_after),
        "preamble_corr": float(preamble_corr),
        "recover_status": final_status,
        "recovery_flips": int(flips),
        "xor_zero_before": bool(xor_zero_before),
        "xor_zero_after": bool(xor_zero_after),
        "payload_success": bool(xor_zero_after),
        "packet_success": bool(crc_ok_after),
        "raw_ber": float(raw_ber_after),
        "coded_ber": float(coded_ber_before),
        "crc_ok": bool(crc_ok_after),
        "xor_zero": bool(xor_zero_after),
    }


def compute_xor_zero(gt: np.ndarray, rec: np.ndarray) -> bool:
    return bool(np.array_equal(gt.astype(np.uint8).ravel(), rec.astype(np.uint8).ravel()))


def prepare_scaled_phase_v9(project_root: Path, vids: List[Path], modes: Dict[str, int], crf_scaled: int) -> Dict[Tuple[str, str], Path]:
    scaled_map: Dict[Tuple[str, str], Path] = {}
    for mode, height in modes.items():
        scaled_dir = project_root / "data" / "processed" / "scaled_r9_v9" / mode
        for src in vids:
            vkey = sanitize_name(src.stem)
            scaled_mp4 = scaled_dir / f"{vkey}__{mode}.mp4"
            ensure_scaled_video_safe(src, scaled_mp4, height=height, crf=crf_scaled)
            scaled_map[(mode, str(src))] = scaled_mp4
    return scaled_map


def _patch_payload_meta_json(path: Path, patch_dict: Dict[str, Any]) -> None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        obj.update(patch_dict)
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def process_one_case_v9(project_root: Path,
                        out_root: Path,
                        src: Path,
                        mode: str,
                        height: int,
                        payload_len: int,
                        cfg_base: WMConfig,
                        crf_out: int,
                        overwrite: bool,
                        max_frames_embed: Optional[int],
                        max_frames_shot: Optional[int],
                        scaled_mp4: Path) -> Dict[str, Any]:
    vkey = sanitize_name(src.stem)
    mode_dir = out_root / mode / vkey
    preview_dir = mode_dir / "preview" / f"bits{payload_len}"
    preview_dir.mkdir(parents=True, exist_ok=True)

    cfg = _profile_adapted_cfg(cfg_base, payload_len)
    prof = get_profile_v9(payload_len)
    gamma_boost = float(prof["gamma_boost"])
    packet = encode_payload_bits_v9(gen_payload(payload_len, seed=cfg.pn_seed), payload_len=payload_len, use_crc=cfg.use_crc)
    payload_raw = gen_payload(payload_len, seed=cfg.pn_seed)
    payload_coded = packet["coded"]
    payload_embed = packet["embed"]

    shot_plan = analyze_video_shots_v9(
        scaled_mp4,
        base_cfg=cfg,
        payload_len=payload_len,
        max_frames=max_frames_shot,
        sample_step=5,
        min_shot_frames=45,
    )

    cap_gate = capacity_gate_v9(
        ffprobe_video(scaled_mp4),
        {"embed_len": int(payload_embed.size)},
        shot_plan,
        payload_len,
    )

    out_mp4 = mode_dir / f"{vkey}__{mode}__bits{payload_len}.mp4"
    art = save_payload_artifacts(
        preview_dir, payload_raw, payload_coded, payload_embed,
        shot_plan, cfg, src, scaled_mp4, out_mp4, mode,
    )
    _patch_payload_meta_json(art["payload_meta_json"], {
        "algorithm_version": ALGO_VERSION,
        "raw_len": int(payload_raw.size),
        "coded_len": int(packet["coded_before_rep"].size),
        "embed_len": int(payload_embed.size),
        "rep": int(packet["rep"]),
        "ecc_profile": str(packet["profile"]["ecc_profile"]),
        "sync_budget": str(packet["profile"]["sync_budget"]),
        "service_tail_bits": int(packet["profile"]["service_tail_bits"]),
        "profile_id_bits": bits_to_str(packet["profile_id"]),
        "sync_preamble_bits": bits_to_str(packet["preamble"]),
        "tail_bits": bits_to_str(packet["tail"]),
        "gamma_boost": gamma_boost,
        "profile": _ACTIVE_PROFILE,
    })

    run_manifest = preview_dir / "run_manifest.json"
    if cap_gate["skip"]:
        save_run_manifest(run_manifest, art, {
            "src_video": str(src),
            "scaled_mp4": str(scaled_mp4),
            "out_mp4": str(out_mp4),
            "mode": mode,
            "payload_len": int(payload_len),
            "height": int(height),
            "skip_reason": cap_gate["reason"],
            **cap_gate,
        })
        log("SKIP", f"{mode} {src.name} bits{payload_len}: {cap_gate['reason']} rho={cap_gate['capacity_ratio']:.3f}>{cap_gate['target_rho']:.3f}")
        return {
            "status": "SKIP",
            "stage": "capacity",
            "mode": mode,
            "height": height,
            "video_name": src.name,
            "video_key": vkey,
            "payload": f"bits{payload_len}",
            "payload_len": payload_len,
            "raw_len": int(payload_raw.size),
            "coded_len": int(packet["coded_before_rep"].size),
            "embed_len": int(payload_embed.size),
            "raw_ber_before": None,
            "raw_ber_after": None,
            "coded_ber_before": None,
            "coded_ber_after": None,
            "raw_ber": None,
            "coded_ber": None,
            "ber": None,
            "errors": None,
            "crc_ok_before": None,
            "crc_ok_after": None,
            "crc_ok": None,
            "xor_zero_before": None,
            "xor_zero_after": None,
            "xor_zero": None,
            "payload_success": None,
            "packet_success": None,
            "recover_status": "SKIPPED_CAPACITY",
            "recovery_flips": 0,
            "preamble_corr": None,
            "psnr_sample": None,
            "gamma_y_pilot": cfg.gamma_y_pilot,
            "seg_len_base": cfg.seg_len_base,
            "roi_frac_base": cfg.roi_frac_base,
            "n_rois": cfg.n_rois,
            "pilot_period": cfg.pilot_period,
            "rep": int(packet["rep"]),
            "ecc_profile": str(packet["profile"]["ecc_profile"]),
            "use_crc": cfg.use_crc,
            "shot_count": len(shot_plan.get("shots", [])),
            "active_roi_count": int(round(cap_gate["avg_roi"])),
            "n_segments": int(cap_gate["n_segments"]),
            "capacity_ratio": float(cap_gate["capacity_ratio"]),
            "target_rho": float(cap_gate["target_rho"]),
            "skip_reason": cap_gate["reason"],
            "scaled_mp4": str(scaled_mp4),
            "out_mp4": str(out_mp4),
            "preview_dir": str(preview_dir),
            "payload_raw_txt": str(art["payload_raw_txt"]),
            "payload_coded_txt": str(art["payload_coded_txt"]),
            "payload_embed_txt": str(art["payload_embed_txt"]),
            "payload_rec_txt": str(preview_dir / "payload_rec.txt"),
            "payload_meta_json": str(art["payload_meta_json"]),
            "shot_plan_json": str(art["shot_plan_json"]),
            "run_manifest_json": str(run_manifest),
            "payload_raw_sha256": sha256_bits(payload_raw),
            "payload_coded_sha256": sha256_bits(packet["coded_before_rep"]),
            "payload_embed_sha256": sha256_bits(payload_embed),
            "err": "",
        }

    try:
        if overwrite or not out_mp4.exists():
            embed_video_r9(
                scaled_mp4=scaled_mp4,
                out_mp4=out_mp4,
                payload_embed=payload_embed,
                shot_plan=shot_plan,
                cfg=cfg,
                crf_out=crf_out,
                max_frames=max_frames_embed,
                verbose_every=8000,
                gamma_boost=gamma_boost,
            )

        scores = decode_soft_scores_v9(
            wm_mp4=out_mp4,
            shot_plan=shot_plan,
            embed_len=int(payload_embed.size),
            cfg=cfg,
            max_frames=max_frames_embed,
            verbose_every=12000,
        )
        rec = recover_payload_from_scores_v9(
            score_vec=scores,
            packet_meta=packet,
            payload_raw=payload_raw,
            cfg=cfg,
        )
        payload_rec = rec["payload_rec"]
        coded_rec = rec["coded_rec"]
        raw_ber_before = float(rec["raw_ber_before"])
        raw_ber_after = float(rec["raw_ber_after"])
        coded_ber_before = float(rec["coded_ber_before"])
        coded_ber_after = float(rec["coded_ber_after"])
        crc_ok_before = bool(rec["crc_ok_before"])
        crc_ok_after = bool(rec["crc_ok_after"])
        preamble_corr = float(rec["preamble_corr"])
        recover_status = str(rec["recover_status"])
        recovery_flips = int(rec["recovery_flips"])
        xor_zero_before = bool(rec["xor_zero_before"])
        xor_zero_after = bool(rec["xor_zero_after"])
        payload_success = bool(rec["payload_success"])
        packet_success = bool(rec["packet_success"])
        raw_ber = float(rec["raw_ber"])
        coded_ber = float(rec["coded_ber"])
        crc_ok = bool(rec["crc_ok"])
        xor_zero = bool(rec["xor_zero"])
        errors = int(np.sum(payload_raw != payload_rec))

        xor = (payload_raw ^ payload_rec).astype(np.uint8)
        bits_to_png(payload_raw, preview_dir / "wm_gt.png", scale=10)
        bits_to_png(payload_rec, preview_dir / "wm_rec.png", scale=10)
        bits_to_png(xor, preview_dir / "wm_xor.png", scale=10)
        (preview_dir / "payload_rec.txt").write_text(bits_to_str(payload_rec), encoding="utf-8")

        psnr_sample = compute_psnr_sample(scaled_mp4, out_mp4, n_samples=24)
        _patch_payload_meta_json(art["payload_meta_json"], {"psnr_sample": float(psnr_sample)})
        save_run_manifest(run_manifest, art, {
            "algorithm_version": ALGO_VERSION,
            "src_video": str(src),
            "scaled_mp4": str(scaled_mp4),
            "out_mp4": str(out_mp4),
            "mode": mode,
            "payload_len": int(payload_len),
            "height": int(height),
            "raw_len": int(payload_raw.size),
            "coded_len": int(packet["coded_before_rep"].size),
            "embed_len": int(payload_embed.size),
            "rep": int(packet["rep"]),
            "ecc_profile": str(packet["profile"]["ecc_profile"]),
            "raw_ber_before": raw_ber_before,
            "raw_ber_after": raw_ber_after,
            "coded_ber_before": coded_ber_before,
            "coded_ber_after": coded_ber_after,
            "raw_ber": raw_ber,
            "coded_ber": coded_ber,
            "errors": errors,
            "crc_ok_before": crc_ok_before,
            "crc_ok_after": crc_ok_after,
            "crc_ok": crc_ok,
            "xor_zero_before": xor_zero_before,
            "xor_zero_after": xor_zero_after,
            "xor_zero": xor_zero,
            "payload_success": payload_success,
            "packet_success": packet_success,
            "recover_status": recover_status,
            "recovery_flips": recovery_flips,
            "preamble_corr": preamble_corr,
            "psnr_sample": float(psnr_sample),
            **cap_gate,
        })

        log("OK", f"{mode} {src.name} bits{payload_len}: rawBER={raw_ber_after:.6f} codedBER={coded_ber_after:.6f} payload_ok={payload_success} packet_ok={packet_success} recover={recover_status} psnr={psnr_sample:.2f} preamble={preamble_corr:.3f}")
        return {
            "status": "OK",
            "stage": "done",
            "mode": mode,
            "height": height,
            "video_name": src.name,
            "video_key": vkey,
            "payload": f"bits{payload_len}",
            "payload_len": payload_len,
            "raw_len": int(payload_raw.size),
            "coded_len": int(packet["coded_before_rep"].size),
            "embed_len": int(payload_embed.size),
            "raw_ber_before": raw_ber_before,
            "raw_ber_after": raw_ber_after,
            "coded_ber_before": coded_ber_before,
            "coded_ber_after": coded_ber_after,
            "raw_ber": raw_ber,
            "coded_ber": coded_ber,
            "ber": raw_ber,
            "errors": errors,
            "crc_ok_before": crc_ok_before,
            "crc_ok_after": crc_ok_after,
            "crc_ok": crc_ok,
            "xor_zero_before": xor_zero_before,
            "xor_zero_after": xor_zero_after,
            "xor_zero": xor_zero,
            "payload_success": payload_success,
            "packet_success": packet_success,
            "recover_status": recover_status,
            "recovery_flips": recovery_flips,
            "preamble_corr": preamble_corr,
            "psnr_sample": psnr_sample,
            "gamma_y_pilot": cfg.gamma_y_pilot,
            "seg_len_base": cfg.seg_len_base,
            "roi_frac_base": cfg.roi_frac_base,
            "n_rois": cfg.n_rois,
            "pilot_period": cfg.pilot_period,
            "rep": int(packet["rep"]),
            "ecc_profile": str(packet["profile"]["ecc_profile"]),
            "use_crc": cfg.use_crc,
            "shot_count": len(shot_plan.get("shots", [])),
            "active_roi_count": int(round(cap_gate["avg_roi"])),
            "n_segments": int(cap_gate["n_segments"]),
            "capacity_ratio": float(cap_gate["capacity_ratio"]),
            "target_rho": float(cap_gate["target_rho"]),
            "skip_reason": "",
            "scaled_mp4": str(scaled_mp4),
            "out_mp4": str(out_mp4),
            "preview_dir": str(preview_dir),
            "payload_raw_txt": str(art["payload_raw_txt"]),
            "payload_coded_txt": str(art["payload_coded_txt"]),
            "payload_embed_txt": str(art["payload_embed_txt"]),
            "payload_rec_txt": str(preview_dir / "payload_rec.txt"),
            "payload_meta_json": str(art["payload_meta_json"]),
            "shot_plan_json": str(art["shot_plan_json"]),
            "run_manifest_json": str(run_manifest),
            "payload_raw_sha256": sha256_bits(payload_raw),
            "payload_coded_sha256": sha256_bits(packet["coded_before_rep"]),
            "payload_embed_sha256": sha256_bits(payload_embed),
            "err": "",
        }
    except Exception as e:
        save_run_manifest(run_manifest, art, {
            "algorithm_version": ALGO_VERSION,
            "src_video": str(src),
            "scaled_mp4": str(scaled_mp4),
            "out_mp4": str(out_mp4),
            "mode": mode,
            "payload_len": int(payload_len),
            "height": int(height),
            "error": str(e),
            **cap_gate,
        })
        log("ERR", f"{mode} {src.name} bits{payload_len}: {e}")
        return {
            "status": "ERR",
            "stage": "case",
            "mode": mode,
            "height": height,
            "video_name": src.name,
            "video_key": vkey,
            "payload": f"bits{payload_len}",
            "payload_len": payload_len,
            "raw_len": int(payload_raw.size),
            "coded_len": int(packet["coded_before_rep"].size),
            "embed_len": int(payload_embed.size),
            "raw_ber_before": None,
            "raw_ber_after": None,
            "coded_ber_before": None,
            "coded_ber_after": None,
            "raw_ber": None,
            "coded_ber": None,
            "ber": None,
            "errors": None,
            "crc_ok_before": None,
            "crc_ok_after": None,
            "crc_ok": None,
            "xor_zero_before": None,
            "xor_zero_after": None,
            "xor_zero": None,
            "payload_success": None,
            "packet_success": None,
            "recover_status": "FAIL",
            "recovery_flips": 0,
            "preamble_corr": None,
            "psnr_sample": None,
            "gamma_y_pilot": cfg.gamma_y_pilot,
            "seg_len_base": cfg.seg_len_base,
            "roi_frac_base": cfg.roi_frac_base,
            "n_rois": cfg.n_rois,
            "pilot_period": cfg.pilot_period,
            "rep": int(packet["rep"]),
            "ecc_profile": str(packet["profile"]["ecc_profile"]),
            "use_crc": cfg.use_crc,
            "shot_count": len(shot_plan.get("shots", [])),
            "active_roi_count": int(round(cap_gate["avg_roi"])),
            "n_segments": int(cap_gate["n_segments"]),
            "capacity_ratio": float(cap_gate["capacity_ratio"]),
            "target_rho": float(cap_gate["target_rho"]),
            "skip_reason": "",
            "scaled_mp4": str(scaled_mp4),
            "out_mp4": str(out_mp4),
            "preview_dir": str(preview_dir),
            "payload_raw_txt": str(art["payload_raw_txt"]),
            "payload_coded_txt": str(art["payload_coded_txt"]),
            "payload_embed_txt": str(art["payload_embed_txt"]),
            "payload_rec_txt": str(preview_dir / "payload_rec.txt"),
            "payload_meta_json": str(art["payload_meta_json"]),
            "shot_plan_json": str(art["shot_plan_json"]),
            "run_manifest_json": str(run_manifest),
            "payload_raw_sha256": sha256_bits(payload_raw),
            "payload_coded_sha256": sha256_bits(packet["coded_before_rep"]),
            "payload_embed_sha256": sha256_bits(payload_embed),
            "err": str(e),
        }


def run_batch_v9(project_root: Path,
                 out_root: Optional[Path] = None,
                 modes: Optional[Dict[str, int]] = None,
                 lengths: Optional[List[int]] = None,
                 crf_scaled: int = 18,
                 crf_out: int = 14,
                 seg_len_base: int = 6,
                 roi_frac_base: float = 0.22,
                 pn_seed: int = 2293,
                 gamma_y_pilot: float = 0.18,
                 use_crc: bool = True,
                 n_rois: int = 5,
                 pilot_period: int = 8,
                 overwrite: bool = True,
                 max_frames_embed: Optional[int] = None,
                 max_frames_shot: Optional[int] = None,
                 limit_videos: Optional[int] = None,
                 n_workers: int = 2,
                 profile: str = "standard",
                 video_filter: Optional[List[str]] = None) -> Dict[str, Any]:
    global _ACTIVE_PROFILE
    _ACTIVE_PROFILE = profile
    project_root = Path(project_root)
    raw_dir = project_root / "data" / "raw"
    if not raw_dir.exists():
        raise RuntimeError(f"no data/raw at {raw_dir}")
    vids = list_videos(raw_dir)
    if video_filter is not None:
        vids = [v for v in vids if v.stem in video_filter]
    if limit_videos is not None:
        vids = vids[: int(limit_videos)]
    if not vids:
        raise RuntimeError(f"no source videos in {raw_dir}")
    modes = dict(DEFAULT_MODES if modes is None else modes)
    lengths = list(DEFAULT_LENGTHS if lengths is None else lengths)
    if out_root is None:
        out_root = project_root / "data" / "processed" / "wm_r9_v9_out"
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    cfg_base = WMConfig(
        seg_len_base=seg_len_base,
        roi_frac_base=roi_frac_base,
        pn_seed=pn_seed,
        gamma_y_pilot=gamma_y_pilot,
        rep=3,
        use_crc=use_crc,
        n_rois=n_rois,
        pilot_period=pilot_period,
    )

    log("batch", f"START videos={len(vids)} modes={modes} lengths={lengths} workers={n_workers}")
    log("prep", "phase A: prebuilding scaled videos")
    scaled_map = prepare_scaled_phase_v9(project_root, vids, modes, crf_scaled)
    log("prep", f"phase A done: scaled={len(scaled_map)}")

    rows_all: List[Dict[str, Any]] = []
    futures = []
    with ThreadPoolExecutor(max_workers=max(1, int(n_workers))) as ex:
        for mode, height in modes.items():
            for src in vids:
                for L in lengths:
                    scaled_mp4 = scaled_map[(mode, str(src))]
                    futures.append(ex.submit(
                        process_one_case_v9,
                        project_root,
                        out_root,
                        src,
                        mode,
                        int(height),
                        int(L),
                        cfg_base,
                        int(crf_out),
                        bool(overwrite),
                        max_frames_embed,
                        max_frames_shot,
                        scaled_mp4,
                    ))
        for fut in as_completed(futures):
            try:
                rows_all.append(fut.result())
            except Exception as e:
                log("ERR", f"worker crashed: {e}")

    rows_all.sort(key=lambda r: (str(r.get("mode", "")), str(r.get("video_name", "")), int(r.get("payload_len", 0))))
    summary_csv = out_root / "summary_all.csv"
    if rows_all:
        # union of all keys
        cols = []
        seen = set()
        for row in rows_all:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    cols.append(k)
        with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows_all)

    batch_manifest = {
        "algorithm_version": ALGO_VERSION,
        "profile": profile,
        "project_root": str(project_root),
        "out_root": str(out_root),
        "raw_dir": str(raw_dir),
        "videos": [str(v) for v in vids],
        "modes": modes,
        "lengths": lengths,
        "cfg": asdict(cfg_base),
        "summary_all_csv": str(summary_csv),
        "rows": len(rows_all),
        "ok_rows": int(sum(1 for r in rows_all if r.get("status") == "OK")),
        "skip_rows": int(sum(1 for r in rows_all if r.get("status") == "SKIP")),
        "err_rows": int(sum(1 for r in rows_all if r.get("status") == "ERR")),
    }
    (out_root / "batch_manifest.json").write_text(json.dumps(batch_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    ok_rows = int(sum(1 for r in rows_all if r.get("status") == "OK"))
    log("batch", f"DONE rows={len(rows_all)} summary={summary_csv}")
    return {"out_root": str(out_root), "summary_all": str(summary_csv), "rows": len(rows_all), "ok_rows": ok_rows}


# alias
run_overnight_batch_v9 = run_batch_v9


def _main_v9() -> None:
    p = argparse.ArgumentParser(description="VWM R9/V9 nightly batch with error recovery")
    p.add_argument("--project-root", type=str, required=True)
    p.add_argument("--out-root", type=str, default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit-videos", type=int, default=None)
    p.add_argument("--max-frames-embed", type=int, default=None)
    p.add_argument("--max-frames-shot", type=int, default=None)
    args = p.parse_args()
    res = run_batch_v9(
        project_root=Path(args.project_root),
        out_root=Path(args.out_root) if args.out_root else None,
        n_workers=int(args.workers),
        overwrite=bool(args.overwrite),
        limit_videos=args.limit_videos,
        max_frames_embed=args.max_frames_embed,
        max_frames_shot=args.max_frames_shot,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main_v9()

# VWM-2293 / Watermark Video v5 Decode

This project implements a full pipeline for embedding invisible watermarks into video content and decoding them from phone-camera screen recordings. The v5 pipeline uses fixed-quad homography rectification (estimated once from the first seconds of video), stream-based frame decoding with preamble sync, and multi-bitrate payload recovery with ECC and flip-search error correction.

## File Inventory

| File | Role | Required |
|------|------|----------|
| `screen_segmentation_v5_fixed_quad.py` | Detect screen quad from phone video, export `fixed_quad.json` | Yes (run once) |
| `runner_batch_v9_final.py` | Batch encoder: embeds watermark payloads into source videos | Yes (encoding side) |
| `phone_video_decode_pipeline_v5_stream.py` | Main decode pipeline: rectify phone video + extract payloads | Yes (decode side) |
| `v5_diagnostics.py` | Pre-flight diagnostic kit: validates quad, leader, sync, channels | Yes (recommended before decode) |
| `build_playback_video_v2.py` | Assemble playback master video from encoded segments + leader | Yes (encoding side) |
| `session_manifest.json` | Describes session layout: leader, segments, payload paths | Yes |
| `fixed_quad.json` | Screen corner coordinates for homography rectification | Yes |

## Prerequisites

| Package | Version | Notes |
|---------|---------|-------|
| Python | >= 3.9 | |
| opencv-python | >= 4.7 | `cv2` |
| numpy | >= 1.24 | |
| pandas | >= 1.5 | Used in batch runner CSV output |
| matplotlib | >= 3.6 | Diagnostic plots |
| ffmpeg | >= 5.0 | Must be on PATH |
| ffprobe | >= 5.0 | Must be on PATH (ships with ffmpeg) |

Install Python packages:
```
pip install opencv-python numpy pandas matplotlib
```

## Pipeline Run Order

| Step | Script | Description |
|------|--------|-------------|
| 1 | `runner_batch_v9_final.py` | Encode watermark payloads into source video at target bitrates (35/64/128/256 bits) |
| 2 | `build_playback_video_v2.py` | Concatenate leader + encoded segments into a single playback master video |
| 3 | `screen_segmentation_v5_fixed_quad.py` | Estimate fixed screen quad from phone recording, output `fixed_quad.json` |
| 4 | `v5_diagnostics.py` | Run diagnostic checks: quad quality, leader detection, sync, channel stats |
| 5 | `phone_video_decode_pipeline_v5_stream.py` | Decode watermark payloads from phone recording using fixed quad + session manifest |

## Key Outputs Per Step

| Step | Outputs |
|------|---------|
| 1 — Batch encode | Per-bitrate `.mp4` files, `payload_raw.txt`, `payload_coded.txt`, `payload_meta.json` per segment |
| 2 — Build playback | `playback_video_v2_master.mp4`, updated `session_manifest.json` |
| 3 — Segmentation | `fixed_quad.json`, optional probe contact sheet, optional QC rectified video |
| 4 — Diagnostics | `diagnostics_report.json` with per-stage verdicts (PASS/WARN/FAIL), diagnostic plots |
| 5 — Decode | Per-segment decode results: `decode_result.json`, per-bit accuracy, recovered payload text |

## Constraints

- **No gbrp pixel format**: Never use `libx264rgb` or `gbrp` — all video export uses `yuv420p` or `yuv444p`.
- **No libx264rgb codec**: QC video export uses `ffv1` (lossless) or `libx264` with `yuv444p`.
- **Leader default is black**: The default `--leader-mode` is `"black"` (solid black frames). Green leader requires explicit `--leader-mode green`.
- **In-memory rectification only**: The decode path does NOT write rectified video to disk. Rectification happens in-memory per-frame using the fixed quad homography.
- **Static quad**: The fixed quad is estimated ONLY from the probe window at the beginning of the video and applied to all frames. No per-frame quad tracking during decode.

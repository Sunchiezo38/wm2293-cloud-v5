# VWM-2293 / Watermark Video v5

Invisible video watermark: embed, film screen with phone, decode payload back.

## Project Status

- Direct encode/decode: BER=0.000 on all 6 videos
- Phone decode pipeline: v5.1.0 with fps drift correction
- Screen segmentation: v5.1.0 with auto content detection

## New in v5.1.0

- screen_segmentation: auto content start detection via source video comparison
- screen_segmentation: fps drift correction (phone vs source fps ratio)
- screen_segmentation: source video Cr channel correlation quality check
- decode pipeline: `fps_ratio` applied to all segment timestamps before phone seek
- black leader support (solid black frames, default mode)
- decode notebook: `decode_phone_sessions.ipynb` with dark-theme dashboard

## File Inventory

| File | Role |
|------|------|
| `runner_batch_v9_final.py` | Batch encoder: embed watermark payloads into source videos |
| `screen_segmentation_v5_fixed_quad.py` | Detect screen quad from phone video, export `fixed_quad.json` |
| `phone_video_decode_pipeline_v5_stream.py` | Main decode pipeline: rectify + extract payloads |
| `v5_diagnostics.py` | Pre-flight diagnostic: validates quad, leader, sync, channels |
| `build_playback_video_v2.py` | Assemble playback video from encoded segments + leader |
| `decode_phone_sessions.ipynb` | One-click decode notebook for all 4 bitrates |
| `playback_out/session_manifest_bits*.json` | Session layout per bitrate |
| `playback_out/SESSION_bits*.m3u` | VLC playlists for filming |

## Prerequisites

```
pip install opencv-python numpy pandas matplotlib ipywidgets
```

ffmpeg/ffprobe >= 5.0 must be on PATH.

## Filming Procedure

1. Open `playback_out/SESSION_bits{N}.m3u` in VLC, fullscreen on monitor
2. iPhone on tripod, perpendicular to screen, 0.5-1.5m distance
3. Start recording while black leader is showing
4. Do not move phone during the entire session (~5 min)
5. Stop recording after video ends

## Pipeline After Filming

1. Copy `.MOV` files to `raw_with_wm_hp/` (named `35.MOV`, `64.MOV`, `128.MOV`, `256.MOV`)
2. Open `decode_phone_sessions.ipynb` in Jupyter
3. Run all 4 cells top to bottom
4. Results appear in Cell 4 dashboard

## Constraints

- All video export uses `yuv420p` or `yuv444p` (never `gbrp`)
- QC video uses `ffv1` (lossless) or `libx264` with `yuv444p`
- Default `--leader-mode` is `black`
- Rectification is in-memory only, no intermediate video files
- Fixed quad is estimated once from probe window and applied to all frames

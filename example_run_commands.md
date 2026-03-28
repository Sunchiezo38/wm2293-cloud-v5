# VWM-2293 v5 — Example Run Commands

All paths use the current session's real locations.

---

## Step 1: Batch Encode (runner_batch_v9_final.py)

**Purpose:** Embed watermark payloads into source video at multiple bitrates.

```bash
python runner_batch_v9_final.py \
    --project-root "E:/wm2293" \
    --out-root "E:/wm2293_cloud_v5/encode_out" \
    --workers 2
```

---

## Step 2: Build Playback Video (build_playback_video_v2.py)

**Purpose:** Concatenate green leader + encoded segments into a single playback master.

```bash
python build_playback_video_v2.py \
    --output-dir "E:/wm2293_cloud_v5/playback_out" \
    --segment '{"src_mp4": "E:/wm_out_r9_v9_final/fhd/Hydrolic Press 5 Minute Countdown/Hydrolic Press 5 Minute Countdown__fhd__bits35.mp4", "bits": 35}' \
    --segment '{"src_mp4": "E:/wm_out_r9_v9_final/fhd/Hydrolic Press 5 Minute Countdown/Hydrolic Press 5 Minute Countdown__fhd__bits64.mp4", "bits": 64}' \
    --segment '{"src_mp4": "E:/wm_out_r9_v9_final/fhd/Hydrolic Press 5 Minute Countdown/Hydrolic Press 5 Minute Countdown__fhd__bits128.mp4", "bits": 128}' \
    --segment '{"src_mp4": "E:/wm_out_r9_v9_final/fhd/Hydrolic Press 5 Minute Countdown/Hydrolic Press 5 Minute Countdown__fhd__bits256.mp4", "bits": 256}' \
    --leader-mode green \
    --leader-duration-sec 10.0 \
    --output-name "hydrolic_press_session_green10s"
```

---

## Step 3: Screen Segmentation (screen_segmentation_v5_fixed_quad.py)

**Purpose:** Estimate fixed screen quad from phone recording, output `fixed_quad.json`.

```bash
python screen_segmentation_v5_fixed_quad.py \
    --input "E:/wm2293/screen cam from iphone/IMG_6545.MOV" \
    --output-dir "E:/wm2293_cloud_v5/seg_out" \
    --mode auto \
    --target-width 1920 \
    --target-height 1080 \
    --static-probe-seconds 12 \
    --static-probe-count 15
```

Output: `E:/wm2293_cloud_v5/seg_out/fixed_quad.json`

---

## Step 4: Diagnostics (v5_diagnostics.py)

**Purpose:** Pre-flight validation of quad, leader detection, sync alignment, and channel statistics.

```bash
python v5_diagnostics.py \
    --phone-video "E:/wm2293/screen cam from iphone/IMG_6545.MOV" \
    --fixed-quad-json "E:/wm2293_cloud_v5/fixed_quad.json" \
    --session-manifest-json "E:/wm2293_cloud_v5/session_manifest.json" \
    --runner-py "E:/wm2293_cloud_v5/runner_batch_v9_final.py" \
    --pipeline-py "E:/wm2293_cloud_v5/phone_video_decode_pipeline_v5_stream.py" \
    --output-dir "E:/wm2293_cloud_v5/diag_out" \
    --leader-mode green \
    --noleader-scan-step-sec 1.0 \
    --bits 35 64 128 256
```

---

## Step 5: Decode (phone_video_decode_pipeline_v5_stream.py)

**Purpose:** Full watermark decode from phone recording using fixed quad + session manifest.

```bash
python phone_video_decode_pipeline_v5_stream.py \
    --phone-video "E:/wm2293/screen cam from iphone/IMG_6545.MOV" \
    --fixed-quad-json "E:/wm2293_cloud_v5/fixed_quad.json" \
    --session-manifest-json "E:/wm2293_cloud_v5/session_manifest.json" \
    --runner-py "E:/wm2293_cloud_v5/runner_batch_v9_final.py" \
    --output-dir "E:/wm2293_cloud_v5/decode_out" \
    --leader-mode green \
    --bits 35 64 128 256
```

Note: `--screen-segmentation-py` is optional. If omitted, the pipeline uses its built-in quad loader (`load_fixed_quad_any`) which reads `fixed_quad.json` directly. Supply it only if you need the full `FixedQuadResult` metadata:

```bash
    --screen-segmentation-py "E:/wm2293_cloud_v5/screen_segmentation_v5_fixed_quad.py"
```

---

## Smoke-Test Sequence

Run diagnostics first, check verdict, then decode:

```bash
# 1. Run diagnostics
python v5_diagnostics.py \
    --phone-video "E:/wm2293/screen cam from iphone/IMG_6545.MOV" \
    --fixed-quad-json "E:/wm2293_cloud_v5/fixed_quad.json" \
    --session-manifest-json "E:/wm2293_cloud_v5/session_manifest.json" \
    --runner-py "E:/wm2293_cloud_v5/runner_batch_v9_final.py" \
    --pipeline-py "E:/wm2293_cloud_v5/phone_video_decode_pipeline_v5_stream.py" \
    --output-dir "E:/wm2293_cloud_v5/diag_out" \
    --leader-mode green \
    --noleader-scan-step-sec 1.0 \
    --bits 35 64 128 256

# 2. Check diagnostics verdict
#    Open diag_out/diagnostics_report.json — look for per-stage verdicts.
#    If all stages PASS or WARN — proceed to decode.
#    If any stage FAIL — fix the issue before decoding.

# 3. Run full decode
python phone_video_decode_pipeline_v5_stream.py \
    --phone-video "E:/wm2293/screen cam from iphone/IMG_6545.MOV" \
    --fixed-quad-json "E:/wm2293_cloud_v5/fixed_quad.json" \
    --session-manifest-json "E:/wm2293_cloud_v5/session_manifest.json" \
    --runner-py "E:/wm2293_cloud_v5/runner_batch_v9_final.py" \
    --output-dir "E:/wm2293_cloud_v5/decode_out" \
    --leader-mode green \
    --bits 35 64 128 256
```

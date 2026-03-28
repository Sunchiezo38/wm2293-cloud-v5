@echo off
REM Run this after copying phone video to phone_recordings\
REM Replace YOUR_FILE.MOV with actual filename

set PHONE=E:\wm2293_cloud_v5\phone_recordings\YOUR_FILE.MOV
set OUT=E:\wm2293_cloud_v5\seg_out_new

echo Step 1: Screen segmentation
python screen_segmentation_v5_fixed_quad.py ^
    --input "%PHONE%" ^
    --output-dir "%OUT%" ^
    --mode static ^
    --target-width 1920 --target-height 1080 ^
    --static-probe-seconds 30 --static-probe-count 20 ^
    --auto-find-content-start ^
    --source-fps 29.97 ^
    --source-video "E:\wm2293_cloud_v5\encode_out\fhd\Hydrolic Press 5 Minute Countdown\Hydrolic Press 5 Minute Countdown__fhd__bits35.mp4" ^
    --session-manifest "E:\wm2293_cloud_v5\playback_out\session_manifest_bits35.json"

echo Step 2: Diagnostics
python v5_diagnostics.py ^
    --phone-video "%PHONE%" ^
    --fixed-quad-json "%OUT%\fixed_quad.json" ^
    --session-manifest-json "E:\wm2293_cloud_v5\playback_out\session_manifest_bits35.json" ^
    --runner-py "E:\wm2293_cloud_v5\runner_batch_v9_final.py" ^
    --pipeline-py "E:\wm2293_cloud_v5\phone_video_decode_pipeline_v5_stream.py" ^
    --output-dir "E:\wm2293_cloud_v5\diag_out_new" ^
    --leader-mode black ^
    --bits 35

echo Step 3: Decode
python phone_video_decode_pipeline_v5_stream.py ^
    --phone-video "%PHONE%" ^
    --fixed-quad-json "%OUT%\fixed_quad.json" ^
    --session-manifest-json "E:\wm2293_cloud_v5\playback_out\session_manifest_bits35.json" ^
    --runner-py "E:\wm2293_cloud_v5\runner_batch_v9_final.py" ^
    --output-dir "E:\wm2293_cloud_v5\decode_out_new" ^
    --leader-mode black ^
    --bits 35

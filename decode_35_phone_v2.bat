cd /d E:\wm2293_cloud_v5
python phone_video_decode_pipeline_v5_stream.py ^
  --phone-video "E:\wm2293_cloud_v5\raw_with_wm_hp\35_v2.MOV" ^
  --fixed-quad-json "E:\wm2293_cloud_v5\seg_out_phone_v2\bits35\fixed_quad.json" ^
  --session-manifest-json "E:\wm2293_cloud_v5\playback_out\session_manifest_bits35_phone_v2.json" ^
  --runner-py "E:\wm2293_cloud_v5\runner_batch_v9_final.py" ^
  --output-dir "E:\wm2293_cloud_v5\decode_out_35_phone_v2" ^
  --leader-mode black ^
  --bits 35 ^
  --leader-scan-max-sec 30.0 ^
  --black-leader-threshold 0.30 ^
  --pilot-max-frames 3000 ^
  --micro-search-range-sec 0.2 ^
  --micro-search-step-sec 0.05

echo DONE
pause

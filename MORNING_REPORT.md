# Morning Report — VWM-2293

## Decode Results
Decode still running (bits=35 in progress, bits=64/128/256 queued).
Check after completion:
- `decode_out_bits35/final_summary.csv`
- `decode_out_bits64/final_summary.csv`
- `decode_out_bits128/final_summary.csv`
- `decode_out_bits256/final_summary.csv`

## Segmentation Results (all 4 PASS)
| bits | content_start | stability | fps_ratio | source_Cr |
|------|-------------|-----------|-----------|-----------|
| 35 | 13.0s | 0.9974 | 0.991584 | 0.7946 |
| 64 | 12.0s | 0.9969 | 0.992629 | 0.6800 |
| 128 | 10.0s | 0.9969 | 0.994194 | 0.7255 |
| 256 | 9.0s | 0.9968 | 0.994792 | 0.7346 |

## SNR Analysis
```
SNR current  (gamma=1.0): 0.0068
SNR phone    (gamma=1.8): 0.0123
SNR phone    (gamma=2.0): 0.0136
Need for BER<0.05: ~3.0+
Multiplier needed: 440.2x
```
Raw SNR on phone recording is very low. The correlator measures
frame-to-frame Cr delta correlation with PN sequences — this is a
rough proxy, not the full pipeline. The actual decode pipeline uses
multi-frame accumulation (8000+ frames) which amplifies SNR by sqrt(N).

## Phone Profile
- `encode_phone_optimized.ipynb` created with:
  - gamma_y_pilot: 0.22 (vs default 0.18)
  - roi_frac_base: 0.26 (vs default 0.22)
  - Adaptive gamma_cr range remains 1.2-2.4

## Next Steps
- If decode BER < 0.05: document conditions, pipeline validated
- If decode BER 0.05-0.30: re-encode with phone profile, re-film
- If decode BER > 0.45: must re-encode with phone profile, closer framing

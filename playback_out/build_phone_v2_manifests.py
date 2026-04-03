import json, subprocess
from pathlib import Path

HP  = Path("E:/wm2293_cloud_v5/encode_out_phone_v2/fhd/Hydrolic Press 5 Minute Countdown")
OUT = Path("E:/wm2293_cloud_v5/playback_out")

def get_dur(p):
    r = subprocess.check_output([
        "ffprobe","-v","error","-show_entries","format=duration",
        "-of","csv=p=0", str(p)], text=True)
    return float(r.strip())

leader_dur = get_dur(OUT / "leader_black_10s.mp4")

for bits in [35, 64, 128, 256]:
    wm_mp4 = HP / f"Hydrolic Press 5 Minute Countdown__fhd__bits{bits}.mp4"
    content_dur = get_dur(wm_mp4)

    # Write .m3u
    m3u = OUT / f"SESSION_bits{bits}_phone_v2.m3u"
    m3u.write_text(
        f"E:\\wm2293_cloud_v5\\playback_out\\leader_black_10s.mp4\n"
        f"{wm_mp4}\n"
    )

    # Write manifest
    manifest = {
        "session_video": f"SESSION_bits{bits}_phone_v2.m3u",
        "leader_type": "black",
        "bits": bits,
        "profile": "phone_v2",
        "gamma_boost": 6.0,
        "fps_ratio": 0.997531,
        "segments": [
            {"kind": "leader_black", "start": 0.0,
             "end": round(leader_dur, 3)},
            {"kind": "content", "bits": bits,
             "start": round(leader_dur, 3),
             "end": round(leader_dur + content_dur, 3),
             "src_mp4": str(wm_mp4),
             "payload_raw_txt":  str(HP/f"preview/bits{bits}/payload_raw.txt"),
             "payload_meta_json": str(HP/f"preview/bits{bits}/payload_meta.json")}
        ]
    }
    out_path = OUT / f"session_manifest_bits{bits}_phone_v2.json"
    json.dump(manifest, open(out_path, "w"), indent=2)
    print(f"bits={bits}: {m3u.name} + {out_path.name} OK")

print("All done.")

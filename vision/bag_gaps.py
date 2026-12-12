#!/usr/bin/env python3
"""녹화(.db3)를 버리지 않는 재생으로 읽어 컬러·깊이 프레임 번호의 빈칸(dropped frame)을 센다. 쓰기: python3 bag_gaps.py BAG.db3 OUT.json"""
import json, sys
import numpy as np
import pyrealsense2 as rs
pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_device_from_file(sys.argv[1], repeat_playback=False)
prof = pipe.start(cfg)
pb = prof.get_device().as_playback(); pb.set_real_time(False)
c, d, n = {}, {}, 0
while True:
    ok, fr = pipe.try_wait_for_frames(2000)
    if not ok:
        break
    cf, df = fr.get_color_frame(), fr.get_depth_frame()
    if cf and df:
        n += 1
    if cf: c[cf.get_frame_number()] = cf.get_timestamp()
    if df: d[df.get_frame_number()] = df.get_timestamp()
dur = pb.get_duration().total_seconds(); pipe.stop()
def st(m):
    k = sorted(m); g = np.diff(k); t = np.array([m[x] for x in k]); dt = np.diff(t)
    return {"frames": len(k), "first": k[0], "last": k[-1], "span": k[-1] - k[0] + 1, "missing": int(k[-1] - k[0] + 1 - len(k)),
            "gap_events": int((g > 1).sum()), "max_gap": int(g.max()), "ts_span_s": round(float(t[-1] - t[0]) / 1000, 3),
            "fps_by_ts": round(1000.0 * (k[-1] - k[0]) / float(t[-1] - t[0]), 3), "dt_ms_median": round(float(np.median(dt)), 2), "dt_ms_max": round(float(dt.max()), 2)}
r = {"bag": sys.argv[1], "framesets_with_both": n, "duration_s": round(dur, 3), "color": st(c), "depth": st(d)}
json.dump(r, open(sys.argv[2], "w"), indent=1); print(json.dumps(r))

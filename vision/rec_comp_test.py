#!/usr/bin/env python3
"""시험: 녹화기(rs.recorder)의 압축을 켜고/끄고 30fps 컬러+깊이 640x480을 녹화해 빠진 프레임을 비교한다. 처리 없음.
쓰기: python3 rec_comp_test.py OUT.db3 SECONDS COMPRESS(0|1) [FPS=30]"""
import json, sys, time
import pyrealsense2 as rs
path, secs, comp = sys.argv[1], float(sys.argv[2]), sys.argv[3] == "1"
fps = int(sys.argv[4]) if len(sys.argv) > 4 else 30
dev = rs.context().query_devices()[0]
rec = rs.recorder(path, dev, comp)
ds, cs = rec.first_depth_sensor(), rec.first_color_sensor()
def pick(s, stream, fmt):
    for p in s.get_stream_profiles():
        v = p.as_video_stream_profile()
        if p.stream_type() == stream and p.format() == fmt and p.fps() == fps and v.width() == 640 and v.height() == 480:
            return p
    raise SystemExit("profile 없음")
cnt = {"d": 0, "c": 0}
def cb_d(f): cnt["d"] += 1
def cb_c(f): cnt["c"] += 1
ds.open(pick(ds, rs.stream.depth, rs.format.z16)); cs.open(pick(cs, rs.stream.color, rs.format.bgr8))
ds.start(cb_d); cs.start(cb_c)
t0 = time.perf_counter(); time.sleep(secs); el = time.perf_counter() - t0
ds.stop(); cs.stop(); ds.close(); cs.close()
del rec
print(json.dumps({"path": path, "compress": comp, "fps": fps, "elapsed_s": round(el, 2), "callbacks_depth": cnt["d"], "callbacks_color": cnt["c"]}))

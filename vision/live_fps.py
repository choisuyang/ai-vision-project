#!/usr/bin/env python3
"""사다리 C 끝: 카메라까지 넣은 전체 FPS (D435 컬러+뎁스 640x480 15fps → YOLO 한 번). 화면·저장 없음.
쓰기: python3 live_fps.py MODEL SECONDS OUT.json
"""
import json, sys, time
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

w, secs, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
model = YOLO(w, task="detect")
pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 15)
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 15)
prof = pipe.start(cfg)
usb = prof.get_device().get_info(rs.camera_info.usb_type_descriptor)
try:
    for _ in range(30):
        fs = pipe.wait_for_frames(5000)
        model.predict(np.asanyarray(fs.get_color_frame().get_data()), imgsz=640, conf=0.4, verbose=False, device=0)
    t0 = time.perf_counter(); n = 0; proc = []; nums = []
    while time.perf_counter() - t0 < secs:
        fs = pipe.wait_for_frames(5000)
        c = fs.get_color_frame()
        t1 = time.perf_counter()
        model.predict(np.asanyarray(c.get_data()), imgsz=640, conf=0.4, verbose=False, device=0)
        proc.append((time.perf_counter() - t1) * 1000); nums.append(c.get_frame_number()); n += 1
    el = time.perf_counter() - t0
finally:
    pipe.stop()
r = {"model": w, "usb": usb, "seconds": round(el, 2), "frames": n, "fps": round(n / el, 2), "camera_frames_passed": nums[-1] - nums[0] + 1,
     "skipped_camera_frames": nums[-1] - nums[0] + 1 - n, "proc_ms_mean": round(float(np.mean(proc)), 2),
     "proc_ms_median": round(float(np.median(proc)), 2), "proc_ms_p95": round(float(np.percentile(proc, 95)), 2)}
json.dump(r, open(out, "w"), indent=1)
print(json.dumps(r))

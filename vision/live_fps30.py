#!/usr/bin/env python3
"""30fps 전환: 카메라까지 넣은 전체 FPS (D435 컬러+뎁스 640x480 → YOLO 한 번). 화면·저장 없음.
사다리 C의 live_fps.py와 같은 셈이고 fps만 인자로 받는다. 건너뛴 카메라 프레임(번호 빈칸)도 센다.
쓰기: python3 live_fps30.py MODEL SECONDS OUT.json [FPS=30]
"""
import json, sys, time
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

w, secs, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
fps = int(sys.argv[4]) if len(sys.argv) > 4 else 30
model = YOLO(w, task="detect")
pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, fps)
prof = pipe.start(cfg)
usb = prof.get_device().get_info(rs.camera_info.usb_type_descriptor)
try:
    for _ in range(2 * fps):
        fs = pipe.wait_for_frames(5000)
        model.predict(np.asanyarray(fs.get_color_frame().get_data()), imgsz=640, conf=0.4, verbose=False, device=0)
    t0 = time.perf_counter(); n = 0; proc = []; nums = []; dnums = []; ts = []
    while time.perf_counter() - t0 < secs:
        fs = pipe.wait_for_frames(5000)
        c = fs.get_color_frame()
        t1 = time.perf_counter()
        model.predict(np.asanyarray(c.get_data()), imgsz=640, conf=0.4, verbose=False, device=0)
        proc.append((time.perf_counter() - t1) * 1000); nums.append(c.get_frame_number()); dnums.append(fs.get_depth_frame().get_frame_number())
        ts.append(c.get_timestamp()); n += 1
    el = time.perf_counter() - t0
finally:
    pipe.stop()
gaps = np.diff(nums)
cam_dt = np.diff(ts)
r = {"model": w, "usb": usb, "fps_requested": fps, "seconds": round(el, 2), "frames": n, "fps": round(n / el, 2),
     "camera_frames_passed": nums[-1] - nums[0] + 1, "skipped_camera_frames": nums[-1] - nums[0] + 1 - n,
     "skip_events": int((gaps > 1).sum()), "max_gap_frames": int(gaps.max()),
     "depth_frames_passed": dnums[-1] - dnums[0] + 1,
     "camera_fps_by_timestamp": round(1000.0 * (nums[-1] - nums[0]) / (ts[-1] - ts[0]), 2),
     "cam_dt_ms_median": round(float(np.median(cam_dt)), 2), "cam_dt_ms_max": round(float(cam_dt.max()), 2),
     "proc_ms_mean": round(float(np.mean(proc)), 2), "proc_ms_median": round(float(np.median(proc)), 2),
     "proc_ms_p95": round(float(np.percentile(proc, 95)), 2), "proc_ms_max": round(float(np.max(proc)), 2)}
json.dump(r, open(out, "w"), indent=1)
print(json.dumps(r))

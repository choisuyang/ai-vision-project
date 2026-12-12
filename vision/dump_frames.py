#!/usr/bin/env python3
"""녹화(.db3)의 모든 프레임을 컬러 JPEG + 컬러에 정렬한 깊이 PNG로 꺼낸다 (눈 표시와 PC 계산용. Jetson, pyrealsense2 + cv2만).

  python3 dump_frames.py --bag bags/20261207_grasp_tumbler/grasp_tumbler.db3 --out runs/grasp_dump

결과: <out>/<장면>/images/f00000.jpg, depth/f00000.png (uint16), frames.csv (frame, fnum, cam_ts_ms), meta.json (컬러 내부 파라미터, depth_scale)
frame = 녹화 안에서 몇 번째 프레임인지 (0부터) = grasp_pair.py --no-realtime의 frame 열과 같은 번호.
녹화 원본은 읽기만 한다. 그림에는 사람이 그대로 나오므로 볼트에 넣지 않는다.
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
import pyrealsense2 as rs

p = argparse.ArgumentParser()
p.add_argument("--bag", required=True)
p.add_argument("--out", required=True)
p.add_argument("--jpeg", type=int, default=90)
a = p.parse_args()
scene = os.path.splitext(os.path.basename(a.bag))[0]
out = os.path.join(a.out, scene)
os.makedirs(os.path.join(out, "images"))
os.makedirs(os.path.join(out, "depth"))
pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_device_from_file(a.bag, repeat_playback=False)
prof = pipe.start(cfg)
prof.get_device().as_playback().set_real_time(False)
scale = prof.get_device().first_depth_sensor().get_depth_scale()
intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
align = rs.align(rs.stream.color)
rows, n = [], 0
try:
    while True:
        ok, fs = pipe.try_wait_for_frames(3000)
        if not ok:
            break
        fs = align.process(fs)
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        if not c or not d:
            continue
        img = np.asanyarray(c.get_data())
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if c.profile.format() == rs.format.rgb8 else img.copy()
        cv2.imwrite(os.path.join(out, "images", f"f{n:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg])
        cv2.imwrite(os.path.join(out, "depth", f"f{n:05d}.png"), np.asanyarray(d.get_data()))
        rows.append({"frame": n, "fnum": c.get_frame_number(), "cam_ts_ms": round(c.get_timestamp(), 3)})
        n += 1
finally:
    pipe.stop()
with open(os.path.join(out, "frames.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["frame", "fnum", "cam_ts_ms"])
    w.writeheader()
    w.writerows(rows)
json.dump({"bag": a.bag, "frames": n, "depth_scale": scale,
           "color_intrinsics": {"w": intr.width, "h": intr.height, "fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy}},
          open(os.path.join(out, "meta.json"), "w"), indent=1)
print(scene, "프레임", n)

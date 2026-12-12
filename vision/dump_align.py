#!/usr/bin/env python3
"""rs.align(뎁스 → 컬러) 결과를 프레임별로 npz에 담는다. Jetson과 PC에서 같은 파일로 돌려 비교한다.
쓰기: python dump_align.py FILE.db3 OUT.npz      (파일은 읽기만 한다)
"""
import sys
import numpy as np
import pyrealsense2 as rs

path, out = sys.argv[1], sys.argv[2]
cfg = rs.config()
cfg.enable_device_from_file(path, repeat_playback=False)
pipe = rs.pipeline()
prof = pipe.start(cfg)
prof.get_device().as_playback().set_real_time(False)
align = rs.align(rs.stream.color)
dn, cn, al, raw, col = [], [], [], [], []
while True:
    ok, fs = pipe.try_wait_for_frames(2000)
    if not ok:
        break
    d, c = fs.get_depth_frame(), fs.get_color_frame()
    if not d or not c:
        continue
    a = align.process(fs)
    dn.append(d.get_frame_number()); cn.append(c.get_frame_number())
    raw.append(np.asanyarray(d.get_data()).copy())
    al.append(np.asanyarray(a.get_depth_frame().get_data()).copy())
    col.append(int(np.asanyarray(c.get_data()).astype(np.uint64).sum()))
pipe.stop()
np.savez_compressed(out, depth_no=np.array(dn), color_no=np.array(cn), aligned=np.stack(al), raw=np.stack(raw), color_sum=np.array(col),
                    rs_version=rs.__version__)
print("rs", rs.__version__, "framesets", len(dn), "depth_no", dn[0], dn[-1], "color_no", cn[0], cn[-1], "aligned valid mean", float((np.stack(al) > 0).sum(axis=(1, 2)).mean()))

import sys, time, numpy as np, cv2, pyrealsense2 as rs
from ultralytics import YOLO
OUT = sys.argv[1]
FPS = int(sys.argv[2]) if len(sys.argv) > 2 else 30  # 12-08까지는 15 고정
pipe = rs.pipeline(); cfg = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, FPS)
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, FPS)
pipe.start(cfg); align = rs.align(rs.stream.color)
for _ in range(2 * FPS): fs = pipe.wait_for_frames()
fs = align.process(pipe.wait_for_frames())
color = np.asanyarray(fs.get_color_frame().get_data()).copy()
d = fs.get_depth_frame(); D = np.asanyarray(d.get_data())
pipe.stop()
m = YOLO("yolo11n.pt")
r = m.predict(color, device=0, verbose=False, conf=0.25)[0]
names = r.names; vis = color.copy()
for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
    x1, y1, x2, y2 = b.astype(int); n = names[int(c)]
    if n == "person":
        vis[y1:y2, x1:x2] = cv2.GaussianBlur(vis[y1:y2, x1:x2], (0, 0), 15); continue
    roi = D[y1 + (y2 - y1) * 35 // 100:y2 - (y2 - y1) * 35 // 100, x1 + (x2 - x1) * 35 // 100:x2 - (x2 - x1) * 35 // 100]
    z = np.median(roi[roi > 0]) if (roi > 0).any() else 0
    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(vis, f"{n} {s:.2f} Z={z:.0f}mm", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    print(n, round(float(s), 2), "Z_mm", int(z))
valid = D[D > 0]
print("depth valid %.1f%%, median %d mm, min %d mm" % (100 * valid.size / D.size, np.median(valid), valid.min()))
Dn = np.clip((D.astype(np.float32) - 300) / (900 - 300), 0, 1); dv = cv2.applyColorMap((Dn * 255).astype(np.uint8), cv2.COLORMAP_JET); dv[D == 0] = 0; cv2.putText(dv, 'depth 0.3-0.9 m (blue=near, red=far), black=no depth', (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
cv2.imwrite(OUT, np.hstack([vis, dv]))
print("saved", OUT, time.strftime("%H:%M:%S"))

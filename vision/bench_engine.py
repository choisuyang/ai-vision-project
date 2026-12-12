#!/usr/bin/env python3
"""YOLO 엔진 속도만 재는 스크립트 — 개선 사다리 C (속도).

카메라 속도(USB 2.0에서 12.7fps)와 떼어 놓고, 저장된 같은 이미지 300장으로 엔진만 반복해 잰다.
전처리·추론·후처리 ms를 따로 남긴다 (Ultralytics results.speed).

이미지 준비 (한 번만):
  python3 bench_engine.py --grab-bag bags/20261206_pos_10pt --images bench_images      # .bag에서 300장 뽑기
  python3 bench_engine.py --grab-camera --images bench_images                           # 카메라에서 300장 찍기
측정:
  python3 bench_engine.py --model yolo11n.pt   --images bench_images    # C0 PyTorch
  python3 bench_engine.py --model best.engine  --images bench_images    # C1/C2 TensorRT 엔진
엔진 만들기 (참고): yolo export model=best.pt format=engine half=True          (FP16)
                    yolo export model=best.pt format=engine int8=True data=data.yaml  (INT8)

결과: runs/bench/<시각>_<모델 이름>/ 에 per_image.csv(이미지별 ms)와 summary.txt
"""
import argparse
import csv
import datetime as dt
import glob
import hashlib
import os
import platform
import subprocess
import sys
import time

import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", default="bench_images", help="측정 이미지 폴더")
    p.add_argument("--n", type=int, default=300, help="쓸 이미지 수")
    p.add_argument("--model", default="yolo11n.pt", help=".pt 또는 TensorRT .engine")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--half", action="store_true", help=".pt를 FP16으로 추론 (엔진은 만들 때 정해짐)")
    p.add_argument("--device", default=None)
    p.add_argument("--warmup", type=int, default=20, help="측정 전에 버리는 추론 수")
    p.add_argument("--repeat", type=int, default=1, help="이미지 묶음 반복 횟수")
    p.add_argument("--out", default="runs/bench")
    p.add_argument("--note", default="", help="조건 메모 (jetson_clocks 켰는지, 화면 껐는지 등)")
    p.add_argument("--grab-bag", nargs="+", default=None, help="녹화 파일(.db3/.bag)이나 폴더에서 이미지를 뽑아 --images에 저장")
    p.add_argument("--grab-camera", action="store_true", help="카메라에서 이미지를 찍어 --images에 저장")
    p.add_argument("--grab-every", type=float, default=0.3, help="카메라로 찍을 때 간격(초)")
    return p.parse_args()


def sha1(path):
    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:10]
    except OSError:
        return "(없음)"


def grab_from_bag(items, out, n):
    import pyrealsense2 as rs
    bags = []
    for it in items:
        bags += (sorted(glob.glob(os.path.join(it, "*.bag")) + glob.glob(os.path.join(it, "*.db3")))
                 if os.path.isdir(it) else [it])
    frames = []
    for b in bags:
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device_from_file(b, repeat_playback=False)
        prof = pipe.start(cfg)
        prof.get_device().as_playback().set_real_time(False)
        while True:
            ok, fr = pipe.try_wait_for_frames(2000)
            if not ok:
                break
            c = fr.get_color_frame()
            if c:
                img = np.asanyarray(c.get_data()).copy()
                if c.get_profile().format() == rs.format.rgb8:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                frames.append((os.path.splitext(os.path.basename(b))[0], img))
        pipe.stop()
    if not frames:
        sys.exit("컬러 프레임을 찾지 못했습니다")
    idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
    os.makedirs(out, exist_ok=True)
    for k, i in enumerate(idx):
        src, img = frames[i]
        cv2.imwrite(os.path.join(out, f"{k:04d}_{src}.jpg"), img)
    print(f"{len(frames)}프레임 중 {len(idx)}장을 {out}에 저장")


def grab_from_camera(out, n, every, fps=30):
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, fps)
    pipe.start(cfg)
    os.makedirs(out, exist_ok=True)
    try:
        for _ in range(fps):  # 1초어치 버림 (12-08까지는 15프레임)
            pipe.wait_for_frames(5000)
        last = 0.0
        k = 0
        while k < n:
            fr = pipe.wait_for_frames(5000)
            if time.perf_counter() - last < every:
                continue
            last = time.perf_counter()
            cv2.imwrite(os.path.join(out, f"{k:04d}_cam.jpg"), np.asanyarray(fr.get_color_frame().get_data()))
            k += 1
            if k % 50 == 0:
                print(f"{k}/{n}", flush=True)
    finally:
        pipe.stop()
    print(f"{n}장을 {out}에 저장")


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def main():
    args = parse_args()
    if args.grab_bag:
        grab_from_bag(args.grab_bag, args.images, args.n)
        return
    if args.grab_camera:
        grab_from_camera(args.images, args.n, args.grab_every)
        return

    files = sorted(f for f in glob.glob(os.path.join(args.images, "*")) if f.lower().endswith(IMG_EXT))[:args.n]
    if not files:
        sys.exit(f"이미지가 없습니다: {args.images} (먼저 --grab-bag 또는 --grab-camera)")
    imgs = [cv2.imread(f) for f in files]

    import torch
    import ultralytics
    from ultralytics import YOLO
    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(args.model, task="detect")
    kw = dict(imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)
    if args.half and not args.model.endswith(".engine"):
        kw["half"] = True
    for i in range(args.warmup):
        model.predict(imgs[i % len(imgs)], **kw)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out, f"{stamp}_{os.path.splitext(os.path.basename(args.model))[0]}"
                                     f"{'_half' if kw.get('half') else ''}_{args.imgsz}")
    os.makedirs(out_dir, exist_ok=True)
    power = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.strip().splitlines()
    header = [
        f"command: {' '.join(sys.argv)}",
        f"note: {args.note}",
        f"started: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"model: {args.model} sha1={sha1(args.model)} imgsz={args.imgsz} half={kw.get('half', False)} device={device}",
        f"images: {args.images} n={len(files)} repeat={args.repeat} warmup={args.warmup}",
        f"power: {power[0] if power else '?'} (jetson_clocks 상태는 sudo가 필요해 기록 안 함)",
        f"versions: torch {torch.__version__} | ultralytics {ultralytics.__version__} | python {platform.python_version()}",
    ]
    rows = []
    t_all = time.perf_counter()
    for rep in range(args.repeat):
        for f, img in zip(files, imgs):
            t0 = time.perf_counter()
            r = model.predict(img, **kw)[0]
            wall = (time.perf_counter() - t0) * 1000
            rows.append({"repeat": rep, "image": os.path.basename(f), "pre_ms": round(r.speed["preprocess"], 3),
                         "infer_ms": round(r.speed["inference"], 3), "post_ms": round(r.speed["postprocess"], 3),
                         "wall_ms": round(wall, 3), "n_det": len(r.boxes)})
    total_s = time.perf_counter() - t_all

    with open(os.path.join(out_dir, "per_image.csv"), "w", newline="", encoding="utf-8") as fo:
        for h in header:
            fo.write(f"# {h}\n")
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = header + [""]
    for k in ("pre_ms", "infer_ms", "post_ms", "wall_ms"):
        a = [r[k] for r in rows]
        lines.append(f"{k:<9} mean {np.mean(a):7.2f}  median {pct(a, 50):7.2f}  p95 {pct(a, 95):7.2f}")
    lines.append(f"throughput: {len(rows) / total_s:.1f} 장/초 (wall 기준, {len(rows)}회)")
    lines.append(f"detections: 평균 {np.mean([r['n_det'] for r in rows]):.2f}개/장")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as fo:
        fo.write(text + "\n")
    print(text)
    print(f"결과 폴더: {out_dir}")


if __name__ == "__main__":
    main()

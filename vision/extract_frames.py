#!/usr/bin/env python3
"""학습·검증 녹화(.db3)에서 0.5초 간격 프레임을 뽑는다 (AI 비전 12-07 할 일 3-b). Jetson 전용 (pyrealsense2 + MediaPipe + YOLO).

  python3 extract_frames.py --out datasets/frames_20261206 bags/20261206_train_tumbler_s1 bags/20261206_val_tumbler ...
  (녹화 폴더마다 <세션>.db3와 <세션>.json이 있어야 한다. 세션 이름 = .db3 파일 이름)

만드는 것 — augment_frames.py 입력 형식 그대로 (labels/는 자동 라벨 단계가 PC에서 만든다)
  <out>/classes.txt                     tumbler / box / mouse
  <out>/<세션>/images/<세션>_f00000.jpg  컬러 640x480 (JPEG 95). 번호 = 녹화 안에서 몇 번째 프레임인지 (0부터)
  <out>/<세션>/depth/<이름>.png          컬러에 정렬한 깊이 uint16 (rs.align). 컬러와 같은 픽셀
  <out>/<세션>/persons/<이름>.txt        사람·손 박스 cx cy w h conf (0~1). 없으면 빈 파일 (모든 프레임에 만듦)
                                        = COCO person (conf 0.25 이상, B0 설정) + MediaPipe 손 21점 박스 (둘레 15px 넓힘)
  <out>/<세션>/coco/<이름>.txt           COCO 검출 전부: 이름 cx cy w h conf (conf 0.10 이상, 이름의 빈칸은 _). 자동 라벨의 위치 힌트
  <out>/<세션>/hands/<이름>.txt          손 21점: 한 줄에 손 하나 = 점수 출처(track/static) x0 y0 ... x20 y20 (0~1). 없으면 빈 파일
  <out>/<세션>/meta.json                 컬러 내부 파라미터, depth_scale, source_bags(경로·sha1·녹화 시각), 뽑은 조건, 버전
  <out>/<세션>/frames.csv                프레임마다 이름·녹화 프레임 번호·카메라 시각·사람/손/COCO 개수
손 21점: 추적 방식(complexity 1, 손 2개까지)으로 녹화의 모든 프레임을 차례로 돌리고, 뽑는 프레임에서 손이 없으면 그 장만 정지 사진 방식으로 한 번 더 찾는다.
녹화 원본은 읽기만 한다. 시작과 끝에 sha1을 다시 계산해 같으면 로그에 적는다 (다르면 멈춤).
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

HERE = os.path.dirname(os.path.abspath(__file__))
LEGACY_DIR = os.path.join(HERE, ".mp_legacy")
CLASSES = ("tumbler", "box", "mouse")
PERSON_CONF = 0.25
HAND_PAD = 15


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bags", nargs="+", help="녹화 폴더 (안에 <세션>.db3, <세션>.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--interval-ms", type=float, default=500.0)
    p.add_argument("--model", default=os.path.join(HERE, "yolo11n.pt"))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--coco-conf", type=float, default=0.10)
    p.add_argument("--jpeg", type=int, default=95)
    p.add_argument("--max-frames", type=int, default=0, help="시험용: 녹화마다 앞에서 이만큼만 읽음 (0 = 전부)")
    return p.parse_args()


def sha1_file(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def make_hands():
    if LEGACY_DIR not in sys.path:
        sys.path.insert(0, LEGACY_DIR)  # 이 프로세스에서만 0.10.18 (사용자 설치 1.3.0은 그대로)
    import mediapipe as mp
    if not hasattr(mp, "solutions"):
        raise RuntimeError(f"legacy mediapipe를 못 찾음: {mp.__file__}")
    H = mp.solutions.hands.Hands
    track = H(static_image_mode=False, max_num_hands=2, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    static = H(static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=0.5)
    return track, static, mp.__version__


def hands_of(h, rgb):
    r = h.process(rgb)
    out = []
    if r.multi_hand_landmarks:
        for i, lm in enumerate(r.multi_hand_landmarks):
            sc = r.multi_handedness[i].classification[0].score if r.multi_handedness and i < len(r.multi_handedness) else 0.0
            out.append((float(sc), [(p.x, p.y) for p in lm.landmark]))
    return out


def log(f, s):
    line = f"{dt.datetime.now().strftime('%H:%M:%S')} {s}"
    print(line, flush=True)
    f.write(line + "\n")
    f.flush()


def one_bag(folder, a, model, names, device, track, static, mp_ver, lf):
    folder = os.path.abspath(folder)
    db3 = [x for x in sorted(os.listdir(folder)) if x.endswith(".db3")]
    if len(db3) != 1:
        raise SystemExit(f"{folder}: .db3가 하나가 아님 {db3}")
    session = os.path.splitext(db3[0])[0]
    bag = os.path.join(folder, db3[0])
    out = os.path.join(a.out, session)
    if os.path.exists(out):
        raise SystemExit(f"이미 있음 (덮어쓰지 않음): {out}")
    obj = next((c for c in CLASSES if f"_{c}" in session), None)
    if obj is None or not (session.startswith("train_") or session.startswith("val_")):
        raise SystemExit(f"세션 이름에서 물체·train/val을 알 수 없음: {session}")
    rec = {}
    jp = os.path.join(folder, session + ".json")
    if os.path.exists(jp):
        with open(jp, encoding="utf-8") as f:
            rec = json.load(f)
    st0 = os.stat(bag)
    t0 = time.time()
    sha = sha1_file(bag)
    log(lf, f"[{session}] {bag} {st0.st_size / 1e6:.1f}MB sha1 {sha[:10]} ({time.time() - t0:.1f}s), 녹화 {rec.get('recorded')}, 프레임 {rec.get('frames_in_bag')}")
    for d in ("images", "depth", "persons", "coco", "hands"):
        os.makedirs(os.path.join(out, d))

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device_from_file(bag, repeat_playback=False)
    prof = pipe.start(cfg)
    prof.get_device().as_playback().set_real_time(False)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    ci = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    align = rs.align(rs.stream.color)
    rows, n, next_t, t_first, last_ts = [], 0, None, None, None
    n_static = 0
    try:
        while True:
            ok, fs = pipe.try_wait_for_frames(3000)
            if not ok:
                break
            fs = align.process(fs)
            c, d = fs.get_color_frame(), fs.get_depth_frame()
            if not c or not d:
                continue
            ts = c.get_timestamp()
            if last_ts is not None and ts <= last_ts:  # 같은 프레임이 다시 옴
                continue
            last_ts = ts
            img = np.asanyarray(c.get_data())
            rgb = img if c.profile.format() == rs.format.rgb8 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if c.profile.format() == rs.format.rgb8 else img
            hands = [(s, "track", p) for s, p in hands_of(track, rgb)]  # 모든 프레임 (추적이 이어지게)
            if t_first is None:
                t_first, next_t = ts, ts
            if ts >= next_t - 1.0:
                while next_t <= ts + 1.0:
                    next_t += a.interval_ms
                H, W = bgr.shape[:2]
                name = f"{session}_f{n:05d}"
                if not hands:
                    hands = [(s, "static", p) for s, p in hands_of(static, rgb)]
                    n_static += bool(hands)
                depth = np.asanyarray(d.get_data())
                assert depth.dtype == np.uint16 and depth.shape == (H, W), (depth.dtype, depth.shape)
                res = model.predict(bgr, imgsz=a.imgsz, conf=a.coco_conf, device=device, verbose=False)[0]
                coco, persons = [], []
                for k in range(len(res.boxes)):
                    x1, y1, x2, y2 = (float(v) for v in res.boxes.xyxy[k].cpu().numpy())
                    conf, nm = float(res.boxes.conf[k]), names[int(res.boxes.cls[k])]
                    line = f"{(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f} {conf:.3f}"
                    coco.append(nm.replace(" ", "_") + " " + line)
                    if nm == "person" and conf >= PERSON_CONF:
                        persons.append(line)
                n_person = len(persons)
                hlines = []
                for sc, src, pts in hands:
                    xs, ys = [min(max(x, 0.0), 1.0) * W for x, _ in pts], [min(max(y, 0.0), 1.0) * H for _, y in pts]
                    x1, y1, x2, y2 = max(min(xs) - HAND_PAD, 0), max(min(ys) - HAND_PAD, 0), min(max(xs) + HAND_PAD, W), min(max(ys) + HAND_PAD, H)
                    persons.append(f"{(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f} {sc:.3f}")
                    hlines.append(f"{sc:.3f} {src} " + " ".join(f"{x:.5f} {y:.5f}" for x, y in pts))
                cv2.imwrite(os.path.join(out, "images", name + ".jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg])
                cv2.imwrite(os.path.join(out, "depth", name + ".png"), depth)
                for sub, lines in (("persons", persons), ("coco", coco), ("hands", hlines)):
                    with open(os.path.join(out, sub, name + ".txt"), "w", encoding="utf-8") as f:
                        f.write("".join(x + "\n" for x in lines))
                rows.append({"name": name, "index": n, "fnum": c.get_frame_number(), "cam_ts_ms": round(ts, 3), "t_s": round((ts - t_first) / 1000.0, 3),
                             "n_person": n_person, "n_hand": len(hands), "hand_src": hands[0][1] if hands else "",
                             "n_coco": len(coco), "coco": ";".join(x.split()[0] + ":" + x.split()[-1] for x in coco),
                             "depth_valid_pct": round(100.0 * float((depth > 0).mean()), 1)})
            n += 1
            if a.max_frames and n >= a.max_frames:
                break
    finally:
        pipe.stop()
    sha_after, st1 = sha1_file(bag), os.stat(bag)
    same = sha_after == sha and st1.st_mtime == st0.st_mtime and st1.st_size == st0.st_size
    meta = {
        "session": session, "class": obj, "split": session.split("_")[0],
        "color_intrinsics": {"fx": ci.fx, "fy": ci.fy, "ppx": ci.ppx, "ppy": ci.ppy, "width": ci.width, "height": ci.height,
                             "model": str(ci.model), "coeffs": list(ci.coeffs)},
        "depth_scale": scale, "depth_aligned_to": "color (rs.align)",
        "source_bags": [{"path": bag, "sha1": sha, "recorded_at": rec.get("recorded"), "size_bytes": st0.st_size,
                         "frames_in_bag": rec.get("frames_in_bag"), "frames_read": n}],
        "extract": {"interval_ms": a.interval_ms, "frames": len(rows), "jpeg_quality": a.jpeg, "name": "<세션>_f<녹화 안 프레임 번호 5자리>",
                    "persons": f"COCO person conf >= {PERSON_CONF} + 손 21점 박스 (둘레 {HAND_PAD}px)", "coco_conf": a.coco_conf,
                    "hands": "MediaPipe legacy solutions.hands complexity 1, 손 2개까지, 추적(모든 프레임) → 없으면 정지 사진 방식",
                    "hands_from_static": n_static, "at": dt.datetime.now().isoformat(timespec="seconds"),
                    "bag_unchanged_after_read": same, "max_frames": a.max_frames},
        "versions": {"code": "extract_frames.py", "code_sha1": sha1_file(os.path.abspath(__file__))[:10], "python": platform.python_version(),
                     "pyrealsense2": getattr(rs, "__version__", "?"), "cv2": cv2.__version__, "numpy": np.__version__, "mediapipe": mp_ver,
                     "yolo_model": os.path.basename(a.model), "yolo_model_sha1": sha1_file(a.model)[:10], "imgsz": a.imgsz},
    }
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "frames.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    nh, npn = sum(1 for r in rows if r["n_hand"]), sum(1 for r in rows if r["n_person"])
    log(lf, f"[{session}] 읽은 프레임 {n}, 뽑은 프레임 {len(rows)} (0.5초 간격), 손 있는 장 {nh} (정지 사진 방식으로 찾은 장 {n_static}), "
            f"사람 박스 있는 장 {npn}, COCO 박스 있는 장 {sum(1 for r in rows if r['n_coco'])}, 녹화 원본 그대로 {same}, {time.time() - t0:.0f}s")
    if not same:
        raise SystemExit(f"녹화 원본이 바뀜: {bag} (앞 {sha[:10]} 뒤 {sha_after[:10]})")
    return len(rows)


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    lf = open(os.path.join(a.out, "extract_log.txt"), "a", encoding="utf-8")
    log(lf, f"시작 {dt.datetime.now().isoformat(timespec='seconds')} extract_frames.py {sha1_file(os.path.abspath(__file__))[:10]} 녹화 {len(a.bags)}개 → {a.out}")
    track, static, mp_ver = make_hands()
    from ultralytics import YOLO
    import torch
    model = YOLO(a.model)
    device = 0 if torch.cuda.is_available() else "cpu"
    model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=a.imgsz, conf=a.coco_conf, device=device, verbose=False)
    cp = os.path.join(a.out, "classes.txt")
    if not os.path.exists(cp):
        with open(cp, "w", encoding="utf-8") as f:
            f.write("".join(c + "\n" for c in CLASSES))
    total = 0
    for folder in a.bags:
        track.reset() if hasattr(track, "reset") else None  # 녹화가 바뀌면 추적 상태를 비움
        total += one_bag(folder, a, model, model.names, device, track, static, mp_ver, lf)
    log(lf, f"끝: 세션 {len(a.bags)}개, 프레임 {total}장")
    lf.close()


if __name__ == "__main__":
    main()

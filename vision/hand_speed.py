#!/usr/bin/env python3
"""손 추적 속도 판정 — MediaPipe Hands, 손 1개, 640x480 (AI 비전 프로젝트 12-06).

1) 라이브 (기본): 카메라 컬러+깊이 640x480 15fps, 깊이를 컬러에 align. 손 1개를 추적하며 잰다.
   - 손 추적 ms(RGB 변환 포함), 한 프레임 처리 ms(align+손+손가락 깊이), 실제 처리 FPS (카메라 15fps가 상한)
   - 손가락 끝(4 엄지, 8 검지) 깊이가 잡히는 비율: 5x5 주변에서 0이 아닌 값의 중앙값.
     "그럴듯함"은 손목(0) 깊이와 ±15cm 안 (기획서 F4 규칙)
   - 같은 프레임을 .db3로 녹화한다 (2)에서 같은 영상으로 다시 재려고)
   --complexity 0 1 이면 0으로 --seconds, 이어서 1로 --seconds를 잰다 (카메라는 그동안 한 번만 놓음)
2) 저장 영상 (--bag): 녹화를 프레임 대기 없이 재생해 손 추적만의 속도("자체 속도")를 잰다.
   영상을 메모리에 한 번 풀어 두고 complexity마다 같은 프레임으로 잰다.

구현
- legacy: mediapipe 0.10.18 solutions.hands (model_complexity 0/1). ~/vision/.mp_legacy에 따로 깔림 (1.3.0과 안 섞임)
- tasks : mediapipe 1.3.0 HandLandmarker (models/hand_landmarker.task, complexity 설정 없음 = full 모델 하나)
MediaPipe는 Jetson에서 CPU(XNNPACK)로 돈다.

웹 화면(dashboard.py)이 카메라를 잡고 있으면 --release로 "카메라 놓기"(이름·분)를 하고, 끝나면 다시 잡게 한다.

  python3 hand_speed.py --complexity 0 1 --seconds 60 --release         (주인 손 1분씩 2번)
  python3 hand_speed.py --bag runs/hand/<폴더>/live_c0.db3 --complexity 0 1   (자체 속도)
  python3 hand_speed.py --bag runs/hand/<폴더>/live_c0.db3 --impl tasks
결과: runs/hand/<시각>_<live|bag>_<impl>/ frames.csv, summary.json, summary.txt, (라이브) live_c*.db3, hand_c*.jpg(손 주변만)
녹화 .db3는 원본이라 사람이 흐려지지 않는다 → Jetson에만 두고 밖으로 옮기지 않는다.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np
import pyrealsense2 as rs

HERE = os.path.dirname(os.path.abspath(__file__))
LEGACY_DIR = os.path.join(HERE, ".mp_legacy")
TASK_MODEL = os.path.join(HERE, "models", "hand_landmarker.task")
TIPS = (4, 8)            # 엄지 끝, 검지 끝
WRIST = 0
WIN = 2                  # 5x5 창 = 가운데 ±2
PLAUSIBLE_MM = 150.0     # 손목 깊이 ±15cm 밖은 버림 (기획서 F4)
WARMUP_S = 1.0  # 라이브에서 버리는 시간. 12-08까지는 15프레임 (15fps에서 1초)
COLS = ["run", "frame", "t_s", "hand", "score", "align_ms", "hand_ms", "proc_ms"] + \
       [f"{k}{i}" for i in (WRIST,) + TIPS for k in ("u", "v", "d_mm", "ok")]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--impl", choices=["legacy", "tasks"], default="legacy")
    p.add_argument("--complexity", type=int, nargs="+", default=[0], choices=[0, 1], help="legacy만. 여러 개면 차례로")
    p.add_argument("--fps", type=int, default=30, help="라이브: 카메라 fps (기본 30, USB 2.x면 15)")
    p.add_argument("--seconds", type=float, default=60, help="라이브: complexity 하나당 측정 시간")
    p.add_argument("--start-delay", type=float, default=3, help="라이브: 손을 움직일 준비 시간(초)")
    p.add_argument("--bag", default=None, help="저장 영상(.db3)으로 자체 속도 재기")
    p.add_argument("--no-record", action="store_true", help="라이브에서 .db3를 남기지 않음")
    p.add_argument("--release", action="store_true", help="웹 화면의 카메라를 놓게 하고 끝나면 다시 잡게 함")
    p.add_argument("--by", default="클로드 프로그래머 손 추적 측정", help="카메라 놓기에 남길 이름")
    p.add_argument("--dashboard", default="http://192.168.55.1:8080")
    p.add_argument("--det-conf", type=float, default=0.5, help="min_detection_confidence")
    p.add_argument("--track-conf", type=float, default=0.5, help="min_tracking_confidence")
    p.add_argument("--out", default=os.path.join(HERE, "runs", "hand"))
    p.add_argument("--note", default="")
    return p.parse_args()


# ---------- MediaPipe 두 구현을 같은 모양으로 ----------
def load_mp(impl):
    if impl == "legacy":
        sys.path.insert(0, LEGACY_DIR)  # 이 프로세스에서만 0.10.18 (사용자 설치 1.3.0은 그대로)
    import mediapipe as mp
    if impl == "legacy" and not hasattr(mp, "solutions"):
        sys.exit(f"legacy mediapipe를 못 찾았습니다: {mp.__file__}")
    return mp


class HandTracker:
    """process(rgb, ts_ms) → (landmarks [(x,y) 정규화] 21개 또는 None, 점수)."""

    def __init__(self, mp, impl, complexity, args):
        self.impl = impl
        self.mp = mp
        if impl == "legacy":
            self.h = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=complexity,
                                              min_detection_confidence=args.det_conf,
                                              min_tracking_confidence=args.track_conf)
        else:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
            opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=TASK_MODEL),
                                                running_mode=vision.RunningMode.VIDEO, num_hands=1,
                                                min_hand_detection_confidence=args.det_conf,
                                                min_tracking_confidence=args.track_conf)
            self.h = vision.HandLandmarker.create_from_options(opts)
        self.last_ts = -1

    def process(self, rgb, ts_ms):
        if self.impl == "legacy":
            r = self.h.process(rgb)
            if not r.multi_hand_landmarks:
                return None, None
            score = r.multi_handedness[0].classification[0].score if r.multi_handedness else None
            return [(lm.x, lm.y) for lm in r.multi_hand_landmarks[0].landmark], score
        ts = max(int(ts_ms), self.last_ts + 1)  # VIDEO 모드는 시각이 늘어나야 함
        self.last_ts = ts
        r = self.h.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
        if not r.hand_landmarks:
            return None, None
        score = r.handedness[0][0].score if r.handedness else None
        return [(lm.x, lm.y) for lm in r.hand_landmarks[0]], score

    def close(self):
        self.h.close()


# ---------- 손가락 깊이 ----------
def depth_5x5(depth, u, v, scale):
    h, w = depth.shape
    if not (0 <= u < w and 0 <= v < h):
        return None
    win = depth[max(v - WIN, 0):v + WIN + 1, max(u - WIN, 0):u + WIN + 1]
    vals = win[win > 0]
    return float(np.median(vals)) * scale * 1000.0 if vals.size else None


def hand_row(lms, depth, scale, w, h):
    out = {}
    pts = {}
    for i in (WRIST,) + TIPS:
        u, v = int(round(lms[i][0] * w)), int(round(lms[i][1] * h))
        pts[i] = (u, v, depth_5x5(depth, u, v, scale))
    dw = pts[WRIST][2]
    for i, (u, v, d) in pts.items():
        ok = 0 if d is None else (2 if (i == WRIST or (dw is not None and abs(d - dw) <= PLAUSIBLE_MM)) else 1)
        out.update({f"u{i}": u, f"v{i}": v, f"d_mm{i}": "" if d is None else round(d, 1), f"ok{i}": ok})
    return out  # ok: 0 = 깊이 없음/화면 밖, 1 = 있지만 손목과 15cm 넘게 다름, 2 = 그럴듯함


def hand_crop(img, lms):
    """손 주변만 잘라 점을 그린다 (얼굴 등 다른 곳은 저장하지 않음)."""
    h, w = img.shape[:2]
    xs = [int(x * w) for x, _ in lms]
    ys = [int(y * h) for _, y in lms]
    m = 30
    x1, y1, x2, y2 = max(min(xs) - m, 0), max(min(ys) - m, 0), min(max(xs) + m, w), min(max(ys) + m, h)
    if x2 - x1 < 10 or y2 - y1 < 10:
        return None
    crop = img[y1:y2, x1:x2].copy()
    for k, (x, y) in enumerate(zip(xs, ys)):
        cv2.circle(crop, (x - x1, y - y1), 4 if k in TIPS else 2, (0, 0, 255) if k in TIPS else (0, 255, 0), -1)
    return crop


# ---------- 요약 ----------
def pct(a, q):
    return round(float(np.percentile(a, q)), 1) if len(a) else None


def summarize(rows, elapsed, cpu_s):
    n = len(rows)
    hands = [r for r in rows if r["hand"]]
    s = {"frames": n, "elapsed_s": round(elapsed, 2), "loop_fps": round(n / elapsed, 2) if elapsed > 0 else None,
         "hand_frames": len(hands), "hand_pct": round(100.0 * len(hands) / n, 1) if n else None,
         "cpu_cores_used": round(cpu_s / elapsed, 2) if elapsed > 0 else None}
    for k in ("align_ms", "hand_ms", "proc_ms"):
        a = [r[k] for r in rows if r[k] != ""]
        s[k + "_med"], s[k + "_p95"] = pct(a, 50), pct(a, 95)
    s["hand_fps_self"] = round(1000.0 / s["hand_ms_med"], 1) if s["hand_ms_med"] else None
    s["proc_fps_self"] = round(1000.0 / s["proc_ms_med"], 1) if s["proc_ms_med"] else None
    for i, nm in ((WRIST, "wrist"), (4, "tip4"), (8, "tip8")):  # 손이 잡힌 프레임 중 깊이가 있는/그럴듯한 비율
        if hands:
            s[f"{nm}_depth_pct"] = round(100.0 * sum(1 for r in hands if r[f"ok{i}"] >= 1) / len(hands), 1)
            s[f"{nm}_plausible_pct"] = round(100.0 * sum(1 for r in hands if r[f"ok{i}"] == 2) / len(hands), 1)
    if hands:
        s["tips_both_plausible_pct"] = round(100.0 * sum(1 for r in hands if r["ok4"] == 2 and r["ok8"] == 2) / len(hands), 1)
    return s


def decide(fps, tip_pct):
    if fps is None:
        return "판정 못 함 (손이 안 잡힘)"
    if fps >= 15:
        a = f"{fps:.1f} FPS ≥ 15 → 그대로 (매 프레임 손 추적)"
    elif fps >= 8:
        a = f"{fps:.1f} FPS (8~15) → 손 추적 격프레임 + 물체 근처 잘라 넣기, 전체 목표 10 FPS"
    else:
        a = f"{fps:.1f} FPS < 8 → 손 박스 + 3D 거리로 F5 단순화"
    if tip_pct is not None:
        a += (f" / 손가락 끝 깊이 {tip_pct:.0f}% < 50% → F5 접촉은 2D 겹침 위주" if tip_pct < 50
              else f" / 손가락 끝 깊이 {tip_pct:.0f}% ≥ 50% → 깊이로 접촉 판단 가능")
    return a


# ---------- 웹 화면 카메라 놓기 ----------
def dash(args, path, body=None):
    req = urllib.request.Request(args.dashboard + path, method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode())


def release_camera(args, minutes):
    try:
        st = dash(args, "/api/status")
    except Exception as e:  # noqa: BLE001
        print(f"웹 화면에 닿지 않음 ({e}) → 카메라가 비어 있다고 보고 계속")
        return False
    if st.get("recording"):
        sys.exit("웹 화면이 녹화 중이라 카메라를 놓게 하지 않았습니다. 녹화가 끝난 뒤 다시 실행하세요")
    if not st.get("camera_open"):
        print("웹 화면이 카메라를 잡고 있지 않음")
        return False
    dash(args, "/api/camera", {"action": "release", "by": args.by, "minutes": minutes})
    for _ in range(60):
        time.sleep(0.5)
        if not dash(args, "/api/status").get("camera_open"):
            print(f"웹 화면 카메라 놓음 ({args.by}, 최대 {minutes}분 뒤 자동으로 다시 잡음)")
            time.sleep(1.0)
            return True
    sys.exit("30초 안에 웹 화면이 카메라를 놓지 않았습니다")


def grab_camera(args):
    try:
        dash(args, "/api/camera", {"action": "grab", "by": args.by})
        print("웹 화면에 카메라를 다시 잡게 했습니다")
    except Exception as e:  # noqa: BLE001
        print(f"다시 잡기 요청 실패 ({e}): 웹 화면에서 '카메라 잡기'를 누르거나 놓기 시간이 끝나면 자동으로 잡습니다")


# ---------- 라이브 ----------
def open_camera(record_path, fps=30):
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, fps)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, fps)
    if record_path:
        cfg.enable_record_to_file(record_path)
    last = None
    for _ in range(10):  # 웹 화면이 막 놓은 직후면 잠깐 바쁠 수 있음
        try:
            prof = pipe.start(cfg)
            break
        except RuntimeError as e:
            last = e
            time.sleep(1.0)
    else:
        sys.exit(f"카메라를 열지 못했습니다: {last}")
    rec = prof.get_device().as_recorder() if record_path else None
    if rec:
        rec.pause()  # 워밍업은 저장 안 함
    dev = prof.get_device()
    info = {"camera": dev.get_info(rs.camera_info.name), "firmware": dev.get_info(rs.camera_info.firmware_version),
            "usb": dev.get_info(rs.camera_info.usb_type_descriptor)
            if dev.supports(rs.camera_info.usb_type_descriptor) else "?",
            "depth_scale": dev.first_depth_sensor().get_depth_scale()}
    return pipe, rec, info


def run_live(args, mp, out_dir, writer, stop):
    results, snaps = {}, {}
    align = rs.align(rs.stream.color)
    for c in (args.complexity if args.impl == "legacy" else [None]):
        if stop["flag"]:
            break
        name = f"c{c}" if c is not None else "tasks"
        rec_path = None if args.no_record else os.path.join(out_dir, f"live_{name}.db3")
        tracker = HandTracker(mp, args.impl, c, args)
        tracker.process(np.zeros((480, 640, 3), np.uint8), 0)  # 첫 호출(그래프 시작) 시간은 빼고 잰다
        pipe, rec, info = open_camera(rec_path, args.fps)
        try:
            for _ in range(int(round(WARMUP_S * args.fps))):
                pipe.wait_for_frames(5000)
            for s in range(int(args.start_delay), 0, -1):
                print(f"\r[{name}] {s}초 뒤 측정 시작 — 손을 움직이세요   ", end="", flush=True)
                time.sleep(1)
            print(f"\r[{name}] 측정 중 {args.seconds:.0f}초 …                ", flush=True)
            if rec:
                rec.resume()
            rows = []
            best = None
            t_start = time.perf_counter()
            cpu0 = sum(os.times()[:2])
            while not stop["flag"] and time.perf_counter() - t_start < args.seconds:
                ok, fs = pipe.try_wait_for_frames(5000)
                if not ok:
                    print("카메라 프레임이 5초 동안 안 옴")
                    break
                t0 = time.perf_counter()
                fs = align.process(fs)
                t1 = time.perf_counter()
                color, depth = fs.get_color_frame(), fs.get_depth_frame()
                if not color or not depth:
                    continue
                img = np.asanyarray(color.get_data())
                dimg = np.asanyarray(depth.get_data())
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                lms, score = tracker.process(rgb, color.get_timestamp())
                t2 = time.perf_counter()
                row = {"run": name, "frame": len(rows), "t_s": round(t0 - t_start, 3), "hand": int(lms is not None),
                       "score": "" if score is None else round(score, 3), "align_ms": round((t1 - t0) * 1000, 2),
                       "hand_ms": round((t2 - t1) * 1000, 2)}
                if lms is not None:
                    row.update(hand_row(lms, dimg, info["depth_scale"], img.shape[1], img.shape[0]))
                    if best is None or (score or 0) > best[0]:
                        best = (score or 0, img.copy(), lms)
                row["proc_ms"] = round((time.perf_counter() - t0) * 1000, 2)
                rows.append(row)
                writer.writerow(row)
            elapsed = time.perf_counter() - t_start
            cpu_s = sum(os.times()[:2]) - cpu0
        finally:
            pipe.stop()
            tracker.close()
        results[name] = summarize(rows, elapsed, cpu_s)
        results[name]["camera"] = info
        if rec_path:
            results[name]["recording"] = os.path.relpath(rec_path, HERE)
        if best is not None:
            crop = hand_crop(best[1], best[2])
            if crop is not None:
                cv2.imwrite(os.path.join(out_dir, f"hand_{name}.jpg"), crop)
        r = results[name]
        print(f"[{name}] 프레임 {r['frames']}, 손 {r['hand_pct']}%, 처리 FPS {r['loop_fps']}, 손 {r['hand_ms_med']}ms "
              f"(자체 {r['hand_fps_self']} FPS), 엄지·검지 끝 깊이 {r.get('tip4_plausible_pct')}·{r.get('tip8_plausible_pct')}%")
    return results


# ---------- 저장 영상 ----------
def load_bag(path):
    """녹화를 대기 없이 재생해 (컬러, 컬러에 맞춘 깊이, 시각 ms)를 메모리에 푼다."""
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device_from_file(path, repeat_playback=False)
    prof = pipe.start(cfg)
    prof.get_device().as_playback().set_real_time(False)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)
    frames = []
    try:
        while True:
            ok, fs = pipe.try_wait_for_frames(2000)
            if not ok:
                break
            fs = align.process(fs)
            c, d = fs.get_color_frame(), fs.get_depth_frame()
            if c and d:
                img = np.asanyarray(c.get_data()).copy()
                if c.profile.format() == rs.format.rgb8:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                frames.append((img, np.asanyarray(d.get_data()).copy(), c.get_timestamp()))
    finally:
        pipe.stop()
    return frames, scale


def run_bag(args, mp, writer, stop):
    frames, scale = load_bag(args.bag)
    print(f"{args.bag}: {len(frames)}프레임을 메모리에 풀었음")
    results = {}
    for c in (args.complexity if args.impl == "legacy" else [None]):
        name = f"c{c}" if c is not None else "tasks"
        tracker = HandTracker(mp, args.impl, c, args)
        tracker.process(np.zeros((480, 640, 3), np.uint8), 0)
        rows = []
        t_start = time.perf_counter()
        cpu0 = sum(os.times()[:2])
        for k, (img, dimg, ts) in enumerate(frames):
            if stop["flag"]:
                break
            t1 = time.perf_counter()
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            lms, score = tracker.process(rgb, ts)
            t2 = time.perf_counter()
            row = {"run": name, "frame": k, "t_s": round(t1 - t_start, 3), "hand": int(lms is not None),
                   "score": "" if score is None else round(score, 3), "align_ms": "", "hand_ms": round((t2 - t1) * 1000, 2)}
            if lms is not None:
                row.update(hand_row(lms, dimg, scale, img.shape[1], img.shape[0]))
            row["proc_ms"] = round((time.perf_counter() - t1) * 1000, 2)
            rows.append(row)
            writer.writerow(row)
        elapsed = time.perf_counter() - t_start
        tracker.close()
        results[name] = summarize(rows, elapsed, sum(os.times()[:2]) - cpu0)
        results[name]["throughput_fps"] = results[name].pop("loop_fps")  # 대기 없이 돌린 처리량
        r = results[name]
        print(f"[{name}] 프레임 {r['frames']}, 손 {r['hand_pct']}%, 손 {r['hand_ms_med']}ms (p95 {r['hand_ms_p95']}) "
              f"→ 자체 {r['hand_fps_self']} FPS, 처리량 {r['throughput_fps']} FPS, CPU {r['cpu_cores_used']}코어")
    return results


def sha1(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:10]
    except OSError:
        return None


def main():
    args = parse_args()
    if args.impl == "tasks" and not os.path.exists(TASK_MODEL):
        sys.exit(f"모델이 없습니다: {TASK_MODEL}")
    mp = load_mp(args.impl)
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out, f"{stamp}_{'bag' if args.bag else 'live'}_{args.impl}")
    os.makedirs(out_dir, exist_ok=True)
    power = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.strip().splitlines()
    meta = {"started": dt.datetime.now().isoformat(timespec="seconds"), "mode": "bag" if args.bag else "live",
            "bag": args.bag, "impl": args.impl, "mediapipe": mp.__version__, "mediapipe_path": mp.__file__,
            "model": "solutions.hands (palm_detection_* + hand_landmark_*)" if args.impl == "legacy"
            else f"{os.path.relpath(TASK_MODEL, HERE)} sha1={sha1(TASK_MODEL)}",
            "complexity": args.complexity if args.impl == "legacy" else None,
            "det_conf": args.det_conf, "track_conf": args.track_conf, "res": "640x480", "fps": 15,
            "tip_depth": "5x5 주변 0이 아닌 값 중앙값, 그럴듯함 = 손목 깊이 ±15cm 안",
            "power": power[0] if power else "?", "python": platform.python_version(),
            "code": {"hand_speed.py": sha1(os.path.abspath(__file__))}, "note": args.note,
            "command": " ".join(sys.argv)}
    released = False
    with open(os.path.join(out_dir, "frames.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        writer.writeheader()
        try:
            if args.bag:
                try:
                    meta["dashboard_camera_open"] = dash(args, "/api/status").get("camera_open")
                except Exception:  # noqa: BLE001
                    meta["dashboard_camera_open"] = None
                results = run_bag(args, mp, writer, stop)
            else:
                if args.release:
                    n = len(args.complexity) if args.impl == "legacy" else 1
                    released = release_camera(args, max(3, math.ceil(n * (args.seconds + 20) / 60) + 2))
                meta["dashboard_released_by_this"] = released
                results = run_live(args, mp, out_dir, writer, stop)
        finally:
            if released:
                grab_camera(args)
    meta["results"] = results
    first = next(iter(results.values()), {})
    lines = [f"{k}: {v}" for k, v in meta.items() if k != "results"]
    lines.append("")
    for name, r in results.items():
        fps = r.get("hand_fps_self")
        tip = None
        if r.get("tip4_plausible_pct") is not None:
            tip = min(r["tip4_plausible_pct"], r["tip8_plausible_pct"])
        r["decision"] = decide(fps, tip)
        lines.append(f"[{name}] " + ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("camera", "decision")))
        lines.append(f"[{name}] 판정(손 추적 자체 속도 기준): {r['decision']}")
    if not first:
        lines.append("결과 없음")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"결과 폴더: {out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""잡기 녹화 재생으로 YOLO + 손 추적(MediaPipe complexity 0)을 나란히 돌린다 (AI 비전 12-07 5-c). 5-b 자료도 같이 남긴다.

  python3 grasp_pair.py --bag bags/20261206_grasp_tumbler/grasp_tumbler.db3 --mode process   # 별도 프로세스 (먼저 보는 안)
  python3 grasp_pair.py --bag ... --mode thread     # 비교: 같은 프로세스 안 스레드
  python3 grasp_pair.py --bag ... --mode serial     # 비교: 한 줄로 (YOLO 다음 손)
  --no-realtime    프레임을 하나도 버리지 않고 재생 (5-b 자료용, FPS 판정에는 안 씀)
  5-c 기준을 못 넘었을 때의 분기 (12-07 할 일 "손 추적 2프레임에 1번 + 물체 근처 잘라 넣기")
  --hand-every 2   손 추적에 2프레임에 1번만 보냄. 안 보낸 프레임은 앞 손 결과를 그대로 씀 (hand_age = 몇 프레임 전 결과인지)
  --crop 320       손 추적에 물체 둘레 정사각형(한 변 320px)만 잘라 보냄. 창은 손을 못 잡고 있을 때만 옮김 (잡는 중에 옮기면 추적이 끊김)
                   물체가 한 번도 안 잡혔으면 전체 화면을 보냄. 손 21점은 전체 화면 좌표로 되돌려 적음
  --lost-every 2   (비교용 제안) 손을 못 잡고 있을 때만 2프레임에 1번 찾음. 잡고 있는 동안은 매 프레임

재생: 기본은 실시간(set_real_time(True))이라 카메라처럼 15fps로 프레임이 오고, 처리가 늦으면 librealsense가 프레임을 버린다.
  화면은 띄우지 않는다. YOLO·MediaPipe 데우기는 재생을 시작하기 전에 한다.
한 프레임: 깊이를 컬러에 align → 컬러를 손 추적 쪽에 보냄 → YOLO → 같은 프레임 번호의 손 결과를 기다림(최대 --timeout-ms)
  → 후처리(물체 앞면 깊이 = ROI 30% 중앙값 + 5cm 트림 = 사다리 A2, 손가락 끝 깊이 = 5x5 중앙값).
  process: 손 추적은 spawn한 자식 프로세스 (mediapipe 0.10.18 = ~/vision/.mp_legacy만 import, torch 없음). 이미지는 Pipe로 보냄.
  thread : 같은 프로세스의 스레드. serial: YOLO 뒤에 바로 손 추적.
5-b 자료 (기획서 F4·F5)
  손가락 끝(4·8·12·16·20) 깊이 ok = 5x5 중앙값이 있고 손목(0) 깊이 ±15cm 안.
  보이는 손가락 = ok이고 물체 앞면 깊이 + 2cm 안 (2cm 넘게 멀면 "가려짐").
  물체 깊이는 손(21점 박스)이 물체 박스와 겹치기 전 마지막으로 잰 값을 쓴다 (F5 "가리기 전 마지막 물체 위치").
결과: runs/grasp/<시각>_<장면>_<mode>[_all]/ frames.csv, summary.json, summary.txt
녹화 .db3는 원본이라 사람이 흐려지지 않는다 → 그림은 남기지 않는다 (frames.csv는 숫자만).
"""
import argparse
import csv
import datetime as dt
import json
import multiprocessing as mpc
import os
import platform
import queue
import subprocess
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np
import pyrealsense2 as rs

HERE = os.path.dirname(os.path.abspath(__file__))
LEGACY_DIR = os.path.join(HERE, ".mp_legacy")
CLASSES = ("cup,bottle,sports ball,bowl,wine glass,mouse,remote,cell phone,book,scissors,apple,orange,banana,teddy bear,vase")
TIPS = (4, 8, 12, 16, 20)       # 엄지·검지·중지·약지·새끼 끝
PALM = (0, 5, 9, 13, 17)        # 손목, 손가락 뿌리
WRIST = 0
PLAUSIBLE_MM = 150.0            # 손목 깊이 ±15cm 밖 손가락 끝은 버림 (F4)
OCCLUDE_MM = 20.0               # 물체 앞면보다 2cm 넘게 멀면 가려짐 (F4)
STAGES = ("align_ms", "send_ms", "yolo_ms", "wait_ms", "hand_ms", "post_ms", "proc_ms")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bag", required=True)
    p.add_argument("--mode", choices=("process", "thread", "serial"), default="process")
    p.add_argument("--no-realtime", action="store_true", help="프레임을 버리지 않고 재생 (5-b 자료용)")
    p.add_argument("--complexity", type=int, default=0, choices=(0, 1))
    p.add_argument("--det-conf", type=float, default=0.5)
    p.add_argument("--track-conf", type=float, default=0.5)
    p.add_argument("--model", default=os.path.join(HERE, "yolo11n.pt"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--timeout-ms", type=float, default=200.0, help="같은 프레임의 손 결과를 기다리는 최대 시간")
    p.add_argument("--hand-every", type=int, default=1, help="손 추적을 N프레임에 1번 (1 = 매 프레임)")
    p.add_argument("--crop", type=int, default=0, help="손 추적에 물체 둘레 정사각형(한 변 px)만 보냄 (0 = 전체 화면)")
    p.add_argument("--lost-every", type=int, default=1, help="손을 못 잡고 있을 때만 N프레임에 1번 찾음 (1 = 매 프레임)")
    p.add_argument("--dashboard", default="http://192.168.55.1:8080")
    p.add_argument("--out", default=os.path.join(HERE, "runs", "grasp"))
    p.add_argument("--note", default="")
    return p.parse_args()


# ---------- 손 추적 (세 방식 같은 모양: submit(fid, img) → get(fid) = (lms, score, hand_ms) 또는 None) ----------
def make_hands(complexity, det_conf, track_conf):
    if LEGACY_DIR not in sys.path:
        sys.path.insert(0, LEGACY_DIR)  # 이 프로세스에서만 0.10.18 (사용자 설치 1.3.0은 그대로)
    import mediapipe as mp
    if not hasattr(mp, "solutions"):
        raise RuntimeError(f"legacy mediapipe를 못 찾음: {mp.__file__}")
    h = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=complexity,
                                 min_detection_confidence=det_conf, min_tracking_confidence=track_conf)
    for _ in range(5):
        h.process(np.zeros((480, 640, 3), np.uint8))
    try:
        import google.protobuf as pb
        pbv = pb.__version__
    except Exception:  # noqa: BLE001
        pbv = "?"
    info = {"mediapipe": mp.__version__, "mediapipe_path": os.path.dirname(mp.__file__), "protobuf": pbv, "pid": os.getpid()}
    return h, info


def run_hands(h, img):
    t1 = time.perf_counter()
    r = h.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ms = (time.perf_counter() - t1) * 1000
    if not r.multi_hand_landmarks:
        return None, None, ms
    score = r.multi_handedness[0].classification[0].score if r.multi_handedness else None
    return [(lm.x, lm.y) for lm in r.multi_hand_landmarks[0].landmark], score, ms


def hand_proc(conn, complexity, det_conf, track_conf):
    """자식 프로세스: (fid, img)를 받아 (fid, lms, score, hand_ms)를 돌려준다. None을 받으면 CPU 시간을 보내고 끝."""
    h, info = make_hands(complexity, det_conf, track_conf)
    conn.send(info)
    cpu0, t0 = sum(os.times()[:2]), time.perf_counter()
    while True:
        msg = conn.recv()
        if msg is None:
            break
        fid, img = msg
        lms, score, ms = run_hands(h, img)
        conn.send((fid, lms, score, ms))
    conn.send({"cpu_s": sum(os.times()[:2]) - cpu0, "wall_s": time.perf_counter() - t0})
    h.close()


class ProcRunner:
    def __init__(self, a):
        ctx = mpc.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.p = ctx.Process(target=hand_proc, args=(child, a.complexity, a.det_conf, a.track_conf), daemon=True)
        self.p.start()
        self.info = self.conn.recv()

    def submit(self, fid, img):
        self.conn.send((fid, img))

    def get(self, fid, timeout_s):
        end = time.perf_counter() + timeout_s
        while True:
            left = end - time.perf_counter()
            if left <= 0 or not self.conn.poll(left):
                return None
            rid, lms, score, ms = self.conn.recv()
            if rid == fid:
                return lms, score, ms
            # 늦게 온 앞 프레임 결과는 버림

    def close(self):
        self.conn.send(None)
        while True:  # 남은 결과를 비우고 CPU 시간을 받음
            m = self.conn.recv()
            if isinstance(m, dict):
                self.p.join(5)
                return m


class ThreadRunner:
    def __init__(self, a):
        self.h, self.info = make_hands(a.complexity, a.det_conf, a.track_conf)
        self.inq, self.outq = queue.Queue(), queue.Queue()
        self.cpu_s = 0.0
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()

    def loop(self):
        t0 = time.thread_time()
        while True:
            m = self.inq.get()
            if m is None:
                break
            fid, img = m
            lms, score, ms = run_hands(self.h, img)
            self.outq.put((fid, lms, score, ms))
        self.cpu_s = time.thread_time() - t0

    def submit(self, fid, img):
        self.inq.put((fid, img))

    def get(self, fid, timeout_s):
        end = time.perf_counter() + timeout_s
        while True:
            left = end - time.perf_counter()
            if left <= 0:
                return None
            try:
                rid, lms, score, ms = self.outq.get(timeout=left)
            except queue.Empty:
                return None
            if rid == fid:
                return lms, score, ms

    def close(self):
        self.inq.put(None)
        self.t.join(5)
        self.h.close()
        return {"cpu_s": self.cpu_s, "note": "스레드 CPU 시간 (프로세스 CPU에도 포함)"}


class SerialRunner:
    def __init__(self, a):
        self.h, self.info = make_hands(a.complexity, a.det_conf, a.track_conf)
        self.img = None

    def submit(self, fid, img):
        self.img = img

    def get(self, fid, timeout_s):
        return run_hands(self.h, self.img)

    def close(self):
        self.h.close()
        return {}


# ---------- 깊이 ----------
def depth_5x5(depth, u, v, scale):
    h, w = depth.shape
    if not (0 <= u < w and 0 <= v < h):
        return None
    win = depth[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3]
    vals = win[win > 0]
    return float(np.median(vals)) * scale * 1000.0 if vals.size else None


def roi_depth(depth, box, scale, frac=0.30, trim_mm=50.0, min_valid=0.1):
    """사다리 A2: 박스 가운데 30% 영역의 중앙값, 그 값 ±5cm 안 점으로 다시 중앙값 (mm)."""
    x1, y1, x2, y2 = box
    h, w = depth.shape
    u, v = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * frac / 2, (y2 - y1) * frac / 2
    patch = depth[max(int(v - hh), 0):min(int(v + hh), h - 1) + 1, max(int(u - hw), 0):min(int(u + hw), w - 1) + 1]
    valid = patch[patch > 0].astype(np.float32) * scale * 1000.0
    if valid.size == 0 or valid.size / max(patch.size, 1) < min_valid:
        return None
    z = float(np.median(valid))
    kept = valid[np.abs(valid - z) <= trim_mm]
    return float(np.median(kept)) if kept.size else z


def boxes_overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


# ---------- 기록 ----------
def pct(a, q):
    return round(float(np.percentile(a, q)), 2) if len(a) else None


def cpu_stat():
    with open("/proc/stat") as f:
        v = [float(x) for x in f.readline().split()[1:]]
    idle = v[3] + v[4]
    return sum(v), idle


def dash_status(url):
    try:
        with urllib.request.urlopen(url + "/api/status", timeout=3) as r:
            d = json.load(r)
        return {"on": True, "camera_open": d.get("camera_open"), "released": bool(d.get("released")), "fps": d.get("fps"), "recording": d.get("recording"),
                "yolo_ms": (d.get("perf") or {}).get("yolo_ms"), "proc_ms": (d.get("perf") or {}).get("proc_ms")}
    except Exception as e:  # noqa: BLE001
        return {"on": False, "error": str(e)}


def run_cmd(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def main():
    a = parse_args()
    scene = os.path.splitext(os.path.basename(a.bag))[0]
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = (f"_h{a.hand_every}" if a.hand_every > 1 else "") + (f"_c{a.crop}" if a.crop else "") + (f"_lost{a.lost_every}" if a.lost_every > 1 else "")
    out_dir = os.path.join(a.out, f"{stamp}_{scene}_{a.mode}{tag}{'_all' if a.no_realtime else ''}")
    os.makedirs(out_dir, exist_ok=True)

    # 데우기 (재생 시작 전)
    runner = {"process": ProcRunner, "thread": ThreadRunner, "serial": SerialRunner}[a.mode](a)
    from ultralytics import YOLO
    import torch
    import ultralytics
    model = YOLO(a.model)
    names = model.names
    class_ids = [i for i, n in names.items() if n in CLASSES.split(",")]
    device = 0 if torch.cuda.is_available() else "cpu"
    for _ in range(5):
        model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=a.imgsz, conf=a.conf, classes=class_ids, device=device, verbose=False)
    dash0 = dash_status(a.dashboard)

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device_from_file(a.bag, repeat_playback=False)
    prof = pipe.start(cfg)
    prof.get_device().as_playback().set_real_time(not a.no_realtime)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)

    cols = ["frame", "fnum", "cam_ts_ms", "t_s"] + list(STAGES) + \
           ["sent", "paired", "hand", "hand_age", "crop", "score", "n_det", "det_cls", "det_conf", "x1", "y1", "x2", "y2",
            "obj_src", "obj_mm", "obj_now_mm", "overlap"] + \
           [f"d{i}" for i in sorted(set(TIPS + PALM))] + [f"ok{i}" for i in TIPS] + [f"vis{i}" for i in TIPS] + ["lms"]
    fcsv = open(os.path.join(out_dir, "frames.csv"), "w", newline="", encoding="utf-8")
    w = csv.DictWriter(fcsv, fieldnames=cols)
    w.writeheader()
    rows = []
    obj = {"box": None, "mm": None}
    last_lost, last_sent, crop_win, carry = True, -10 ** 9, None, None  # 앞 손 결과가 못 잡음인지, 마지막으로 보낸 프레임, 자르는 창, 앞 손 21점
    cpu_main0, sys0 = sum(os.times()[:2]), cpu_stat()
    t_start = None
    n = 0
    try:
        while True:
            ok, fs = pipe.try_wait_for_frames(3000)
            if not ok:
                break
            t0 = time.perf_counter()
            if t_start is None:
                t_start = t0
            fs = align.process(fs)
            c, d = fs.get_color_frame(), fs.get_depth_frame()
            if not c or not d:
                continue
            img = np.asanyarray(c.get_data())
            if c.profile.format() == rs.format.rgb8:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            else:
                img = img.copy()
            depth = np.asanyarray(d.get_data()).copy()
            t1 = time.perf_counter()
            H, W = img.shape[:2]
            # 이 프레임을 손 추적에 보낼지 (격프레임), 무엇을 보낼지 (잘라 넣기)
            send = n % a.hand_every == 0
            if send and a.lost_every > 1 and last_lost and n - last_sent < a.lost_every:
                send = False
            win = None
            if send:
                if a.crop:
                    if (crop_win is None or last_lost) and obj["box"] is not None:
                        side = min(a.crop, W, H)
                        cx, cy = (obj["box"][0] + obj["box"][2]) / 2, (obj["box"][1] + obj["box"][3]) / 2
                        crop_win = (int(min(max(cx - side / 2, 0), W - side)), int(min(max(cy - side / 2, 0), H - side)), side)
                    win = crop_win
                runner.submit(n, img if win is None else np.ascontiguousarray(img[win[1]:win[1] + win[2], win[0]:win[0] + win[2]]))
            t2 = time.perf_counter()
            res = model.predict(img, imgsz=a.imgsz, conf=a.conf, classes=class_ids, device=device, verbose=False)[0]
            t3 = time.perf_counter()
            hr = runner.get(n, a.timeout_ms / 1000.0) if send else None
            t4 = time.perf_counter()

            row = {"frame": n, "fnum": c.get_frame_number(), "cam_ts_ms": round(c.get_timestamp(), 3), "t_s": round(t0 - t_start, 4),
                   "sent": int(send), "paired": int(hr is not None) if send else "", "hand": 0,
                   "crop": "" if win is None else f"{win[0]},{win[1]},{win[2]}"}
            b = res.boxes
            row["n_det"] = len(b)
            det = None
            if len(b):
                k = int(np.argmax(b.conf.cpu().numpy()))
                det = tuple(float(x) for x in b.xyxy[k].cpu().numpy())
                row.update({"det_cls": names[int(b.cls[k])], "det_conf": round(float(b.conf[k]), 3),
                            "x1": round(det[0], 1), "y1": round(det[1], 1), "x2": round(det[2], 1), "y2": round(det[3], 1)})
            lms = None
            if send:
                carry = None
                if hr is not None:
                    lms, score, hand_ms = hr
                    row["hand_ms"] = round(hand_ms, 2)
                    if lms is not None:
                        if win is not None:  # 자른 창 좌표 → 전체 화면 좌표
                            lms = [((win[0] + x * win[2]) / W, (win[1] + y * win[2]) / H) for x, y in lms]
                        row["hand"] = 1
                        row["hand_age"] = 0
                        row["score"] = round(score, 3) if score is not None else ""
                    carry = lms
                    last_lost = lms is None
                last_sent = n
            elif a.hand_every > 1 and carry is not None:  # 안 보낸 프레임: 앞 손 결과를 그대로 (깊이는 이번 프레임 것)
                lms = carry
                row["hand"] = 1
                row["hand_age"] = n - last_sent
            hbox = None
            if lms is not None:
                px = [(min(max(int(round(x * W)), 0), W - 1), min(max(int(round(y * H)), 0), H - 1)) for x, y in lms]
                xs, ys = [p[0] for p in px], [p[1] for p in px]
                hbox = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
                row["lms"] = ";".join(f"{u},{v}" for u, v in px)
            # 물체 깊이: 손이 물체 박스와 겹치기 전 마지막 값 (겹치면 앞 값 유지)
            now = roi_depth(depth, det, scale) if det is not None else None
            row["obj_now_mm"] = "" if now is None else round(now, 1)
            ref_box = det if det is not None else obj["box"]
            ov = int(hbox is not None and ref_box is not None and boxes_overlap(hbox, ref_box))
            row["overlap"] = ov
            if det is not None and not ov and now is not None:
                obj = {"box": det, "mm": now}
                row["obj_src"] = "det"
            elif obj["mm"] is not None:
                row["obj_src"] = "kept"
            row["obj_mm"] = "" if obj["mm"] is None else round(obj["mm"], 1)
            if lms is not None:
                dd = {i: depth_5x5(depth, px[i][0], px[i][1], scale) for i in sorted(set(TIPS + PALM))}
                for i, v in dd.items():
                    row[f"d{i}"] = "" if v is None else round(v, 1)
                dw = dd[WRIST]
                for i in TIPS:
                    okk = dd[i] is not None and dw is not None and abs(dd[i] - dw) <= PLAUSIBLE_MM
                    row[f"ok{i}"] = int(okk)
                    row[f"vis{i}"] = "" if obj["mm"] is None else int(okk and dd[i] <= obj["mm"] + OCCLUDE_MM)
            t5 = time.perf_counter()
            row.update({"align_ms": round((t1 - t0) * 1000, 2), "send_ms": round((t2 - t1) * 1000, 2), "yolo_ms": round((t3 - t2) * 1000, 2),
                        "wait_ms": round((t4 - t3) * 1000, 2), "post_ms": round((t5 - t4) * 1000, 2), "proc_ms": round((t5 - t0) * 1000, 2)})
            w.writerow(row)
            rows.append(row)
            n += 1
            if n % 60 == 0:
                print(f"[{scene} {a.mode}{tag}] {n}프레임 {row['t_s']:.1f}s proc {row['proc_ms']}ms yolo {row['yolo_ms']} wait {row['wait_ms']}", flush=True)
    finally:
        pipe.stop()
        fcsv.close()
    t_end = time.perf_counter()
    cpu_main = sum(os.times()[:2]) - cpu_main0
    sys1 = cpu_stat()
    child = runner.close()
    dash1 = dash_status(a.dashboard)

    wall = (rows[-1]["t_s"] + rows[-1]["proc_ms"] / 1000.0) if rows else 0.0
    ncpu = os.cpu_count() or 1
    busy = ((sys1[0] - sys0[0]) - (sys1[1] - sys0[1])) / max(1e-9, sys1[0] - sys0[0]) * ncpu
    fnums = [r["fnum"] for r in rows]
    hand_ms = [r["hand_ms"] for r in rows if r.get("hand_ms") not in (None, "")]
    sent = [r for r in rows if r["sent"]]
    summ = {
        "scene": scene, "bag": a.bag, "mode": a.mode, "realtime": not a.no_realtime, "complexity": a.complexity,
        "variant": {"hand_every": a.hand_every, "crop": a.crop, "lost_every": a.lost_every},
        "frames": n, "bag_fnum_span": (max(fnums) - min(fnums) + 1) if fnums else 0, "wall_s": round(wall, 3),
        "fps": round(n / wall, 2) if wall else None,
        "sent_frames": len(sent), "sent_pct": round(100 * len(sent) / max(1, n), 2),
        "paired_pct": round(100 * sum(r["paired"] for r in sent) / max(1, len(sent)), 2),  # 손 추적에 보낸 프레임 중
        "hand_pct": round(100 * sum(r["hand"] for r in rows) / max(1, n), 2),
        "hand_found_of_sent_pct": round(100 * sum(1 for r in sent if r["hand"]) / max(1, len(sent)), 2),
        "stages": {s: {"med": pct([r[s] for r in rows if r.get(s) not in (None, "")], 50),
                       "p95": pct([r[s] for r in rows if r.get(s) not in (None, "")], 95)} for s in STAGES},
        "hand_over_66_7_pct": round(100 * sum(1 for x in hand_ms if x > 1000 / 15) / max(1, len(hand_ms)), 2),
        "hand_over_133_3_pct": round(100 * sum(1 for x in hand_ms if x > 2000 / 15) / max(1, len(hand_ms)), 2),
        "hand_ms_max": round(max(hand_ms), 2) if hand_ms else None,
        "cpu_cores": {"main_process": round(cpu_main / max(1e-9, t_end - t_start), 2) if t_start else None,
                      "hand": round(child.get("cpu_s", 0) / max(1e-9, t_end - t_start), 2) if child.get("cpu_s") else None,
                      "system_busy": round(busy, 2), "cpu_count": ncpu},
        "hand_info": runner.info, "child": child,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                     "cv2": cv2.__version__, "numpy": np.__version__, "pyrealsense2": getattr(rs, "__version__", "?")},
        "yolo": {"model": a.model, "imgsz": a.imgsz, "conf": a.conf, "device": str(device)},
        "power": run_cmd(["nvpmodel", "-q"]).splitlines()[0] if run_cmd(["nvpmodel", "-q"]) else "",
        "dashboard_before": dash0, "dashboard_after": dash1, "note": a.note,
        "code": "grasp_pair.py", "out_dir": out_dir,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    lines = [f"{scene} {a.mode}{tag} {'실시간' if not a.no_realtime else '버리지 않음'}: {n}프레임 / 녹화 {summ['bag_fnum_span']}, "
             f"{summ['wall_s']}s, {summ['fps']} FPS, 손 추적에 보낸 프레임 {summ['sent_pct']}%, 짝맞춤(보낸 것 중) {summ['paired_pct']}%, "
             f"손 {summ['hand_pct']}% (보낸 것 중 {summ['hand_found_of_sent_pct']}%)",
             "단계 ms (중앙값/p95): " + ", ".join(f"{s} {v['med']}/{v['p95']}" for s, v in summ["stages"].items()),
             f"손 66.7ms 초과 {summ['hand_over_66_7_pct']}%, 최대 {summ['hand_ms_max']}ms",
             f"CPU 코어: 메인 {summ['cpu_cores']['main_process']}, 손 {summ['cpu_cores']['hand']}, 시스템 전체 {summ['cpu_cores']['system_busy']}"
             f" / {ncpu}",
             f"mediapipe {runner.info.get('mediapipe')} ({runner.info.get('mediapipe_path')}), protobuf {runner.info.get('protobuf')}, pid {runner.info.get('pid')}",
             f"웹 화면: 전 {dash0}, 뒤 {dash1}"]
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(out_dir)


if __name__ == "__main__":
    main()

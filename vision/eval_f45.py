#!/usr/bin/env python3
"""F4·F5 오프라인 녹화 평가 스크립트 (Jetson: TensorRT FP16 B1 + MediaPipe complexity 0 + f45.py).

잠근 f023.py / measure_f23.py / grasp_pair.py는 건드리지 않는 별도 평가 도구다.
쓰기 예:
  python3 eval_f45.py --spec bags/20261208_grasp_box/grasp_box_2.db3:box \
      bags/20261208_grasp_box/grasp_box_4.db3:box \
      bags/20261208_grasp_box/grasp_box_3.db3:mouse \
      bags/20261208_grasp_mouse/grasp_mouse_3.db3:mouse \
      --plane plane.json --model ladderC/fp16/B1_s0_last.engine --hand-every 2 --out runs/f45_eval

--spec 형식: <bag경로>[:<대상클래스>] (예: grasp_box_3.db3:mouse → 파일 이름이 box여도 mouse를 대상으로 추적).
--realtime을 주면 실제 녹화 속도로 재생해 FPS·지연을 재고, 안 주면 프레임을 버리지 않고 F5 사건을 정확히 센다.
"""
import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
import types

import cv2
import numpy as np
import pyrealsense2 as rs

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import f023
import f45
import pos3d


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spec", nargs="+", required=True, help="<bag.db3>[:<target_cls>] 목록")
    p.add_argument("--plane", default=None, help="F0 평면 JSON 경로 (없으면 첫 0.5초 정지 프레임으로 RANSAC)")
    p.add_argument("--model", default="ladderC/fp16/B1_s0_last.engine", help="YOLO 모델 (.engine 또는 .pt)")
    p.add_argument("--conf", type=float, default=0.4, help="YOLO 신뢰도 하한 (사다리 B 확정 0.4)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--mode", choices=("E0", "E1", "E2"), default="E2")
    p.add_argument("--hand-every", type=int, default=2, help="손 추적 주기 (1=매 프레임, 2=격프레임 확정값)")
    p.add_argument("--complexity", type=int, default=0, choices=(0, 1))
    p.add_argument("--filters", action="store_true", help="A3 깊이 후처리 필터 켜기 (기본 끔 = 사다리 A 확정 A2+EMA)")
    p.add_argument("--realtime", action="store_true", help="실시간 재생 FPS 측정 (기본: 버리지 않는 재생)")
    p.add_argument("--eye", default=None, help="눈 표시 CSV (scene,kind,start,end)")
    p.add_argument("--out", default="runs/f45_eval")
    return p.parse_args()


def split_spec(s):
    # Windows 드라이브 문자(C:\...)와 구분하기 위해 마지막 ':' 뒤가 클래스 이름일 때만 분리
    if ":" in s:
        head, tail = s.rsplit(":", 1)
        if tail in ("tumbler", "box", "mouse", "cup", "bottle"):
            return head, tail
    return s, None


def fit_plane_from_bag(path, use_filters=False, seconds=0.5):
    pipe, prof = pos3d.open_bag(path)
    scale = prof.get_device().first_depth_sensor().get_depth_scale() * 1000.0
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = (intr.fx, intr.fy, intr.ppx, intr.ppy)
    align = rs.align(rs.stream.color)
    filters = pos3d.build_filters() if use_filters else None
    fr_list, t0 = [], None
    while True:
        ok, fs = pipe.try_wait_for_frames(2000)
        if not ok:
            break
        if filters is not None:
            fs = pos3d.apply_filters(filters, fs)
        fs = align.process(fs)
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        if not c or not d:
            continue
        ts = c.get_timestamp()
        t0 = ts if t0 is None else t0
        fr_list.append(np.asanyarray(d.get_data()).copy())
        if ts - t0 >= seconds * 1000.0 - 1.0:
            break
    pipe.stop()
    if not fr_list:
        return None
    med = f023.median_depth(fr_list) * scale
    return f023.plane_from_depth(med, K)


def match_eye(events, eye_holds):
    def ov(a, b):
        return max(0, min(a[1], b[1]) - max(a[0], b[0]))
    per_eye = [[i for i, e in enumerate(events) if ov((e["start_frame"], e["end_frame"]), h) > 0] for h in eye_holds]
    per_ev = [[j for j, h in enumerate(eye_holds) if ov((e["start_frame"], e["end_frame"]), h) > 0] for e in events]
    return per_eye, per_ev


def eval_one(bag_path, target_cls, model, worker, plane_global, args, eye_holds):
    scene = os.path.splitext(os.path.basename(bag_path))[0]
    plane = plane_global if plane_global is not None else fit_plane_from_bag(bag_path, args.filters)
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device_from_file(bag_path, repeat_playback=False)
    prof = pipe.start(cfg)
    prof.get_device().as_playback().set_real_time(bool(args.realtime))
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = (intr.fx, intr.fy, intr.ppx, intr.ppy)
    align = rs.align(rs.stream.color)
    filters = pos3d.build_filters() if args.filters else None
    calc = types.SimpleNamespace(roi_median=30.0, roi_trim_cm=5.0, roi_min_valid=0.10)
    ema = pos3d.EmaTracker(0.3, ref_dt=None)  # 15fps 녹화 재생 기본 고정 alpha (30fps 전환 기획자 결정)
    sm = f45.F5StateMachine(mode=args.mode, target_cls=target_cls)

    names = model.names
    frame_rows = []
    carry_lms = None
    carry_score = None
    last_hand_fid = -10 ** 9
    other_det_frames = {}
    n = 0
    t_wall0 = None
    last_cam_ts = 0.0

    while True:
        ok, fs = pipe.try_wait_for_frames(2000)
        if not ok:
            break
        t0 = time.perf_counter()
        if t_wall0 is None:
            t_wall0 = t0
        if filters is not None:
            fs = pos3d.apply_filters(filters, fs)
        fs = align.process(fs)
        t1 = time.perf_counter()
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        if not c or not d:
            continue
        img = np.asanyarray(c.get_data())
        if c.get_profile().format() == rs.format.rgb8:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            img = img.copy()
        depth_raw = np.asanyarray(d.get_data())
        cam_ts = float(c.get_timestamp())
        last_cam_ts = cam_ts

        send_hand = (n % args.hand_every == 0)
        if send_hand:
            worker.conn.send((n, img))
            worker.busy = True
            worker.pending_fid = n

        t2 = time.perf_counter()
        res = model.predict(img, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
        t3 = time.perf_counter()

        hand_ms = 0.0
        is_new_hand = False
        if send_hand:
            hr = worker.poll_result(timeout_s=0.5)
            if hr is not None:
                _, carry_lms, carry_score, hand_ms = hr
                last_hand_fid = n
                is_new_hand = True
        t4 = time.perf_counter()

        depth_m = depth_raw.astype(np.float32) * scale
        depth_mm = depth_m * 1000.0
        h_img, w_img = depth_raw.shape
        ema.tick(cam_ts / 1000.0)
        t_rel = t0 - t_wall0

        objs = []
        b = res.boxes
        seen_other = set()
        if len(b):
            for (x1, y1, x2, y2), cf, ci in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)):
                cn = names[ci]
                if cn == "person":
                    continue
                if target_cls and cn != target_cls:
                    seen_other.add(cn)
                u = min(max(int(round((x1 + x2) / 2.0)), 0), w_img - 1)
                v = min(max(int(round((y1 + y2) / 2.0)), 0), h_img - 1)
                hw, hh = (x2 - x1) * 0.15, (y2 - y1) * 0.15
                roi = (max(int(u - hw), 0), max(int(v - hh), 0), min(int(u + hw), w_img - 1), min(int(v + hh), h_img - 1))
                z_m, _ = pos3d.depth_at(depth_m, u, v, roi, calc)
                if z_m > 0:
                    raw_xyz = f45.deproject_pt(u, v, z_m * 1000.0, K)
                    xyz = ema.update(cn, raw_xyz, t_rel).tolist()
                    z_mm = z_m * 1000.0
                else:
                    xyz, z_mm = [np.nan, np.nan, np.nan], np.nan
                objs.append({"cls": cn, "conf": float(cf), "box": [float(x1), float(y1), float(x2), float(y2)],
                             "z_mm": z_mm, "xyz": xyz})
        for cn in seen_other:
            other_det_frames[cn] = other_det_frames.get(cn, 0) + 1

        out = sm.step(objs, carry_lms, depth_mm, K, plane, cam_ts, is_new_hand=is_new_hand, frame_idx=n)
        t5 = time.perf_counter()

        hf = out["hand"]
        tips_str = ""
        if hf:
            tips_str = ";".join(f"{hf['tips'][k]['name']}:{hf['tips'][k]['status']}" for k in f45.TIPS)
        frame_rows.append({
            "frame": n, "fnum": c.get_frame_number(), "cam_ts_ms": round(cam_ts, 3), "t_s": round(t_rel, 4),
            "align_ms": round((t1 - t0) * 1000.0, 2), "yolo_ms": round((t3 - t2) * 1000.0, 2),
            "wait_ms": round((t4 - t3) * 1000.0, 2), "hand_ms": round(hand_ms, 2),
            "f45_ms": round((t5 - t4) * 1000.0, 2), "proc_ms": round((t5 - t0) * 1000.0, 2),
            "hand_sent": int(send_hand), "hand_on": int(hf is not None), "hand_age": n - last_hand_fid if last_hand_fid >= 0 else -1,
            "target_cls": out["target_cls"] or "", "ref_ready": int(out["ref_ready"]),
            "obj_vis": int(out["obj_visible"]), "obj_lift_mm": "" if out["obj_lift_mm"] is None else out["obj_lift_mm"],
            "hand_depth_mm": "" if not hf or hf["hand_depth_mm"] is None else hf["hand_depth_mm"],
            "wrist_h_mm": "" if not hf or hf["wrist_h_mm"] is None else hf["wrist_h_mm"],
            "d3_mm": "" if not hf or hf["d3_mm"] is None else hf["d3_mm"],
            "idx_d3_mm": "" if not hf or hf["index_d3_mm"] is None else hf["index_d3_mm"],
            "pinch_mm": "" if not hf or hf["pinch_mm"] is None else hf["pinch_mm"],
            "contact": int(bool(hf and hf["contact"])), "both_out": int(bool(hf and hf["both_out"])),
            "hidden_hold": int(out["hidden_hold"]), "state": out["state"], "tips": tips_str,
        })
        n += 1

    pipe.stop()
    elapsed = time.perf_counter() - t_wall0 if t_wall0 else 0.0
    sm.finish(max(n - 1, 0), last_cam_ts)

    proc_arr = [r["proc_ms"] for r in frame_rows]
    hand_arr = [r["hand_ms"] for r in frame_rows if r["hand_sent"]]
    yolo_arr = [r["yolo_ms"] for r in frame_rows]
    f45_arr = [r["f45_ms"] for r in frame_rows]

    state_counts = {st: sum(1 for tr in sm.transitions if tr["to"] == st) for st in f45.STATES if st != "없음"}
    summary = {
        "scene": scene, "bag": bag_path, "target_cls": target_cls or (sm.selector.locked_cls or ""),
        "mode": args.mode, "hand_every": args.hand_every, "realtime": bool(args.realtime),
        "frames": n, "fps": round(n / elapsed, 2) if elapsed > 0 else 0.0,
        "proc_ms_med": round(float(np.median(proc_arr)), 2) if proc_arr else None,
        "proc_ms_p95": round(float(np.percentile(proc_arr, 95)), 2) if proc_arr else None,
        "yolo_ms_med": round(float(np.median(yolo_arr)), 2) if yolo_arr else None,
        "hand_ms_med": round(float(np.median(hand_arr)), 2) if hand_arr else None,
        "hand_ms_p95": round(float(np.percentile(hand_arr, 95)), 2) if hand_arr else None,
        "f45_ms_med": round(float(np.median(f45_arr)), 2) if f45_arr else None,
        "plane_inlier": round(float(plane["inlier_ratio"]), 3) if plane else None,
        "no_ref_frames": sm.no_ref_frames,
        "ref_frames": sm.ref["frames"] if sm.ref else None,
        "ref_z_mm": round(sm.ref["z"], 1) if sm.ref else None,
        "ref_thick_mm": round(sm.ref["thick"], 1) if sm.ref else None,
        "ref_h_mm": None if not sm.ref or not np.isfinite(sm.ref["h"]) else round(sm.ref["h"], 1),
        "hand_det_pct": round(100.0 * sum(r["hand_on"] for r in frame_rows) / max(n, 1), 1),
        "events": len(sm.events),
        "events_lifted": sum(1 for e in sm.events if e["lifted"]),
        "transitions": len(sm.transitions),
        "state_counts": state_counts,
        "reacquires": len(sm.selector.reacquire_logs),
        "other_cls_ignored_frames": other_det_frames,
    }
    if eye_holds:
        pe, pv = match_eye(sm.events, eye_holds)
        one = sum(len(x) == 1 and len(pv[x[0]]) == 1 for x in pe)
        summary.update({
            "eye_holds": len(eye_holds), "eye_matched_1to1": one,
            "eye_missed": sum(len(x) == 0 for x in pe),
            "eye_split": sum(len(x) > 1 for x in pe),
            "events_merged": sum(len(x) > 1 for x in pv),
            "events_extra": sum(len(x) == 0 for x in pv),
        })
    return summary, frame_rows, sm.transitions, sm.events, sm.selector.reacquire_logs


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    plane_global = json.load(open(args.plane, encoding="utf-8")) if args.plane else None

    from ultralytics import YOLO
    model = YOLO(args.model, task="detect")
    for _ in range(3):
        model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=args.imgsz, conf=args.conf, verbose=False)
    worker = f45.HandWorker(legacy_dir=os.path.join(HERE, ".mp_legacy"), complexity=args.complexity)

    eye_map = {}
    if args.eye:
        for r in f45.read_csv_skip_comments(args.eye):
            if r.get("kind") == "hold" and r.get("scene"):
                eye_map.setdefault(r["scene"], []).append((int(r["start"]), int(r["end"])))
            elif r.get("scene_name") and r.get("gt_contact_frame") and r.get("gt_release_frame"):
                eye_map.setdefault(r["scene_name"], []).append((int(r["gt_contact_frame"]), int(r["gt_release_frame"])))

    summaries = []
    txt_lines = [
        f"eval_f45.py | started {dt.datetime.now().isoformat(timespec='seconds')}",
        f"model={args.model} conf={args.conf} mode={args.mode} hand_every={args.hand_every} filters={args.filters} realtime={args.realtime}",
        f"plane={args.plane} f45.py={pos3d.file_sha1(f45.__file__)} thick={f45.OBJECT_THICK_MM} hand_worker={worker.info}",
        "",
    ]
    try:
        for sp in args.spec:
            bag, tcls = split_spec(sp)
            scene = os.path.splitext(os.path.basename(bag))[0]
            summ, frows, trans, evs, reacqs = eval_one(bag, tcls, model, worker, plane_global, args, eye_map.get(scene))
            summaries.append(summ)

            with open(os.path.join(args.out, f"{scene}_frames.csv"), "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(frows[0].keys()))
                w.writeheader()
                w.writerows(frows)
            with open(os.path.join(args.out, f"{scene}_transitions.csv"), "w", newline="", encoding="utf-8-sig") as f:
                cols = ["from", "to", "frame", "confirm_frame", "cam_ts_ms", "confirm_cam_ts_ms", "t_s", "why"]
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(trans)
            ev_rows = []
            for i, e in enumerate(evs):
                dur = round((e["end_cam_ts_ms"] - e["start_cam_ts_ms"]) / 1000.0, 2)
                ev_rows.append({
                    "idx": i + 1, "start_frame": e["start_frame"], "end_frame": e["end_frame"],
                    "start_cam_ts_ms": e["start_cam_ts_ms"], "end_cam_ts_ms": e["end_cam_ts_ms"],
                    "duration_s": dur, "states": "→".join(e["states"]), "lifted": int(e["lifted"]),
                    "max_lift_mm": round(e["max_lift_mm"], 1), "hidden_frames": e["hidden_frames"],
                    "why_end": e.get("why_end", ""),
                })
            with open(os.path.join(args.out, f"{scene}_events.csv"), "w", newline="", encoding="utf-8-sig") as f:
                cols = ["idx", "start_frame", "end_frame", "start_cam_ts_ms", "end_cam_ts_ms", "duration_s", "states", "lifted", "max_lift_mm", "hidden_frames", "why_end"]
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(ev_rows)

            txt_lines.append(f"=== {scene} (target={summ['target_cls']}, frames={summ['frames']}, fps={summ['fps']}, proc_med={summ['proc_ms_med']}ms) ===")
            txt_lines.append(f"  ref={summ['ref_frames']} z={summ['ref_z_mm']}mm thick={summ['ref_thick_mm']}mm h={summ['ref_h_mm']}mm | no_ref={summ['no_ref_frames']} | hand_det={summ['hand_det_pct']}% | other_ignored={summ['other_cls_ignored_frames']}")
            txt_lines.append(f"  events={summ['events']} (lifted={summ['events_lifted']}), transitions={summ['transitions']}, states={summ['state_counts']}, reacquires={summ['reacquires']}")
            if "eye_holds" in summ:
                txt_lines.append(f"  eye={summ['eye_holds']}: 1to1={summ['eye_matched_1to1']} missed={summ['eye_missed']} split={summ['eye_split']} merged={summ['events_merged']} extra={summ['events_extra']}")
            for er in ev_rows:
                txt_lines.append(f"    {er['idx']}. fr {er['start_frame']}~{er['end_frame']} ({er['duration_s']}s) [{er['states']}] lift={er['max_lift_mm']}mm hidden={er['hidden_frames']} end={er['why_end']}")
            if reacqs:
                txt_lines.append(f"  reacquire_logs: {reacqs}")
            txt_lines.append("")
            print("\n".join(txt_lines[-10:]), flush=True)
    finally:
        worker.close()

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        keys = []
        for s in summaries:
            keys += [k for k in s if k not in keys]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summaries)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(txt_lines) + "\n")


if __name__ == "__main__":
    main()

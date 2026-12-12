#!/usr/bin/env python3
"""사다리 D: 녹화를 재생해 F0 평면과 F3(잡을 지점·방향)을 판마다 낸다 (Jetson, 웹 화면과 같은 계산: A5의 필터 → 컬러 정렬 → YOLO → F2 영역 중앙값 → f023.grasp).

  python3 measure_f23.py --empty bags/20261208_d_empty/d_empty.db3 --takes bags/20261208_d_box/P*.db3 bags/20261208_d_tumbler_r2/d_tumbler_r2.db3 \
      --model ladderC/fp16/B1_s0_last.engine --out runs/f23_d [--truth truth_summary.csv]

D2 = f023.grasp (평면 위 점 전부 PCA), D3 = f023.grasp_d3 (윗면 점 + 가장 작은 사각형). 둘을 같은 프레임·같은 박스에서 같이 낸다.
출력: <out>/plane.json (d_empty 첫 1초), frames.csv (프레임·검출마다 한 줄), summary.csv (판마다: 가운데 30프레임의 axis_deg 중앙값·표준편차, 지점, 길쭉함, 검출 수, 정답과의 차이)
각도는 180° 주기라서 중앙값·표준편차는 "원형 평균을 기준으로 접은 차이(−90~90°)"에서 낸다. 정답과의 차이는 0~90°로 접는다.
프레임마다 박스는 신뢰도가 가장 높은 검출 하나를 쓴다 (--cls 로 클래스를 정하면 그 클래스만).
"""
import argparse, csv, json, os, sys, time, types

import numpy as np
import pyrealsense2 as rs

import f023
import pos3d

MID_N = 30


def fold(a):  # −90 ~ 90
    return (a + 90.0) % 180.0 - 90.0


def circ_stats(deg):
    deg = np.asarray(deg, float)
    m = np.degrees(np.angle(np.mean(np.exp(2j * np.radians(deg))))) / 2.0
    d = fold(deg - m)
    return float((m + np.median(d)) % 180.0), float(np.std(d)), float(np.max(d) - np.min(d))


def frames_of(path, calc):
    pipe, prof = pos3d.open_bag(path)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    align, filters = rs.align(rs.stream.color), pos3d.build_filters()
    while True:
        ok, fr = pipe.try_wait_for_frames(2000)
        if not ok:
            break
        fr = align.process(pos3d.apply_filters(filters, fr))
        d, c = fr.get_depth_frame(), fr.get_color_frame()
        if d and c:
            yield c, np.asanyarray(c.get_data()).copy(), np.asanyarray(d.get_data()).copy(), scale, i
    pipe.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--empty", required=True); ap.add_argument("--takes", nargs="+", required=True)
    ap.add_argument("--model", default="ladderC/fp16/B1_s0_last.engine"); ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--cls", default=None)
    ap.add_argument("--plane-seconds", type=float, default=1.0)
    ap.add_argument("--out", default="runs/f23_d"); ap.add_argument("--truth", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    calc = types.SimpleNamespace(**dict(pos3d.STEPS["A5"], roi_min_valid=0.10))
    import cv2
    from ultralytics import YOLO
    model = YOLO(a.model, task="detect")

    # F0: d_empty 첫 1초 (필터 → 정렬 깊이의 화소별 중앙값 → RANSAC)
    fr, t0, K = [], None, None
    for c, _, depth, scale, i in frames_of(a.empty, calc):
        t0 = c.get_timestamp() if t0 is None else t0
        if c.get_timestamp() - t0 > a.plane_seconds * 1000.0 - 1.0:
            break
        fr.append(depth); K = (i.fx, i.fy, i.ppx, i.ppy)
    plane = f023.plane_from_depth(f023.median_depth(fr) * (scale * 1000.0), K)
    plane.update({"bag": a.empty, "frames": len(fr), "K": list(K), "f023.py": pos3d.file_sha1(f023.__file__), "method": "Jetson: A5 필터 → rs.align → 화소별 중앙값 → f023.plane_from_depth"})
    json.dump(plane, open(os.path.join(a.out, "plane.json"), "w"), ensure_ascii=False, indent=1)
    print("plane", {k: plane[k] for k in ("n", "d", "rms_mm", "inlier_ratio", "frames")})

    truth = {}
    if a.truth:
        truth = {r["take"]: float(r["truth_deg"]) for r in csv.DictReader(open(a.truth, encoding="utf-8-sig"))}
    rows, summ = [], []
    for bag in a.takes:
        take = os.path.splitext(os.path.basename(bag))[0]
        per = []
        for k, (c, img, depth, scale, i) in enumerate(frames_of(bag, calc)):
            if c.get_profile().format() == rs.format.rgb8:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            K = (i.fx, i.fy, i.ppx, i.ppy)
            res = model.predict(img, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
            b = res.boxes; best = None
            for (x1, y1, x2, y2), cf, ci in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)) if len(b) else []:
                name = res.names[ci]
                if name == "person" or (a.cls and name != a.cls):
                    continue
                if best is None or cf > best[1]:
                    best = ((x1, y1, x2, y2), float(cf), name)
            row = {"take": take, "frame": k, "cam_ts_ms": round(c.get_timestamp(), 3), "n_det": len(b), "cls": None}
            if best:
                (x1, y1, x2, y2), cf, name = best
                h, w = depth.shape
                u, v = min(max(int(round((x1 + x2) / 2)), 0), w - 1), min(max(int(round((y1 + y2) / 2)), 0), h - 1)
                f = calc.roi_median / 100.0; hw, hh = (x2 - x1) * f / 2, (y2 - y1) * f / 2
                roi = (max(int(u - hw), 0), max(int(v - hh), 0), min(int(u + hw), w - 1), min(int(v + hh), h - 1))
                depth_m = depth.astype(np.float32) * scale
                z, ratio = pos3d.depth_at(depth_m, u, v, roi, calc)
                row.update({"cls": name, "conf": round(cf, 3), "x1": round(float(x1), 1), "y1": round(float(y1), 1), "x2": round(float(x2), 1), "y2": round(float(y2), 1),
                            "z_f2_mm": round(z * 1000.0, 1), "roi_valid": None if ratio is None else round(float(ratio), 3)})
                if z > 0:
                    dmm = depth_m * 1000.0
                    ta = time.perf_counter()
                    g = f023.grasp(dmm, (x1, y1, x2, y2), z * 1000.0, K, plane)
                    tb = time.perf_counter()
                    g3 = f023.grasp_d3(dmm, (x1, y1, x2, y2), z * 1000.0, K, plane)
                    tc = time.perf_counter()
                    row.update({"d2_ms": round((tb - ta) * 1000.0, 3), "d3_ms": round((tc - tb) * 1000.0, 3)})
                    if g3 and g3["axis_deg"] is not None:
                        row.update({"d3_axis_deg": round(g3["axis_deg"], 3), "d3_ratio": round(g3["elong"], 4), "d3_long_mm": round(g3["rect_long_mm"], 1),
                                    "d3_short_mm": round(g3["rect_short_mm"], 1), "d3_n_top": g3["n_top"]})
                    if g:
                        row.update({"n_box": g["n_box"], "n_band": g["n_band"], "n_used": g["n_used"]})
                        if g["axis_deg"] is not None:
                            row.update({"axis_deg": round(g["axis_deg"], 3), "grip_deg": round(g["grip_deg"], 3), "elong": round(g["elong"], 4), "height_mm": round(g["height_mm"], 2),
                                        "pt_x": round(g["pt"][0], 2), "pt_y": round(g["pt"][1], 2), "pt_z": round(g["pt"][2], 2)})
            per.append(row)
        rows += per
        n = len(per); lo = max(n // 2 - MID_N // 2, 0); mid = per[lo:lo + MID_N]
        ok = [r for r in mid if r.get("axis_deg") is not None]
        s = {"take": take, "frames": n, "mid_from": lo, "mid_n": len(mid), "mid_detected": sum(1 for r in mid if r["cls"]), "mid_with_axis": len(ok),
             "cls": ",".join(sorted({r["cls"] for r in mid if r["cls"]}))}
        if ok:
            med, sd, rng = circ_stats([r["axis_deg"] for r in ok])
            s.update({"f3_axis_deg": round(med, 2), "f3_axis_std_deg": round(sd, 3), "f3_axis_range_deg": round(rng, 2), "f3_grip_deg": round((med + 90.0) % 180.0, 2),
                      "elong_median": round(float(np.median([r["elong"] for r in ok])), 3), "height_mm_median": round(float(np.median([r["height_mm"] for r in ok])), 1),
                      "pt_std_mm": round(float(np.linalg.norm(np.std([[r["pt_x"], r["pt_y"], r["pt_z"]] for r in ok], axis=0))), 2),
                      "n_used_median": int(np.median([r["n_used"] for r in ok]))})
            s["d2_ms_median"] = round(float(np.median([r["d2_ms"] for r in ok])), 3)
            if take in truth:
                s.update({"truth_deg": truth[take], "err_axis_deg": round(abs(fold(med - truth[take])), 2), "signed_err_deg": round(float(fold(med - truth[take])), 2)})
        ok3 = [r for r in mid if r.get("d3_axis_deg") is not None]
        s["mid_with_d3"] = len(ok3)
        if ok3:
            med3, sd3, rng3 = circ_stats([r["d3_axis_deg"] for r in ok3])
            s.update({"d3_axis_deg": round(med3, 2), "d3_axis_std_deg": round(sd3, 3), "d3_axis_range_deg": round(rng3, 2),
                      "d3_ratio_median": round(float(np.median([r["d3_ratio"] for r in ok3])), 3), "d3_long_mm_median": round(float(np.median([r["d3_long_mm"] for r in ok3])), 1),
                      "d3_short_mm_median": round(float(np.median([r["d3_short_mm"] for r in ok3])), 1), "d3_ms_median": round(float(np.median([r["d3_ms"] for r in ok3])), 3)})
            if take in truth:
                s.update({"d3_err_deg": round(abs(fold(med3 - truth[take])), 2), "d3_signed_err_deg": round(float(fold(med3 - truth[take])), 2)})
        summ.append(s); print(s)
    for name, data in (("frames.csv", rows), ("summary.csv", summ)):
        cols = []
        for r in data:
            cols += [k for k in r if k not in cols]
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(data)
    for lab, ke, ks in (("D2", "err_axis_deg", "f3_axis_std_deg"), ("D3", "d3_err_deg", "d3_axis_std_deg")):
        e = [s[ke] for s in summ if ke in s]
        if e:
            sd = [s[ks] for s in summ if ke in s]
            print(f"{lab}: 정답 있는 판 {len(e)}개: 오차 평균 {np.mean(e):.2f}°, 중앙값 {np.median(e):.2f}°, 최대 {max(e):.2f}° / 흔들림(표준편차) 중앙값 {np.median(sd):.3f}°")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""사다리 D 각도 정답 만들기 (PC). 각도기 없이 사람(검증봇)이 상자 윗면 네 꼭짓점을 찍어 정답 각도를 낸다.
기준: 01 기획/개선 사다리.md 사다리 D "12-08 고침". F3 결과를 보기 전에 표시한다. 이 도구는 F3 값을 읽지도 보여 주지도 않는다.

1) 표시할 그림과 평면 꺼내기 (pyrealsense2가 있는 venv 파이썬으로):
   python mark_angle.py frames  <d_box 폴더> <out 폴더>          판마다 가운데(첫 프레임 + 2.5초에 가장 가까운) 컬러 1장 → <out>/P01.png …, frames.csv, K.json
   python mark_angle.py plane   <d_empty.db3> <out 폴더>          첫 1초 정렬 깊이 중앙값 → RANSAC 평면 → <out>/plane.json (f023.py, 웹 화면 "평면 잡기"와 같은 계산)
2) 표시 (네 꼭짓점, 순서 무관):
   python mark_angle.py mark <out 폴더> P01 --pass 1 --points "u,v;u,v;u,v;u,v"      좌표를 직접 줌 (봇)
   python mark_angle.py mark <out 폴더> P01 --pass 1 --points "u,v;u,v"              길쭉한 물체(마우스): 앞 끝 가운데, 뒤 끝 가운데 두 점. angle 의 --height-mm 에는 물체 높이의 절반을 준다
   python mark_angle.py mark <out 폴더> P01 --pass 1                                    창을 띄워 클릭 네 번 (사람. r = 다시, Enter = 저장, q = 그만)
   → <out>/marks.csv 에 한 줄씩 덧붙는다 (판, 몇 번째 표시, 네 점, 표시한 때, 표시한 이)
3) 각도 내기:
   python mark_angle.py angle <out 폴더> --height-mm <자로 잰 상자 높이>
   → <out>/truth_angles.csv (표시마다 각도), truth_summary.csv (판마다 평균, 두 번 차이), 화면에 흔들림 중앙값·최대·p95와 가장 큰 빈 곳

각도 정의 (f023.py의 F3 axis_deg와 같은 기준): 찍은 점의 카메라 광선을 "F0 평면을 상자 높이만큼 올린 평면"과 만나게 해 3D로 올리고,
평면 안 기준축 ex(카메라 X축을 평면에 눌러 놓은 방향), ey = n × ex 로 좌표를 잡는다. 네 점을 둘레 순서로 세워 마주 보는 변 두 쌍 가운데
긴 쌍의 방향을 평균한 것이 정답 (0 이상 180 미만). 차이는 0~90으로 접는다. 꼭짓점 깊이는 쓰지 않는다.
"""
import argparse, csv, datetime as dt, glob, json, os, sys

import numpy as np

import f023


def play(path):
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device_from_file(path, repeat_playback=False)
    prof = pipe.start(cfg)
    pb = prof.get_device().as_playback(); pb.set_real_time(False)
    i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    return rs, pipe, (i.fx, i.fy, i.ppx, i.ppy), scale


def cmd_frames(a):
    import cv2
    os.makedirs(a.out, exist_ok=True)
    rows, K = [], None
    for bag in sorted(glob.glob(os.path.join(a.folder, "*.db3"))):
        take = os.path.splitext(os.path.basename(bag))[0]
        rs, pipe, K, _ = play(bag)
        fr = []
        while True:
            ok, fs = pipe.try_wait_for_frames(2000)
            if not ok:
                break
            c = fs.get_color_frame()
            if c:
                fr.append((c.get_timestamp(), c.get_frame_number(), np.asanyarray(c.get_data()).copy()))
        pipe.stop()
        ts = np.array([f[0] for f in fr])
        k = int(np.argmin(np.abs(ts - (ts[0] + a.at_s * 1000.0))))
        cv2.imencode(".png", fr[k][2])[1].tofile(os.path.join(a.out, take + ".png"))
        rows.append({"take": take, "bag": bag.replace("\\", "/"), "frames": len(fr), "index": k, "frame_number": fr[k][1],
                     "cam_ts_ms": round(fr[k][0], 3), "t_from_first_s": round((fr[k][0] - ts[0]) / 1000.0, 3)})
        print(rows[-1])
    with open(os.path.join(a.out, "frames.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump({"K": list(K), "note": "컬러 내부 파라미터 fx, fy, cx, cy (녹화 파일에서 읽음)"}, open(os.path.join(a.out, "K.json"), "w", encoding="utf-8"), ensure_ascii=False)


def cmd_plane(a):
    os.makedirs(a.out, exist_ok=True)
    rs, pipe, K, scale = play(a.bag)
    align = rs.align(rs.stream.color)
    frames, t0 = [], None
    while True:
        ok, fs = pipe.try_wait_for_frames(2000)
        if not ok:
            break
        fs = align.process(fs)
        d, c = fs.get_depth_frame(), fs.get_color_frame()
        if not d or not c:
            continue
        t0 = c.get_timestamp() if t0 is None else t0
        if c.get_timestamp() - t0 > a.seconds * 1000.0 - 1.0 and frames:
            break
        frames.append(np.asanyarray(d.get_data()).copy())
    pipe.stop()
    pl = f023.plane_from_depth(f023.median_depth(frames) * (scale * 1000.0), K)
    if pl is None:
        sys.exit("평면을 못 잡았습니다")
    pl.update({"bag": a.bag.replace("\\", "/"), "frames": len(frames), "seconds": a.seconds, "K": list(K),
               "method": "PC rs.align 정렬 깊이, 화소별 중앙값 → f023.plane_from_depth", "at": dt.datetime.now().isoformat(timespec="seconds")})
    json.dump(pl, open(os.path.join(a.out, "plane.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(pl, ensure_ascii=False))


def click4(png):
    import cv2
    img = cv2.imdecode(np.fromfile(png, np.uint8), cv2.IMREAD_COLOR)
    Z, pts = 2, []
    def on(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / Z, y / Z))
    cv2.namedWindow("mark"); cv2.setMouseCallback("mark", on)
    while True:
        vis = cv2.resize(img, None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
        for k, (u, v) in enumerate(pts):
            cv2.drawMarker(vis, (int(u * Z), int(v * Z)), (0, 255, 255), cv2.MARKER_CROSS, 14, 1)
        cv2.putText(vis, f"{os.path.basename(png)}: click 4 top corners ({len(pts)}/4)  r=redo Enter=save q=quit", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("mark", vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("r"):
            pts.clear()
        elif k == ord("q"):
            cv2.destroyAllWindows(); return None
        elif k in (13, 10) and len(pts) == 4:
            cv2.destroyAllWindows(); return pts


def cmd_mark(a):
    if a.points:
        pts = [tuple(float(x) for x in p.split(",")) for p in a.points.split(";")]
        if len(pts) not in (2, 4):
            sys.exit("점은 네 개(상자 윗면 꼭짓점) 또는 두 개(길쭉한 물체의 앞 끝 가운데·뒤 끝 가운데)여야 합니다")
    else:
        pts = click4(os.path.join(a.out, a.take + ".png"))
        if pts is None:
            return
    p = os.path.join(a.out, "marks.csv")
    new = not os.path.exists(p)
    with open(p, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["take", "pass", "u1", "v1", "u2", "v2", "u3", "v3", "u4", "v4", "at", "by"])
        w.writerow([a.take, a.npass] + ([round(x, 2) for q in pts for x in q] + [""] * 4)[:8] + [dt.datetime.now().isoformat(timespec="seconds"), a.by])
    print("저장:", a.take, a.npass, pts)


def angle_of(pts, K, plane, height_mm):
    n, d = np.asarray(plane["n"], float), float(plane["d"])
    fx, fy, cx, cy = K
    P = []
    for u, v in pts:
        r = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        P.append(r * ((height_mm - d) / float(n @ r)))  # n·p + d = height
    P = np.array(P)
    ex, ey = f023.plane_axes(n)
    Q = np.stack([P @ ex, P @ ey], axis=-1)
    if len(Q) == 2:  # 두 점: 앞 끝 가운데 → 뒤 끝 가운데를 잇는 선의 방향 (height_mm = 물체 높이의 절반을 준다)
        e = Q[1] - Q[0]
        return {"angle_deg": float(np.degrees(np.arctan2(e[1], e[0])) % 180.0), "long_mm": float(np.linalg.norm(e)), "short_mm": float("nan"), "long_edges_diff_deg": 0.0}
    c = Q.mean(axis=0)
    Q = Q[np.argsort(np.arctan2(Q[:, 1] - c[1], Q[:, 0] - c[0]))]
    E = np.roll(Q, -1, axis=0) - Q
    L = np.linalg.norm(E, axis=1)
    pair = (0, 2) if L[0] + L[2] >= L[1] + L[3] else (1, 3)
    th = [np.degrees(np.arctan2(E[k][1], E[k][0])) % 180.0 for k in pair]
    z = np.mean([np.exp(2j * np.radians(t)) for t in th])
    ang = float(np.degrees(np.angle(z)) / 2.0 % 180.0)
    other = (1, 3) if pair == (0, 2) else (0, 2)
    return {"angle_deg": ang, "long_mm": float(np.mean(L[list(pair)])), "short_mm": float(np.mean(L[list(other)])),
            "long_edges_diff_deg": float(abs(f023.ang_diff180(th[0], th[1])))}


def cmd_angle(a):
    plane = json.load(open(a.plane or os.path.join(a.out, "plane.json"), encoding="utf-8"))
    K = json.load(open(os.path.join(a.out, "K.json"), encoding="utf-8"))["K"]
    rows = []
    for r in csv.DictReader(open(os.path.join(a.out, "marks.csv"), encoding="utf-8-sig")):
        pts = [(float(r[f"u{k}"]), float(r[f"v{k}"])) for k in range(1, 5) if r[f"u{k}"] not in ("", None)]
        rows.append({"take": r["take"], "pass": int(r["pass"]), **{k: round(v, 2) for k, v in angle_of(pts, K, plane, a.height_mm).items()}, "by": r["by"]})
    with open(os.path.join(a.out, "truth_angles.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ, diffs = [], []
    for take in sorted({r["take"] for r in rows}):
        A = [r["angle_deg"] for r in rows if r["take"] == take]
        z = np.mean([np.exp(2j * np.radians(t)) for t in A])
        mean = float(np.degrees(np.angle(z)) / 2.0 % 180.0)
        spread = max(abs(f023.ang_diff180(x, y)) for x in A for y in A)
        if len(A) > 1:
            diffs.append(spread)
        summ.append({"take": take, "marks": len(A), "truth_deg": round(mean, 2), "max_diff_between_marks_deg": round(spread, 2),
                     "needs_third_mark": int(len(A) == 2 and spread > 3.0)})
    with open(os.path.join(a.out, "truth_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    for s in summ:
        print(s)
    if diffs:
        print(f"표시 흔들림 (판마다 표시 사이 가장 큰 차이): 중앙값 {np.median(diffs):.2f}°, 최대 {max(diffs):.2f}°, p95 {np.percentile(diffs, 95):.2f}° (기준 p95 ≤ 3°)")
    T = sorted(s["truth_deg"] for s in summ)
    gaps = [T[k + 1] - T[k] for k in range(len(T) - 1)] + [T[0] + 180.0 - T[-1]]
    print(f"정답 {len(T)}개 사이 가장 큰 빈 곳: {max(gaps):.1f}° (기준 ≤ 40°)")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("frames"); p.add_argument("folder"); p.add_argument("out"); p.add_argument("--at-s", type=float, default=2.5); p.set_defaults(fn=cmd_frames)
    p = sp.add_parser("plane"); p.add_argument("bag"); p.add_argument("out"); p.add_argument("--seconds", type=float, default=1.0); p.set_defaults(fn=cmd_plane)
    p = sp.add_parser("mark"); p.add_argument("out"); p.add_argument("take"); p.add_argument("--pass", dest="npass", type=int, required=True)
    p.add_argument("--points"); p.add_argument("--by", default="검증봇"); p.set_defaults(fn=cmd_mark)
    p = sp.add_parser("angle"); p.add_argument("out"); p.add_argument("--height-mm", type=float, required=True); p.add_argument("--plane"); p.set_defaults(fn=cmd_angle)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

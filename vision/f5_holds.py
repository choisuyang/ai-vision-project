#!/usr/bin/env python3
"""잡기 녹화에서 F5 "쥠 사건" 수를 센다 (PC, numpy + cv2). 기획서 F5의 "손이 안 잡힐 때" 규칙(손 숨음 쥠)을 고정된 값 그대로 쓴다.

  python f5_holds.py <grasp_pair 실행 폴더(frames.csv)> <dump_frames 폴더(depth/, meta.json)> <결과 폴더> [--eye 눈 표시.csv] [--rest-frames 시작 끝]
  --rest-frames: 진단용. 쉴 때 기준을 [시작, 끝) 프레임 가운데 박스가 잡히고 손이 없거나 그 프레임 박스에서 8cm 넘게 떨어진 프레임으로 다시 잡아 한 번 더 센다.
                 결과는 "진단" 줄로 따로 나오고 본 결과(손 숨음 쥠 규칙, 규칙 없음)는 그대로다.

이것은 F5 상태 기계 전체가 아니다 (전체는 12-10). 접촉·잡기·들기를 "쥠" 하나로 묶고, 쥠이 몇 번 시작되고 끝나는지만 센다.
입력: grasp_pair.py frames.csv (손 21점 lms, COCO 물체 박스, 프레임 번호) + 같은 프레임 번호의 정렬 깊이 PNG.

기획서에서 고정된 값 (새 grasp_tumbler를 찍기 전에 고정, 여기서 바꾸지 않음)
  NEAR_MM 50    손이 사라질 때 마지막 손(검지 끝 또는 손목)이 물체 박스 안 또는 5cm 안이면 "손 숨음 쥠"
  HIDE_S 2.0    손 숨음 쥠 유지 최대 시간. 물체가 움직이면 다시 센다
  MOVE_MM 10    물체가 움직였다 = F2 위치가 1cm 넘게 바뀜
  STILL_S 1.0   물체가 이만큼 가만히 있고 박스가 다 보이고 높이 +1.5cm 이하면 놓기
  FAR_MM 80     손이 다시 잡혔는데 물체에서 8cm 넘게 떨어지면 놓기
  LOW_MM 15     물체 높이 작업대 +1.5cm 이하 (든 채 멈춘 것과 구분)
  DEB_S 0.15    새 상태 조건이 150ms 유지돼야 바꿈. 없음 = 손 안 보임 0.5초 (GONE_S)
기획서에 숫자가 없어서 내가 정한 것 (결과를 보기 전에 정함, 2026-12-07)
  손-물체 거리 = 손 점(검지 끝 8, 손목 0)에서 물체 박스까지의 화면 거리를 물체 깊이로 mm로 바꾼 값 (박스 안이면 0). 3D 거리가 아니다.
  물체 박스 = COCO yolo11n의 가장 높은 점수 검출 (우리 모델 B1은 아직 없음). 쉴 때 박스 = 손이 처음 다가오기 전 0.5초의 중앙값.
  박스가 "다 보임" = 넓이가 쉴 때 넓이의 85% 이상 (FULL_FRAC). 그보다 작거나 검출이 없으면 "가려짐/빠짐".
  물체 높이 = 박스 안쪽 30% 영역 점들의 작업대 평면 위 높이 중앙값. 올라간 양 = 지금 높이 − 쉴 때 높이. "+1.5cm 이하" = 올라간 양 <= 15mm.
  작업대 평면 = 첫 프레임에서 물체 박스를 빼고 RANSAC (F0는 시작할 때 한 번).
  F2 위치 = 박스 중심 화면 좌표와 박스 안쪽 30% 깊이 중앙값을 3D로 바꾼 점.
  쥠 시작 = 손 점이 물체에서 5cm 안인 프레임이 DEB_S 이어짐 (손이 잡힌 프레임만 셈).
  비교용 "규칙 없음" = 손 숨음 쥠을 안 쓰고, 손이 0.5초 안 보이면 쥠을 끝냄 (기획서 표의 "없음" 조건만).
수정 1회차 (2026-12-07, 비평 P1. 값은 그대로)
  쉴 때 기준 대체 경로: 손이 0번 프레임부터 잡히면 "손이 처음 잡히기 전"이 없어서 박스가 있는 처음 8프레임을 쓴다. 이 경로를 타면 로그에 쓴 프레임과
    그때 손 상태를 남긴다 (242ae11dab은 말없이 탔고, 2판에서는 손이 텀블러에 닿은 13~20번을 썼다).
  미래 박스 안 씀: 박스가 처음 잡히기 전 프레임은 손-물체 거리를 재지 않는다 (242ae11dab은 쉴 때 구간의 마지막 박스로 쟀다).
  손이 0번 프레임부터 잡힐 때 242ae11dab은 0번 프레임 하나(박스가 있으면)를 "손 전 프레임"으로 썼다 (1판). 이제는 대체 경로로 가서 로그에 남는다.
  눈 표시와 시각 차이(초)와 0.3초 안인지를 같이 적는다.
  --obj-classes (진단용): 물체 박스를 이 COCO 클래스일 때만 쓴다 (다른 클래스 박스는 박스 없음으로 봄). 안 주면 242ae11dab처럼 클래스를 가리지 않는다.
    2판에서는 텀블러를 놓친 프레임에 뒤쪽 다른 물건(mouse로 검출, 깊이 약 1.5m)이 물체 박스로 들어온 프레임이 63개 있었다.
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

NEAR_MM, HIDE_S, MOVE_MM, STILL_S, FAR_MM, LOW_MM, DEB_S, GONE_S = 50.0, 2.0, 10.0, 1.0, 80.0, 15.0, 0.15, 0.5
FULL_FRAC, INNER = 0.85, 0.30
REST_S = 0.5  # 쉴 때 기준 구간 (접근 직전 0.5초). 12-08까지는 8프레임 고정 (15fps에서 0.5초를 올림한 수)
LIFT_MM = 30.0  # 들기 = 물체(또는 손목) 높이 3cm 이상 상승 (기획서 표). 여기서는 물체 높이로만 본다


def fnum(v):
    return float(v) if v not in ("", None) else np.nan


def fit_plane(P, rng, iters=300, thr=5.0):
    best, best_n = None, -1
    for _ in range(iters):
        p0, p1, p2 = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        L = np.linalg.norm(n)
        if L < 1e-6:
            continue
        n = n / L
        d = -float(n @ p0)
        c = int((np.abs(P @ n + d) < thr).sum())
        if c > best_n:
            best, best_n = (n, d), c
    n, d = best
    inl = P[np.abs(P @ n + d) < thr]
    c = inl.mean(axis=0)
    n = np.linalg.svd(inl - c, full_matrices=False)[2][-1]
    d = -float(n @ c)
    if d < 0:
        n, d = -n, -d
    return n, d, len(inl) / len(P)


def load(run_dir, dump_dir):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "frames.csv"), encoding="utf-8-sig")))
    meta = json.load(open(os.path.join(dump_dir, "meta.json"), encoding="utf-8"))
    return rows, meta["color_intrinsics"], float(meta["depth_scale"]) * 1000.0


def depth_of(dump_dir, frame, k):
    p = os.path.join(dump_dir, "depth", f"f{frame:05d}.png")
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) * k


def features(rows, intr, k, dump_dir, classes=None):
    """프레임마다: t, 손 있음, 손-물체 거리 mm, 박스, 넓이 비, F2 위치, 물체 높이."""
    fx, fy, cx, cy = intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    z0 = depth_of(dump_dir, int(rows[0]["frame"]), k)
    H, W = z0.shape
    keep = z0 > 0
    if rows[0]["x1"] != "":
        x1, y1, x2, y2 = (int(fnum(rows[0][c])) for c in ("x1", "y1", "x2", "y2"))
        keep[max(0, y1 - 15):y2 + 15, max(0, x1 - 15):x2 + 15] = False
    vs, us = np.nonzero(keep[::4, ::4])
    vs, us = vs * 4, us * 4
    zz = z0[vs, us]
    P = np.stack([(us - cx) * zz / fx, (vs - cy) * zz / fy, zz], axis=-1)
    plane = fit_plane(P, np.random.default_rng(0))
    out = []
    t0 = fnum(rows[0]["cam_ts_ms"])
    for r in rows:
        if classes and r["x1"] != "" and r.get("det_cls", "") not in classes:
            r = {**r, "x1": ""}  # 다른 클래스 박스는 박스 없음으로 (진단용)
        f = {"frame": int(r["frame"]), "t": (fnum(r["cam_ts_ms"]) - t0) / 1000.0, "hand": r["hand"] == "1", "box": None,
             "area": np.nan, "pos": None, "h": np.nan, "z": np.nan, "dist": np.nan}
        if r["x1"] != "":
            b = [fnum(r[c]) for c in ("x1", "y1", "x2", "y2")]
            f["box"], f["area"] = b, (b[2] - b[0]) * (b[3] - b[1])
            z = depth_of(dump_dir, f["frame"], k)
            mx, my = (b[2] - b[0]) * (1 - INNER) / 2, (b[3] - b[1]) * (1 - INNER) / 2
            a1, b1, a2, b2 = int(b[0] + mx), int(b[1] + my), int(b[2] - mx) + 1, int(b[3] - my) + 1
            sub = z[b1:b2, a1:a2]
            ok = sub > 0
            if ok.sum() >= 5:
                vv, uu = np.nonzero(ok)
                zs = sub[vv, uu]
                Pm = np.stack([(uu + a1 - cx) * zs / fx, (vv + b1 - cy) * zs / fy, zs], axis=-1)
                f["h"] = float(np.median(Pm @ plane[0] + plane[1]))
                f["z"] = float(np.median(zs))
                uc, vc = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                f["pos"] = np.array([(uc - cx) * f["z"] / fx, (vc - cy) * f["z"] / fy, f["z"]])
        if f["hand"] and r.get("lms"):
            f["lms"] = [tuple(int(v) for v in p.split(",")) for p in r["lms"].split(";")]
        out.append(f)
    return out, plane, (H, W)


def hand_dist(f, b, z, fx):
    ds = []
    for i in (8, 0):
        u, v = f["lms"][i]
        dx, dy = max(b[0] - u, 0, u - b[2]), max(b[1] - v, 0, v - b[3])
        ds.append(float(np.hypot(dx, dy)) * z / fx)
    return min(ds)


def run_events(F, intr, use_rule=True, rest_frames=None):
    """쥠 사건 목록. 각 사건 = dict(start, end(프레임, 끝 다음), why_end, max_lift, hidden_frames)."""
    fx = intr["fx"]
    # 쉴 때 값: 손이 처음 잡히기 전 프레임 (최대 REST_S초. 프레임 수 = REST_S × fps 올림: 15fps 8, 30fps 15)
    dts = np.diff([f["t"] for f in F])
    dt = float(np.median(dts)) if len(dts) else 1 / 15
    nrest = int(np.ceil(REST_S / dt - 1e-6))
    first_hand = next((i for i, f in enumerate(F) if f["hand"]), len(F))
    own = lambda f: hand_dist(f, f["box"], f["z"], fx) if f["hand"] and f.get("lms") and np.isfinite(f["z"]) else np.nan
    if rest_frames:
        rest = [f for f in F if rest_frames[0] <= f["frame"] < rest_frames[1] and f["box"] is not None and (not f["hand"] or own(f) > FAR_MM)]
        rest_src = f"지정 (진단): 프레임 {rest_frames[0]}~{rest_frames[1]} 가운데 박스가 있고 손이 없거나 8cm 넘게 떨어진 {len(rest)}프레임"
    else:
        rest = [f for f in F[max(0, first_hand - nrest):first_hand] if f["box"] is not None]
        rest_src = f"손이 처음 잡히기 전 프레임 {rest[0]['frame']}~{rest[-1]['frame']} ({len(rest)}개)" if rest else ""
        if not rest:
            rest = [f for f in F if f["box"] is not None][:nrest]
            hd = [own(f) for f in rest if f["hand"]]
            rest_src = (f"대체 경로: 손이 {first_hand}번 프레임부터 잡혀 박스가 있는 처음 {nrest}프레임 {rest[0]['frame']}~{rest[-1]['frame']}을 씀. "
                        f"그 가운데 손 잡힌 프레임 {len(hd)}개" + (f", 그 프레임 박스까지 손 거리 {np.nanmin(hd):.0f}~{np.nanmax(hd):.0f}mm" if hd else "")
                        + (" → 손이 5cm 안이라 쉴 때가 아닐 수 있음" if hd and np.nanmin(hd) <= NEAR_MM else ""))
    rest_area = float(np.median([f["area"] for f in rest]))
    rest_h = float(np.nanmedian([f["h"] for f in rest]))
    track = None  # 마지막으로 본 물체 (추적 유지). 박스가 처음 잡히기 전에는 없음 (미래 박스 안 씀)
    no_track_hand = 0
    events, cur = [], None
    near_since = far_since = lost_since = None
    hide = None  # 손 숨음 쥠: dict(t0, ref_pos, ref_vis, still_since)
    last_hand = None  # 마지막 손: dict(t, dist)
    for f in F:
        t = f["t"]
        vis = f["box"] is not None and f["area"] >= FULL_FRAC * rest_area
        lift = f["h"] - rest_h if np.isfinite(f["h"]) else np.nan
        f["lift"], f["vis"], f["dist"] = lift, vis, np.nan
        # 손-물체 거리 (화면 거리 → mm). 물체는 지금 박스, 없으면 마지막 박스
        if f["box"] is not None and (cur is None or vis):
            zz = f["z"] if np.isfinite(f["z"]) else (track["z"] if track else np.nan)
            if np.isfinite(zz):
                track = {"box": f["box"], "z": zz}
        if f["hand"] and track is None:
            no_track_hand += 1
        if f["hand"] and track is not None:
            f["dist"] = hand_dist(f, track["box"], track["z"], fx)
            last_hand = {"t": t, "dist": f["dist"]}
        f["state"] = "hold" if cur else "none"
        if cur is None:
            if f["hand"] and f["dist"] <= NEAR_MM:
                near_since = t if near_since is None else near_since
                if t - near_since >= DEB_S - 1e-6:
                    cur = {"start": f["frame"], "t0": near_since, "max_lift": 0.0, "hidden": 0, "lifted": False}
                    far_since = lost_since = hide = None
            elif f["hand"]:
                near_since = None
            continue
        # ---- 쥠 중 ----
        if np.isfinite(lift):
            cur["max_lift"] = max(cur["max_lift"], lift)
            cur["lifted"] = cur["lifted"] or lift >= LIFT_MM
        end = None
        if f["hand"]:
            hide = lost_since = None
            if not np.isfinite(f["dist"]):
                far_since = None
            elif f["dist"] > FAR_MM:
                far_since = t if far_since is None else far_since
                if t - far_since >= DEB_S - 1e-6:
                    end = "손이 8cm 넘게 떨어짐"
            else:
                far_since = None
        else:
            far_since = None
            cur["hidden"] += 1
            if not use_rule:
                lost_since = t if lost_since is None else lost_since
                if t - lost_since >= GONE_S - 1e-6:
                    end = "손 안 보임 0.5초 (규칙 없음)"
            elif hide is None:
                if last_hand is not None and last_hand["dist"] <= NEAR_MM:
                    hide = {"t0": t, "ref_pos": f["pos"], "ref_vis": vis, "still": t}
                else:
                    lost_since = t if lost_since is None else lost_since
                    if t - lost_since >= GONE_S - 1e-6:
                        end = "손이 물체에서 먼 채 사라짐 0.5초"
            if use_rule and hide is not None and end is None:
                moved = False
                if vis != hide["ref_vis"]:
                    moved = True
                elif f["pos"] is not None and hide["ref_pos"] is not None and float(np.linalg.norm(f["pos"] - hide["ref_pos"])) > MOVE_MM:
                    moved = True
                elif (f["pos"] is None) != (hide["ref_pos"] is None):
                    moved = True
                if moved:
                    hide = {"t0": t, "ref_pos": f["pos"], "ref_vis": vis, "still": t}
                low = np.isfinite(lift) and lift <= LOW_MM
                if f["box"] is None and t - hide["t0"] >= HIDE_S - 1e-6:
                    end = "손과 물체가 2.0초 안 보임 → 없음"
                elif vis and low and t - hide["still"] >= STILL_S - 1e-6:
                    end = "물체가 1.0초 가만히 + 다 보임 + 낮음 → 놓기"
                elif low and t - hide["t0"] >= HIDE_S - 1e-6:
                    end = "2.0초 변화 없음 + 낮음 → 놓기"
        if end:
            cur.update(end=f["frame"], why_end=end)
            events.append(cur)
            cur, near_since = None, None
    if cur:
        cur.update(end=F[-1]["frame"] + 1, why_end="녹화 끝")
        events.append(cur)
    return events, {"rest_area": rest_area, "rest_h": rest_h, "first_hand": first_hand, "rest_src": rest_src, "no_track_hand": no_track_hand,
                    "vis_pct": 100.0 * sum(bool(f["vis"]) for f in F) / len(F)}


def match(events, eye_holds):
    """눈 표시 쥠 구간마다 겹치는 사건 수, 사건마다 겹치는 눈 구간 수."""
    ov = lambda a, b: max(0, min(a[1], b[1]) - max(a[0], b[0]))
    per_eye = [[i for i, e in enumerate(events) if ov((e["start"], e["end"]), h) > 0] for h in eye_holds]
    per_ev = [[j for j, h in enumerate(eye_holds) if ov((e["start"], e["end"]), h) > 0] for e in events]
    return per_eye, per_ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("dump_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--eye", help="눈 표시 csv (scene,kind,start,end). kind = present/hold, 끝은 그 프레임 앞까지")
    ap.add_argument("--scene")
    ap.add_argument("--obj-classes", nargs="+", help="진단용: 물체 박스로 쓸 COCO 클래스 이름 (예: cup bottle)")
    ap.add_argument("--rest-frames", type=int, nargs=2, metavar=("A", "B"), help="진단용: 쉴 때 기준을 이 구간 [A, B)에서 다시 잡아 한 번 더 센다")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out_dir, exist_ok=True)
    rows, intr, k = load(a.run_dir, a.dump_dir)
    scene = a.scene or os.path.basename(os.path.normpath(a.dump_dir))
    F, plane, _ = features(rows, intr, k, a.dump_dir, a.obj_classes)
    eye = []
    if a.eye:
        eye = [(int(r["start"]), int(r["end"])) for r in csv.DictReader(open(a.eye, encoding="utf-8-sig")) if r["scene"] == scene and r["kind"] == "hold"]
    lines = [f"{scene}: 프레임 {len(F)}, 평면 안쪽 비율 {plane[2]:.3f}, 실행 {os.path.basename(os.path.normpath(a.run_dir))}"
             + (f", 물체 박스 클래스 {a.obj_classes}만 (진단)" if a.obj_classes else "")]
    if plane[2] < 0.5:
        lines.append(f"  주의: 평면 안쪽 비율 {plane[2]:.3f} < 0.5 (3-c에서는 평면 못 찾음으로 버리는 값). 높이 조건(+1.5cm, 들기 +3cm)이 이 평면에 기댄다")
    summ = []
    tmap = {f["frame"]: f["t"] for f in F}
    frame_dt = float(np.median(np.diff([f["t"] for f in F]))) if len(F) > 1 else 1 / 15  # 12-08까지는 1/15 고정
    tmap[F[-1]["frame"] + 1] = F[-1]["t"] + frame_dt
    runs = [("손 숨음 쥠 규칙", True, None, ""), ("규칙 없음 (비교)", False, None, "")]
    if a.rest_frames:
        runs.append((f"진단: 쉴 때 기준 다시 잡음, 손 숨음 쥠 규칙 (결과표에 안 씀)", True, tuple(a.rest_frames), "_diag"))
    for name, rule, rf, suf in runs:
        ev, info = run_events(F, intr, rule, rf)
        if rule:
            Fr = [dict(frame=f["frame"], t=round(f["t"], 3), hand=int(f["hand"]), dist_mm="" if not np.isfinite(f["dist"]) else round(f["dist"], 1),
                       box=int(f["box"] is not None), vis=int(f["vis"]), lift_mm="" if not np.isfinite(f["lift"]) else round(f["lift"], 1), state=f["state"]) for f in F]
            with open(os.path.join(a.out_dir, f"f5_frames_{scene}{suf}.csv"), "w", newline="", encoding="utf-8-sig") as fo:
                w = csv.DictWriter(fo, fieldnames=list(Fr[0].keys()))
                w.writeheader()
                w.writerows(Fr)
        lines.append(f"[{name}] 쥠 사건 {len(ev)}개 (쉴 때 박스 넓이 {info['rest_area']:.0f}px², 쉴 때 높이 {info['rest_h']:.1f}mm, 손 처음 잡힌 프레임 {info['first_hand']})")
        lines.append(f"  쉴 때 기준: {info['rest_src']}. 다 보임 프레임 {info['vis_pct']:.1f}%, 박스가 아직 없어 손 거리를 안 잰 프레임 {info['no_track_hand']}")
        for i, e in enumerate(ev):
            n = e["end"] - e["start"]
            lines.append(f"  {i + 1}. 프레임 {e['start']}~{e['end']} ({tmap[e['end']] - tmap[e['start']]:.1f}초), 손 안 잡힌 프레임 {e['hidden']} ({100 * e['hidden'] / max(1, n):.0f}%), "
                         f"가장 높이 +{e['max_lift']:.0f}mm, 들기 {'있음' if e['lifted'] else '없음'}, 끝: {e['why_end']}")
        row = {"scene": scene, "rule": name, "events": len(ev), "events_with_lift": sum(e["lifted"] for e in ev)}
        if eye:
            pe, pv = match(ev, eye)
            one = sum(len(x) == 1 and len(pv[x[0]]) == 1 for x in pe)
            row.update(eye_holds=len(eye), eye_matched_1to1=one, eye_missed=sum(len(x) == 0 for x in pe), eye_split=sum(len(x) > 1 for x in pe),
                       events_merged=sum(len(x) > 1 for x in pv), events_extra=sum(len(x) == 0 for x in pv))
            lines.append(f"  눈 표시 쥠 {len(eye)}번 대비: 1:1로 맞음 {one}, 못 잡음 {row['eye_missed']}, 한 번을 여럿으로 쪼갬 {row['eye_split']}, "
                         f"여러 번을 하나로 합침 {row['events_merged']}, 눈 표시에 없는 사건 {row['events_extra']}")
            ok_s = ok_e = 0
            for j, h in enumerate(eye):
                es = [ev[i] for i in pe[j]]
                if len(es) == 1 and len(pv[pe[j][0]]) == 1:
                    ds_, de_ = tmap[es[0]["start"]] - tmap[h[0]], tmap[es[0]["end"]] - tmap[h[1]]
                    ok_s += abs(ds_) <= 0.3
                    ok_e += abs(de_) <= 0.3
                    lines.append(f"    눈 {j + 1}번 {h[0]}~{h[1]}: 시작 차이 {es[0]['start'] - h[0]:+d}프레임 ({ds_:+.2f}초), 끝 차이 {es[0]['end'] - h[1]:+d}프레임 ({de_:+.2f}초), "
                                 f"0.3초 안: 시작 {'예' if abs(ds_) <= 0.3 else '아니오'} / 끝 {'예' if abs(de_) <= 0.3 else '아니오'}")
            row.update(start_within_0p3s=ok_s, end_within_0p3s=ok_e)
            lines.append(f"  1:1로 맞은 {one}개 가운데 0.3초 안: 시작 {ok_s}, 끝 {ok_e} (눈 표시는 5프레임 간격이라 ±0.2초의 표시 오차가 있음)")
        summ.append(row)
    print("\n".join(lines))
    with open(os.path.join(a.out_dir, f"f5_holds_{scene}.txt"), "w", encoding="utf-8") as fo:
        fo.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out_dir, f"f5_holds_{scene}.csv"), "w", newline="", encoding="utf-8-sig") as fo:
        keys = []
        for r in summ:
            keys += [x for x in r if x not in keys]
        w = csv.DictWriter(fo, fieldnames=keys)
        w.writeheader()
        w.writerows(summ)


if __name__ == "__main__":
    main()

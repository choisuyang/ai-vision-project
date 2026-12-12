#!/usr/bin/env python3
"""자동 라벨 (AI 비전 12-07 할 일 4번, 개선 사다리 B "라벨 만드는 법"). PC 전용 (OpenCV·numpy, 설치 없음).

  python auto_label.py --frames <3-b 프레임 폴더> [--sheets <그림 폴더>] [--sessions train_box_s1 ...] [--write]

세션마다 먼저 한 번 훑어
  - 세션 평면 (프레임 평면들의 중앙값)
  - 늘 높은 픽셀 = 배경 물건 (프레임의 80% 이상에서 15mm 넘게 높은 곳)
  - 살색 모델 (손 21점 자리의 Cr·Cb). 물체 색이 살색으로 잡히는 비율이 5% 이하인 세션만 살색 빼기를 쓴다 (크라프트 상자는 못 씀)
프레임마다
  1. 작업대 평면: RANSAC (augment_frames.fit_plane, 사람·손 박스는 빼고). 세션 평면과 1.0도 또는 5mm 넘게 다르면 세션 평면.
  2. 물체 중심 = 평면보다 15mm 넘게 위 (검은 패드의 깊이 잡음 ±5~15mm보다 위). 손(살색 또는 손 뼈대 + 팔뚝)과 배경 물건을 뺀다.
  3. 화면 끝에서 들어온 큰 덩어리 = 팔·몸. 나머지 중 넓이 600px·높이 30mm 이상이 물체 후보.
     고르기: COCO 힌트 박스와 IoU 0.3 이상 → 앞 프레임의 깨끗한 박스와 IoU 0.3 이상 → 가장자리에 안 닿은 가장 큰 것.
     COCO 클래스 이름은 고르는 데만 쓰고 라벨에는 안 쓴다 (클래스 = 세션 이름).
     힌트 자리의 25% 넘게가 팔·몸 덩어리면 "사람과 붙음" (라벨 없음). 손가락이 가른 조각은 합친다.
  4. 박스 = 고른 조각 + 그 아래쪽 6px 안의 5mm 문턱 픽셀 (작업대에 닿는 아래 가장자리) → 왼쪽 가림 띠 절반 자르기 → 테두리.
  5. 검사 → 하나라도 걸리면 "확인 필요": 못 찾음, 사람과 붙음, COCO 박스와 IoU 0.5 미만, 덩어리 2개 이상,
     바로 앞 프레임 라벨보다 넓이 30% 넘게 변함, 손 21점 없이 사람 박스만 겹침, 손(뼈대 또는 살색)이 박스에 닿음.
세션이 끝나면
  - train_: 확인 필요 = 볼 것 "이상", 라벨이 없는 장은 처리 제안 "뺌". 그대로인 장에서 무작위 표본 (--sample, 세션마다).
  - val_: 확정 세트 = 3초 간격 (--val-every 6, 시작 --val-start 0). 손에 가린 장(자동 추정)이 --val-min-occl보다 적으면
    이미 고른 장과 1초 넘게 떨어진 가림 프레임을 앞에서부터 더한다. 나머지는 "확인 안 함" (라벨 파일을 안 쓴다).
출력 (--write일 때만 라벨을 쓴다)
  <frames>/<세션>/labels/<이름>.txt   YOLO 한 줄: cls cx cy w h. 초안이다 (눈 확인 전). 못 찾은 프레임과 val "확인 안 함"은 파일 없음
  <frames>/labels_check.csv          프레임마다 검사 값, 묶음(set), 볼 것(review), 처리(status), 처리 제안(suggest), 출처(source = depth)
  <sheets>/<세션>_<종류>_NN.jpg       그림 (주인 손이 나오므로 볼트에 넣지 않는다)
"""
import argparse
import csv
import glob
import json
import os
import sys
import zlib

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import augment_frames as af  # noqa: E402

CLASSES = ("tumbler", "box", "mouse")
BONES = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (0, 17, 18, 19, 20), (5, 9, 13, 17))
PALM = (0, 1, 5, 9, 13, 17)
# 위치 힌트로 안 쓰는 COCO 이름 (사람과 배경 물건). 라벨의 클래스는 언제나 세션 이름이다.
NOT_HINT = ("person", "keyboard", "laptop", "tv", "chair", "couch", "bed", "dining_table", "bench", "cat", "dog")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", required=True)
    p.add_argument("--sheets", default="")
    p.add_argument("--sessions", nargs="*")
    p.add_argument("--write", action="store_true", help="labels/와 labels_check.csv를 쓴다 (없으면 계산과 그림만)")
    p.add_argument("--plane-mm", type=float, default=5.0)
    p.add_argument("--max-mm", type=float, default=400.0)
    p.add_argument("--min-area", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--core-mm", type=float, default=15.0, help="물체 중심을 잡는 높은 문턱 (깊이 잡음보다 위). 0이면 기본형(문턱 하나)")
    p.add_argument("--grow-px", type=int, default=6, help="중심에서 이만큼 안에서만 5mm 문턱으로 넓힌다")
    p.add_argument("--grow-all", action="store_true", help="사방으로 넓힌다 (기본은 아래쪽으로만: 물체가 작업대에 닿는 쪽)")
    p.add_argument("--occl-mm", type=float, default=50.0, help="왼쪽 가림 띠 보정에 쓰는 스테레오 기준선 mm (D435 = 50). 0이면 끔")
    p.add_argument("--occl-frac", type=float, default=0.5, help="식으로 구한 띠 너비 중 자를 비율. 띠가 깊이 구멍으로 남는 프레임(자르면 물체가 깎임)과 "
                                                                 "물체 높이로 채워지는 프레임(안 자르면 박스가 큼)이 섞여 있어 절반만 자른다")
    p.add_argument("--no-arm", action="store_true", help="팔뚝 빼기와 사람 덩어리 가리기를 끈다 (비교용)")
    p.add_argument("--csv", default="", help="검사 csv를 이 경로에 쓴다 (--write 없이도)")
    p.add_argument("--min-core", type=int, default=600, help="물체 후보 덩어리의 최소 넓이 px (3단계)")
    p.add_argument("--min-top-mm", type=float, default=30.0, help="물체 후보 덩어리의 높이(90%) 최소 mm (3단계)")
    p.add_argument("--static-frac", type=float, default=0.8, help="세션 프레임의 이 비율 이상에서 늘 높은 픽셀은 배경 물건으로 뺀다. 0이면 끔")
    p.add_argument("--skin-t", type=float, default=9.0, help="살색 거리² 문턱. 0이면 끔")
    p.add_argument("--skin-max-obj", type=float, default=5.0, help="물체 픽셀이 살색으로 잡히는 비율이 이 %%를 넘는 세션은 살색 빼기를 안 쓴다")
    p.add_argument("--val-every", type=int, default=6, help="val 확정 세트 간격 (뽑은 프레임 기준. 6 = 3초)")
    p.add_argument("--val-start", type=int, default=0, help="val 확정 세트 시작 위치 (미리 고정)")
    p.add_argument("--val-min-occl", type=int, default=10, help="val 확정 세트에서 손에 가린 장(자동 추정)의 최소 수")
    p.add_argument("--sample", type=int, default=10, help="train 세션마다 그대로인 장에서 뽑는 무작위 표본 수 (물체마다 세션 2개 = 20장)")
    return p.parse_args(argv)


def read_boxes(path, W, H, named):
    out = []
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        for line in f:
            q = line.split()
            if len(q) < (5 if named else 4):
                continue
            name = q[0] if named else "person"
            cx, cy, w, h = map(float, q[1:5] if named else q[:4])
            conf = float(q[5]) if named and len(q) > 5 else (float(q[4]) if not named and len(q) > 4 else 1.0)
            out.append({"name": name, "conf": conf, "box": ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)})
    return out


def read_hands(path, W, H):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            q = line.split()
            if len(q) >= 44:
                v = np.array(q[2:44], np.float32).reshape(21, 2) * (W, H)
                out.append(v)
    return out


def hand_mask(hands, W, H, arm=False):
    m = np.zeros((H, W), np.uint8)
    for pts in hands:
        palm_w = float(np.linalg.norm(pts[5] - pts[17]))
        t = max(10, int(round(palm_w * 0.42)))  # 손가락 굵기쯤
        P = np.round(pts).astype(np.int32)
        if arm:  # 팔뚝: 손목에서 (가운뎃손가락 뿌리 → 손목) 방향으로 화면 끝까지
            d = pts[0] - pts[9]
            n = float(np.linalg.norm(d))
            if n > 1:
                far = pts[0] + d / n * 2000.0
                cv2.line(m, tuple(int(v) for v in P[0]), tuple(int(v) for v in np.round(far)), 255, max(16, int(round(palm_w * 1.7))), cv2.LINE_8)
        cv2.fillPoly(m, [cv2.convexHull(P[list(PALM)])], 255)
        for chain in BONES:
            cv2.polylines(m, [P[list(chain)]], False, 255, t, cv2.LINE_8)
        for i in (4, 8, 12, 16, 20):  # 손끝은 점보다 조금 더 나간다
            cv2.circle(m, tuple(int(x) for x in P[i]), int(t * 0.7), 255, -1)
    return m


def iou(a, b):
    ix, iy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def plane_of(z, intr, persons, rng):
    boxes = [(0, *p["box"]) for p in (persons or [])]
    return af.frame_plane(z, intr, boxes, rng)


def plane_diff(a, b):
    ang = float(np.degrees(np.arccos(np.clip(abs(float(a[0] @ b[0])), -1, 1))))
    return ang, abs(float(a[1] - b[1]))


def blobs_of(mask, min_area, W, H, max_frac=0.4):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area < min_area or area > max_frac * W * H:
            continue
        out.append({"k": k, "box": (x, y, x + w, y + h), "area": area, "border": x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1})
    return lab, out


def trim_occlusion(mask, z, intr, pl, base_mm):
    """왼쪽 가림 띠 빼기. D435 깊이는 왼쪽 적외선 카메라 기준이라, 물체 왼쪽에 오른쪽 카메라가 못 보는 띠가 생긴다.
    그 띠는 깊이 구멍(0)으로 남기도 하고 물체 높이로 채워지기도 한다 (실제 프레임에서 둘 다 봄, 높이로는 구분 안 됨).
    띠 너비(px) = base_mm × fx × (1/물체 깊이 − 1/작업대 깊이). 줄마다 마스크 왼쪽 끝에서 그만큼 뺀다. base_mm = 기준선 × 자를 비율."""
    out = mask.copy()
    n, d = pl[0], pl[1]
    H, W = mask.shape
    for y in np.nonzero(mask.any(axis=1))[0]:
        xs = np.nonzero(mask[y])[0]
        xl = int(xs[0])
        seg = z[y, xs[:40]]
        seg = seg[seg > 0]
        if not len(seg):
            continue
        z_fg = float(np.median(seg))
        ray = np.array([(xl - intr["ppx"]) / intr["fx"], (y - intr["ppy"]) / intr["fy"], 1.0])
        den = float(n @ ray)
        if abs(den) < 1e-6:
            continue
        z_bg = -d / den  # 그 화소 방향의 작업대 깊이
        if z_bg <= z_fg:
            continue
        w = int(round(base_mm * intr["fx"] * (1.0 / z_fg - 1.0 / z_bg)))
        if w > 0:
            out[y, xl:min(W, xl + min(w, 40))] = False
    return out


def skin_of(img, model, t):
    e = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[..., 1:].astype(np.float32) - model["mu"]
    return np.einsum("hwi,ij,hwj->hw", e, model["icov"], e) < t


def label_frame(fr, intr, meta, plane_s, prev, a, rng, sess=None):
    """한 프레임 → (박스 또는 None, 검사 값 dict, 그림용 정보)."""
    img = af.imread(fr["image"])
    H, W = img.shape[:2]
    z = af.depth_mm(fr["depth"], meta)
    persons = read_boxes(fr["persons"], W, H, named=False) or []
    coco_all = read_boxes(fr["coco"], W, H, named=True) or []
    coco = [c for c in coco_all if c["name"] not in NOT_HINT and (c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1]) < 0.5 * W * H]
    hands = read_hands(fr["hands"], W, H)
    pl = plane_of(z, intr, persons, rng)
    used = "frame"
    if pl is None or pl[2] < 0.3 or (plane_s is not None and (plane_diff(pl, plane_s)[0] > 1.0 or plane_diff(pl, plane_s)[1] > 5.0)):
        pl, used = plane_s, "session"
    info = {"plane": used, "n_hand": len(hands), "n_person": len(persons), "n_coco": len(coco)}
    draw = {"img": img, "coco": coco, "hands": hands, "box": None}
    if pl is None:
        info.update({"pick": "none", "flags": "평면 없음", "n_blobs": 0})
        return None, info, draw
    hmap = np.nan_to_num(af.height_map(z, intr, pl), nan=0.0)
    low = ((hmap >= a.plane_mm) & (hmap <= a.max_mm)).astype(np.uint8) * 255
    low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    arm = bool(hands) and not a.no_arm
    hm = hand_mask(hands, W, H, arm=arm)
    hm_skel = hm  # 손 뼈대 마스크는 손 닿음 검사에 늘 쓴다
    skin_on = bool(sess and sess.get("skin_on"))
    if skin_on:  # 살색 빼기 (물체 색과 갈리는 세션만): 손 뼈대 대신 색으로 손을 가린다
        sk = (skin_of(img, sess["skin"], a.skin_t) & (low > 0)).astype(np.uint8) * 255
        sk = cv2.dilate(cv2.morphologyEx(sk, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((7, 7), np.uint8))
        hm = sk
    low = cv2.bitwise_and(low, cv2.bitwise_not(hm))
    if sess is not None and sess.get("static") is not None:
        low = cv2.bitwise_and(low, cv2.bitwise_not(sess["static"]))
    hyst = a.core_mm > a.plane_mm
    if hyst:  # 물체 중심: 깊이 잡음(검은 패드에서 ±5~15mm)보다 높은 문턱
        core = ((hmap >= a.core_mm) & (hmap <= a.max_mm)).astype(np.uint8) * 255
        core = cv2.bitwise_and(core, cv2.bitwise_not(hm))
        if sess is not None and sess.get("static") is not None:
            core = cv2.bitwise_and(core, cv2.bitwise_not(sess["static"]))
        core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    else:
        core = cv2.morphologyEx(low, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    lab, blobs = blobs_of(core, a.min_area, W, H, max_frac=0.4 if a.no_arm else 1.0)
    pboxes = [c["box"] for c in coco_all if c["name"] == "person" and c["conf"] >= 0.25]
    for b in blobs:
        b["iou_hint"], b["hint"] = max(((iou(b["box"], c["box"]), c) for c in coco), key=lambda t: t[0], default=(0.0, None))
        b["iou_prev"] = iou(b["box"], prev) if prev else 0.0
        b["person"] = b["area"] > 0.4 * W * H
        if not a.no_arm and b["border"] and not b["person"]:  # 화면 끝에서 들어온 큰 덩어리 = 팔·몸
            bb = b["box"]
            inside = max((max(0, min(bb[2], p[2]) - max(bb[0], p[0])) * max(0, min(bb[3], p[3]) - max(bb[1], p[1])) for p in pboxes), default=0)
            b["person"] = b["area"] > 0.03 * W * H or inside > 0.5 * (bb[2] - bb[0]) * (bb[3] - bb[1])
    free = [b for b in blobs if not b["person"]]
    if sess is not None:  # 3단계: 작은 잡음 덩어리(넓이·높이)를 물체 후보에서 뺀다
        for b in free:
            b["top"] = float(np.percentile(hmap[lab == b["k"]], 90))
        free = [b for b in free if b["area"] >= a.min_core and b["top"] >= a.min_top_mm]
        for b in free:  # 사람·손 박스 안에 절반 넘게 든 덩어리 = 손 (색으로 못 뺀 세션에서 남는다)
            m = lab[b["box"][1]:b["box"][3], b["box"][0]:b["box"][2]] == b["k"]
            ys, xs = np.nonzero(m)
            xs, ys = xs + b["box"][0], ys + b["box"][1]
            b["in_person"] = max((float(((xs >= p["box"][0]) & (xs < p["box"][2]) & (ys >= p["box"][1]) & (ys < p["box"][3])).mean()) for p in persons), default=0.0)
    main, pick = None, "none"
    cand = [b for b in free if b["iou_hint"] >= 0.3]
    if cand:
        main, pick = max(cand, key=lambda b: b["iou_hint"]), "coco"
    else:
        cand = [b for b in free if b["iou_prev"] >= 0.3]
        if cand:
            main, pick = max(cand, key=lambda b: b["iou_prev"]), "prev"
        else:
            cand = [b for b in free if not b["border"] and b.get("in_person", 0.0) <= 0.5] or [b for b in free if not b["border"]]
            if cand:
                main, pick = max(cand, key=lambda b: b["area"]), "largest"
    inner = [b for b in free if not b["border"] and (b is main or b.get("in_person", 0.0) <= 0.5)]
    info.update({"pick": pick, "n_blobs": len(inner), "skin": int(skin_on)})
    # 힌트(또는 앞 박스) 자리가 팔·몸 덩어리에 들어가 있나 = 손을 못 뺀 채 물체와 붙음
    ref = max(coco, key=lambda c: c["conf"])["box"] if coco else prev
    stuck = False
    if ref is not None and not a.no_arm:
        rx1, ry1, rx2, ry2 = (int(round(v)) for v in ref)
        rx1, ry1, rx2, ry2 = max(rx1, 0), max(ry1, 0), min(rx2, W), min(ry2, H)
        if rx2 > rx1 and ry2 > ry1:
            pm = np.isin(lab[ry1:ry2, rx1:rx2], [b["k"] for b in blobs if b["person"]])
            stuck = float(pm.mean()) > 0.25
    info["stuck"] = int(stuck)
    if ref is not None:
        info.update({"hint_x1": round(ref[0]), "hint_y1": round(ref[1]), "hint_x2": round(ref[2]), "hint_y2": round(ref[3])})
    if main is None or (stuck and pick != "coco"):
        info["flags"] = "사람과 붙음" if stuck else "못 찾음"
        return None, info, draw
    hb = main["hint"]["box"] if pick == "coco" else (prev if pick == "prev" else None)
    gap = (max(10, int(round(0.42 * max(float(np.linalg.norm(h[5] - h[17])) for h in hands)))) + 4) if hands else 0
    pieces = [main]
    X1, Y1, X2, Y2 = main["box"]
    for b in sorted((b for b in free if b is not main and not b["border"]), key=lambda b: -b["area"]):
        take = False
        if hb is not None:
            ex = (hb[0] - 10, hb[1] - 10, hb[2] + 10, hb[3] + 10)
            ys, xs = np.nonzero(lab[b["box"][1]:b["box"][3], b["box"][0]:b["box"][2]] == b["k"])
            xs, ys = xs + b["box"][0], ys + b["box"][1]
            take = ((xs >= ex[0]) & (xs < ex[2]) & (ys >= ex[1]) & (ys < ex[3])).mean() > 0.6
        if not take and gap:  # 손가락이 가른 조각: 손가락 굵기 안에 붙어 있고 그 사이가 손 마스크
            dx = max(b["box"][0] - X2, X1 - b["box"][2], 0)
            dy = max(b["box"][1] - Y2, Y1 - b["box"][3], 0)
            if max(dx, dy) <= gap:
                ux1, uy1, ux2, uy2 = min(X1, b["box"][0]), min(Y1, b["box"][1]), max(X2, b["box"][2]), max(Y2, b["box"][3])
                take = bool(hm[uy1:uy2, ux1:ux2].any())
        if take:
            pieces.append(b)
            X1, Y1, X2, Y2 = min(X1, b["box"][0]), min(Y1, b["box"][1]), max(X2, b["box"][2]), max(Y2, b["box"][3])
    sel = np.isin(lab, [b["k"] for b in pieces])
    if hyst:  # 중심에서 grow_px 안에서만 5mm 문턱으로 넓힌다 (물체 아래쪽 가장자리)
        k = 2 * a.grow_px + 1
        if a.grow_all:
            near = cv2.dilate(sel.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        else:  # 아래쪽으로만: 세로 막대 커널의 닻을 맨 아래에 두면 마스크가 아래로만 늘어난다
            near = cv2.dilate(sel.astype(np.uint8), np.ones((a.grow_px + 1, 1), np.uint8), anchor=(0, a.grow_px))
        n2, lab2 = cv2.connectedComponents(((low > 0) & (near > 0)).astype(np.uint8) | sel.astype(np.uint8), connectivity=8)
        keep = np.unique(lab2[sel])
        mask = np.isin(lab2, keep[keep > 0])
    else:
        mask = sel
    draw["mask_raw"] = mask
    if a.occl_mm > 0 and sess is not None:
        mask = trim_occlusion(mask, z, intr, pl, a.occl_mm * a.occl_frac)
    draw["mask"], draw["z"] = mask, z
    ys, xs = np.nonzero(mask)
    if not len(xs):
        info["flags"] = "못 찾음"
        return None, info, draw
    X1, Y1, X2, Y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    box = (X1, Y1, X2, Y2)
    area = (X2 - X1) * (Y2 - Y1)
    best = max(((iou(box, c["box"]), c) for c in coco), key=lambda t: t[0], default=(None, None))
    grow = cv2.dilate(hm_skel, np.ones((13, 13), np.uint8))
    hand_touch = bool(grow[Y1:Y2, X1:X2].any()) or (skin_on and float((hm[Y1:Y2, X1:X2] > 0).mean()) > 0.02)
    person_touch = any(af.boxes_touch(box, p["box"]) for p in persons)
    border = X1 <= 1 or Y1 <= 1 or X2 >= W - 1 or Y2 >= H - 1
    g = cv2.cvtColor(img[Y1:Y2, X1:X2], cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var()) if g.size else 0.0
    odd, notes = [], []
    if best[0] is not None and best[0] < 0.5:
        odd.append("COCO IoU<0.5")
    if len(inner) >= 2:
        odd.append("덩어리 2+")
    if fr.get("prev_area") and abs(area / fr["prev_area"] - 1) > 0.3:
        odd.append("넓이 30%+")
    if stuck:
        odd.append("사람과 붙음")
    if person_touch and not hands:
        odd.append("사람 박스만 겹침")
    if hand_touch:  # 살색 빼기를 써도 손가락이 박스에 섞이거나 물체가 일부만 잡힌 장이 있어 (표본 그림으로 확인) 늘 확인 대상
        odd.append("손 닿음")
    if border:
        notes.append("가장자리")
    if len(pieces) > 1:
        notes.append(f"조각 {len(pieces)}")
    if pick == "largest":
        notes.append("힌트 없음")
    info.update({"x1": X1, "y1": Y1, "x2": X2, "y2": Y2, "area": area, "iou_coco": "" if best[0] is None else round(best[0], 3),
                 "coco_name": "" if best[1] is None else best[1]["name"], "coco_conf": "" if best[1] is None else best[1]["conf"],
                 **({} if best[1] is None else {f"coco_{k}": round(v, 1) for k, v in zip(("x1", "y1", "x2", "y2"), best[1]["box"])}),
                 "pieces": len(pieces), "hand_touch": int(hand_touch), "person_touch": int(person_touch), "border": int(border), "sharp": round(sharp, 1),
                 "h_top_mm": round(float(np.percentile(hmap[mask], 95)), 1), "flags": ", ".join(odd), "notes": ", ".join(notes)})
    draw["box"] = box
    return box, info, draw

def session_model(frs, intr, meta, plane_s, a, rng):
    """세션을 한 번 훑어 (1) 늘 높은 픽셀 = 배경 물건, (2) 살색 모델과 물체 색이 갈리는지를 구한다."""
    acc, n, skin, obj = None, 0, [], []
    for fr in frs:
        img = af.imread(fr["image"])
        H, W = img.shape[:2]
        z = af.depth_mm(fr["depth"], meta)
        persons = read_boxes(fr["persons"], W, H, named=False) or []
        pl = plane_of(z, intr, persons, rng)
        if pl is None or pl[2] < 0.3 or (plane_s is not None and (plane_diff(pl, plane_s)[0] > 1.0 or plane_diff(pl, plane_s)[1] > 5.0)):
            pl = plane_s
        if pl is None:
            continue
        hmap = np.nan_to_num(af.height_map(z, intr, pl), nan=0.0)
        core = cv2.morphologyEx(((hmap >= a.core_mm) & (hmap <= a.max_mm)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        acc = core.astype(np.float32) if acc is None else acc + core
        n += 1
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        hands = read_hands(fr["hands"], W, H)
        for pts in hands:
            for i in (0, 1, 2, 5, 6, 9, 10, 13, 14, 17, 18):  # 손바닥·손가락 뿌리 쪽
                x, y = int(round(pts[i][0])), int(round(pts[i][1]))
                if 2 <= x < W - 2 and 2 <= y < H - 2:
                    skin.append(ycc[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3))
        if not hands:  # 손 없는 프레임의 크고 높은 덩어리 = 물체 색 표본
            k, lab, stats, _ = cv2.connectedComponentsWithStats(core, 8)
            for j in range(1, k):
                x, y, w, h, area = (int(v) for v in stats[j])
                if area >= 2000 and not (x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1) and np.percentile(hmap[lab == j], 90) >= a.min_top_mm:
                    m = cv2.erode((lab == j).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                    obj.append(ycc[m][::7])
    out = {"static": None, "static_pct": 0.0, "skin_on": False, "skin": None, "n_skin": 0, "obj_as_skin_pct": "", "skin_recall_pct": ""}
    if acc is not None and a.static_frac > 0:
        st = (acc / n >= a.static_frac).astype(np.uint8) * 255
        out["static_pct"] = 100.0 * float((st > 0).mean())
        out["static"] = cv2.dilate(st, np.ones((7, 7), np.uint8))
    if a.skin_t > 0 and skin and obj:
        sk = np.concatenate(skin).astype(np.float32)[:, 1:]
        ob = np.concatenate(obj).astype(np.float32)[:, 1:]
        mu = np.median(sk, axis=0)
        d = sk - mu
        icov = np.linalg.inv(np.cov(d[np.abs(d).max(1) < 15].T) + np.eye(2))
        md = lambda x: np.einsum("ij,jk,ik->i", x - mu, icov, x - mu)
        oa, rc = 100.0 * float((md(ob) < a.skin_t).mean()), 100.0 * float((md(sk) < a.skin_t).mean())
        out.update({"skin": {"mu": mu, "icov": icov}, "n_skin": len(sk), "obj_as_skin_pct": round(oa, 1), "skin_recall_pct": round(rc, 1),
                    "skin_on": oa <= a.skin_max_obj and len(sk) >= 500})
    return out


def tile(draw, info, name, w=426, h=320):
    img = draw["img"].copy()
    for c in draw["coco"]:
        x1, y1, x2, y2 = (int(round(v)) for v in c["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 160, 0), 1)
    for pts in draw["hands"]:
        P = np.round(pts).astype(np.int32)
        for chain in BONES:
            cv2.polylines(img, [P[list(chain)]], False, (255, 0, 255), 1)
    if draw["box"] is not None:
        x1, y1, x2, y2 = draw["box"]
        cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), (0, 140, 255) if info.get("flags") else ((0, 230, 230) if info.get("notes") else (0, 220, 0)), 2)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (w, 30), (0, 0, 0), -1)
    cv2.putText(img, name[-12:], (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, info.get("flags_en", ""), (4, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 200, 255), 1, cv2.LINE_AA)
    return img


EN = {"COCO IoU<0.5": "iou<.5", "덩어리 2+": "blobs2+", "넓이 30%+": "size30", "손 닿음": "hand", "사람 박스만 겹침": "person",
      "가장자리": "edge", "힌트 없음": "nohint", "못 찾음": "NONE", "평면 없음": "NOPLANE", "사람과 붙음": "STUCK"}


def sheets(tiles, path_fmt, cols=3, rows=3):
    n = 0
    for i in range(0, len(tiles), cols * rows):
        part = tiles[i:i + cols * rows]
        h, w = part[0].shape[:2]
        canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
        for j, t in enumerate(part):
            canvas[(j // cols) * h:(j // cols + 1) * h, (j % cols) * w:(j % cols + 1) * w] = t
        af.imwrite(path_fmt.format(n), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
        n += 1
    return n


def load_session(a, s, rng):
    """세션 폴더 → (클래스 번호, meta, 내부 파라미터, 프레임 목록, 세션 평면, 세션 모델)."""
    cls = next(i for i, c in enumerate(CLASSES) if f"_{c}" in s)
    with open(os.path.join(a.frames, s, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    intr = meta["color_intrinsics"]
    frs = []
    for p in sorted(glob.glob(os.path.join(a.frames, s, "images", "*.jpg"))):
        st = os.path.splitext(os.path.basename(p))[0]
        frs.append({"stem": st, "image": p, **{k: os.path.join(a.frames, s, k, st + e) for k, e in (("depth", ".png"), ("persons", ".txt"), ("coco", ".txt"), ("hands", ".txt"))}})
    # 세션 평면: 프레임 평면들의 중앙값
    pls = []
    for fr in frs[::3]:
        img_shape = af.imread(fr["image"]).shape
        pl = plane_of(af.depth_mm(fr["depth"], meta), intr, read_boxes(fr["persons"], img_shape[1], img_shape[0], named=False), rng)
        if pl is not None and pl[2] >= 0.5:
            pls.append(pl)
    plane_s = None
    if pls:
        n = np.median(np.array([p[0] for p in pls]), axis=0)
        plane_s = (n / np.linalg.norm(n), float(np.median([p[1] for p in pls])), float(np.median([p[2] for p in pls])))
    sess = None
    if not a.no_arm and (a.static_frac > 0 or a.skin_t > 0):
        sess = session_model(frs, intr, meta, plane_s, a, rng)
        print(f"  {s}: 늘 높은 픽셀 {sess['static_pct']:.2f}%, 살색 빼기 {'씀' if sess['skin_on'] else '안 씀'} "
              f"(손 점 {sess['n_skin']}, 물체 픽셀이 살색으로 {sess['obj_as_skin_pct']}%, 손 점이 살색으로 {sess['skin_recall_pct']}%)", flush=True)
    return cls, meta, intr, frs, plane_s, sess


def main():
    a = parse_args()
    sessions = a.sessions or sorted(d for d in os.listdir(a.frames) if os.path.isdir(os.path.join(a.frames, d)) and (d.startswith("train_") or d.startswith("val_")))
    all_rows = []
    for s in sessions:
        rng = np.random.default_rng([a.seed, zlib.crc32(s.encode())])  # 세션마다 따로: 함께 돌린 세션에 따라 결과가 달라지지 않게
        cls, meta, intr, frs, plane_s, sess = load_session(a, s, rng)
        prev, prev_area, rows, boxes, tiles_odd, tiles_all = None, None, [], {}, [], []
        for pos, fr in enumerate(frs):
            fr["prev_area"] = prev_area
            box, info, draw = label_frame(fr, intr, meta, plane_s, prev, a, rng, sess)
            H, W = draw["img"].shape[:2]
            status = "확인 필요" if info.get("flags") else "그대로"
            info["flags_en"] = " ".join(EN.get(x, "pieces") for x in info.get("flags", "").split(", ") if x) + " | " + " ".join(EN.get(x, "pieces") for x in info.get("notes", "").split(", ") if x)
            # 손에 가림 (자동 추정): 손·사람이 박스에 닿았거나, 라벨을 못 만든 장에 손이 있음
            occl = bool(info.get("stuck") or info.get("hand_touch") or info.get("person_touch") or (box is None and info.get("n_hand")))
            row = {"session": s, "name": fr["stem"], "pos": pos, "class": CLASSES[cls], "set": "", "review": "", "status": status, "suggest": "",
                   "source": "depth" if box else "", "occl_auto": int(occl), **{k: v for k, v in info.items() if k != "flags_en"}}
            rows.append(row)
            if box is not None:
                boxes[pos] = af.px_to_yolo(cls, *box, W, H)
                if not info.get("flags"):  # 깨끗한 라벨만 다음 프레임의 위치 기준으로
                    prev = box
            prev_area = info["area"] if box is not None else None  # 넓이 비교는 바로 앞 프레임(0.5초 전) 라벨과
            if a.sheets:
                t = tile(draw, info, fr["stem"])
                tiles_all.append(t)
                if status != "그대로":
                    tiles_odd.append(t)
        note = ""
        if s.startswith("val_"):
            conf = {r["pos"] for r in rows if r["pos"] % a.val_every == a.val_start % a.val_every and r["pos"] >= a.val_start}
            n_occ = sum(r["occl_auto"] for r in rows if r["pos"] in conf)
            added = []
            for r in rows:  # 가림 보충: 이미 고른 장과 1초(= 2칸) 넘게 떨어진 가림 프레임을 앞에서부터
                if n_occ + len(added) >= a.val_min_occl:
                    break
                if r["occl_auto"] and min(abs(r["pos"] - p) for p in conf | set(added)) > 2:
                    added.append(r["pos"])
            for r in rows:
                if r["pos"] in conf:
                    r["set"], r["review"] = "val 확정", "val"
                elif r["pos"] in added:
                    r["set"], r["review"] = "val 확정 (가림 보충)", "val"
                else:
                    r["set"], r["status"] = "val 확인 안 함", "확인 안 함"
            cs = [r for r in rows if r["review"] == "val"]
            note = (f", val 확정 {len(cs)}장 (3초 간격 {len(conf)} + 가림 보충 {len(added)}), 그중 자동 검사에 걸린 장 {sum(r['status'] == '확인 필요' for r in cs)}, "
                    f"라벨 없음 {sum(r['source'] == '' for r in cs)}, 손에 가림(자동 추정) {sum(r['occl_auto'] for r in cs)}")
        else:
            for r in rows:
                r["set"] = "train"
                if r["status"] == "확인 필요":
                    r["review"] = "이상"
                    if not r["source"]:
                        r["suggest"] = "뺌"
            clean = [r for r in rows if r["status"] == "그대로"]
            rs = np.random.default_rng([a.seed, zlib.crc32(s.encode()), 1])
            for i in rs.choice(len(clean), size=min(a.sample, len(clean)), replace=False):
                clean[int(i)]["review"] = "표본"
            note = f", 볼 것: 이상 {sum(r['review'] == '이상' for r in rows)} (그중 라벨 없음 = 뺌 제안 {sum(r['suggest'] == '뺌' for r in rows)}) + 표본 {sum(r['review'] == '표본' for r in rows)}"
        if a.write:
            ldir = os.path.join(a.frames, s, "labels")
            os.makedirs(ldir, exist_ok=True)
            want = set()
            for r in rows:
                if r["pos"] in boxes and r["set"] != "val 확인 안 함":
                    af.write_labels(os.path.join(ldir, r["name"] + ".txt"), [boxes[r["pos"]]])
                    want.add(r["name"] + ".txt")
            stale = sorted(set(os.listdir(ldir)) - want)
            if stale:  # 지우지 않는다. 알리기만
                print(f"  주의: {s}/labels에 이번 실행이 쓰지 않은 파일 {len(stale)}개가 남아 있음 (예: {stale[0]})", flush=True)
            note += f", 라벨 파일 {len(want)}"
        if a.sheets:
            os.makedirs(a.sheets, exist_ok=True)
            sheets(tiles_all, os.path.join(a.sheets, s + "_all_{:02d}.jpg"))
            if tiles_odd:
                sheets(tiles_odd, os.path.join(a.sheets, s + "_odd_{:02d}.jpg"))
        ok = sum(not r.get("flags") for r in rows)
        none = sum(r["source"] == "" for r in rows)
        fl = {}
        for r in rows:
            for x in (r.get("flags") or "").split(", "):
                if x:
                    fl[x] = fl.get(x, 0) + 1
        print(f"{s}: {len(rows)}장, 자동 검사 통과 {ok}, 걸림 {len(rows) - ok} (라벨 없음 {none}), 세션 평면 사용 {sum(r['plane'] == 'session' for r in rows)}, 까닭 {fl}{note}", flush=True)
        all_rows += rows
    if a.write or a.csv:
        keys = []
        for r in all_rows:
            keys += [k for k in r if k not in keys]
        with open(a.csv or os.path.join(a.frames, "labels_check.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(all_rows)


if __name__ == "__main__":
    main()

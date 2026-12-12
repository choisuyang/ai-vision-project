#!/usr/bin/env python3
"""F4 손 추적(3D·가려짐)과 F5 잡기 상태 기계(7단계) — AI 비전 프로젝트.

잠근 f023.py / measure_f23.py는 건드리지 않는 별도 모듈이다.
실시간 웹 화면(dashboard.py)과 오프라인 녹화 평가(eval_f45.py)가 같은 함수를 쓴다.

규칙 출처: 01 기획/AI 비전 프로젝트 기획서.md 4절 (F4, F5 표, 4-1, 4-2)
- F4: MediaPipe Hands(complexity 0, 격프레임, ~/vision/.mp_legacy 0.10.18).
  손 깊이 = 21점 깊이(5x5 중앙값, 0 버림)의 중앙값.
  손끝(4·8·12·16·20)·손목(0) 깊이가 손 깊이와 ±15cm 넘게 다르면 튀는 값으로 버림.
  손끝 깊이가 물체 닿음 범위(기준 깊이 + 두께 + 2cm)보다 멀면 "가려짐"으로 표시하고 접촉 깊이 판단에서 뺌.
- F5 7상태: 없음 · 접근 · 접촉 · 잡기 · 들기 · 내려놓음 · 놓기
  + 사다리 E 비교 모드: E0(2D 박스 겹침), E1(손끝 3D 거리), E2(가림·디바운스·손목/물체 높이·손 숨음 쥠, 기본).
- 모든 시간 기준은 초 단위(cam_ts_ms 기반)라 15fps 녹화 재생과 30fps 실시간에서 같은 시간으로 돈다.
"""
import collections
import csv
import math
import multiprocessing as mpc
import os
import sys
import time

import cv2
import numpy as np

# ---------- 상수 (기획서 4절 · 4-1 · 4-2 고정 값) ----------
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
TIPS = (4, 8, 12, 16, 20)
TIP_NAMES_KO = {4: "엄지", 8: "검지", 12: "중지", 16: "약지", 20: "소지"}
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

STATES = ("없음", "접근", "접촉", "잡기", "들기", "내려놓음", "놓기")
HOLD_STATES = frozenset({"접촉", "잡기", "들기", "내려놓음"})

# 자로 잰 물체 앞뒤 길이(mm). 텀블러 85mm(12-07 실측), 상자 115mm(12-08 실측 115x95x40),
# 마우스 120mm(12-09 주인 실측 MX Vertical: 가로 79 x 세로[앞뒤] 120 x 높이 78.5mm, 촬영 전 고정값).
# 그 밖의 미실측 물체는 쉴 때 박스 폭(px)*기준깊이/fx로 어림한다.
OBJECT_THICK_MM = {"tumbler": 85.0, "cup": 85.0, "bottle": 85.0, "box": 115.0, "mouse": 120.0}
OBJECT_DIMS_MM = {
    "tumbler": {"diameter_mm": 85.0},
    "box": {"length_mm": 115.0, "width_mm": 95.0, "height_mm": 40.0},
    "mouse": {"model": "MX Vertical", "width_mm": 79.0, "length_mm": 120.0, "height_mm": 78.5},
}


def read_csv_skip_comments(path):
    """# 시작 주석 줄과 빈 줄을 건너뛰고 CSV를 DictReader 리스트로 읽는다 (demo20_gt_template.csv 등 호환)."""
    with open(path, encoding="utf-8-sig") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    return list(csv.DictReader(lines))

WIN_HALF = 2             # 5x5 깊이 창
PLAUSIBLE_MM = 150.0     # 손 깊이(21점 중앙값) ±15cm 밖은 튀는 값
REACH_FRONT_MM = 30.0    # 물체 닿음 범위 앞 여유 (-3cm)
REACH_BACK_PAD_MM = 20.0 # 물체 닿음 범위 뒤 여유 (+두께 +2cm)

APPROACH_MM = 150.0      # 접근 진입 거리 (< 15cm)
APPROACH_SLOPE_S = 0.3   # 접근 이동평균 기울기 창
LEAVE_APPROACH_MM = 200.0
LEAVE_APPROACH_S = 0.3

CONTACT_OUT_S = 0.3      # 접촉/쥠 → 접근: 박스 밖 AND 깊이 닿음 범위 밖 유지 시간 (4-2)
PINCH_HOLD_S = 0.2       # 잡기: 엄지-검지 거리 줄다 멈춘 시간
PINCH_STABLE_MM = 8.0    # 멈춤 판정 폭 (±8mm)
PINCH_LO_FRAC = 0.5      # 잡기 엄지-검지 하한 (물체 폭 × 0.5)
PINCH_HI_FRAC = 1.2      # 잡기 엄지-검지 상한 (물체 폭 × 1.2)
PINCH_OPEN_FRAC = 1.5    # 잡기 → 접촉: 손 벌어짐 (> 물체 폭 × 1.5)
# 감싸 쥐기 (12-12 주인 결정): 엄지가 물체 뒤로 가려지면 엄지-검지 거리가 튀어 위 멈춤 조건을 못 채운다.
# 그때는 손끝 여러 개가 "보임 + 박스 안 + 닿음 범위"로 이어진 시간으로 잡기를 본다.
WRAP_TIPS = 4            # 감싸 쥐기: 닿은 손끝 개수 (다섯 중)
WRAP_HOLD_S = 0.5        # 감싸 쥐기: 그 개수가 이어진 시간

LIFT_MM = 30.0           # 들기: 물체 높이 +3cm (물체 높이를 못 잴 때만 손목 높이 +3cm)
LOW_MM = 15.0            # 내려놓음/낮음: 작업대 기준 +1.5cm 이하
OBJ_BLIND_S = 0.3        # 물체 높이를 이 시간 넘게 못 재면 "못 봄" → 그때만 손목 높이로 들기·내려놓음 판단 (12-09 리허설 수정)

NEAR_MM = 50.0           # 손 숨음 쥠 진입: 마지막 손 박스 안 또는 5cm 안
FAR_MM = 80.0            # 놓기 / 기준 재갱신: 8cm 넘게 떨어짐
HIDE_S = 2.0             # 손 숨음 쥠 유지 상한
MOVE_MM = 10.0           # 물체 움직임 판단 (> 1cm)
STILL_S = 1.0            # 손 숨음 쥠 끝: 1.0초 정지 + 다 보임 + 낮음
FULL_FRAC = 0.85         # 박스가 다 보임 (쉴 때 넓이의 85% 이상)
RELEASE_DONE_S = 0.5     # 놓기 → 없음
GONE_S = 0.5             # 손 안 보임 → 없음

DEB_S = 0.15             # 상태 전이 디바운스 (150ms)
DEB_HAND_MIN = 2         # 150ms 안에 손 결과 2개 미만이면 2개 모일 때까지 대기

REST_S = 0.5             # 쉴 때 기준 구간 (0.5초)
REST_FAR_MM = 150.0      # 쉴 때 기준: 손 거리 > 15cm (4-2)
REST_PX = 5.0            # 쉴 때 기준: 박스 중심 이동 <= 5px (4-2)
REST_AREA_FRAC = 0.05    # 쉴 때 기준: 넓이 변화 <= 5% (4-2)
IOU_MIN = 0.3            # 4-2 물체 박스 이어붙이기 최소 IoU
REACQUIRE_S = 1.0        # 4-2 물체 1초 못 찾으면 다시 고르기


# ---------- 기하·깊이 유틸 ----------
def box_iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    ub = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    return float(inter / max(ua + ub - inter, 1e-9))


def boxes_overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def med5(depth_mm, u, v):
    h, w = depth_mm.shape
    if not (0 <= u < w and 0 <= v < h):
        return np.nan
    patch = depth_mm[max(0, v - WIN_HALF):v + WIN_HALF + 1, max(0, u - WIN_HALF):u + WIN_HALF + 1]
    ok = patch[patch > 0]
    return float(np.median(ok)) if ok.size else np.nan


def deproject_pt(u, v, z_mm, K):
    fx, fy, cx, cy = K
    return np.array([(u - cx) * z_mm / fx, (v - cy) * z_mm / fy, z_mm], dtype=np.float64)


def plane_height(pt3d, plane):
    if pt3d is None or not np.all(np.isfinite(pt3d)):
        return np.nan
    if plane is None or float(plane.get("inlier_ratio", 1.0)) < 0.5:
        return float(-pt3d[1])  # 4-2: 평면 없거나 안쪽 비율 < 0.5이면 카메라 위쪽(-Y) 상대 손목 높이만 사용
    n = np.asarray(plane["n"], dtype=np.float64)
    return float(n @ pt3d + float(plane["d"]))


def object_box_height(depth_mm, box, K, plane, inner=0.30):
    """박스 가운데 30% 영역 점들의 F0 평면 위 높이 중앙값(mm). plane이 없거나 안쪽 점 비율 < 0.5면 nan."""
    if plane is None or float(plane.get("inlier_ratio", 1.0)) < 0.5 or depth_mm is None or box is None:
        return np.nan
    h, w = depth_mm.shape
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * (1.0 - inner) / 2.0, (y2 - y1) * (1.0 - inner) / 2.0
    a1 = max(int(x1 + mx), 0)
    b1 = max(int(y1 + my), 0)
    a2 = min(int(x2 - mx) + 1, w)
    b2 = min(int(y2 - my) + 1, h)
    if a2 <= a1 or b2 <= b1:
        return np.nan
    sub = depth_mm[b1:b2, a1:a2]
    vs, us = np.nonzero(sub > 0)
    if vs.size < 5:
        return np.nan
    zs = sub[vs, us].astype(np.float64)
    fx, fy, cx, cy = K
    P = np.stack([(us + a1 - cx) * zs / fx, (vs + b1 - cy) * zs / fy, zs], axis=-1)
    n = np.asarray(plane["n"], dtype=np.float64)
    return float(np.median(P @ n + float(plane["d"])))


def pt_to_box_d3(u, v, z_pt, box, ref_z, thick, fx):
    """4-2 3D 거리(mm): sqrt(옆 거리² + 깊이 틈²)."""
    if box is None or not np.isfinite(z_pt) or not np.isfinite(ref_z) or ref_z <= 0:
        return np.nan
    dx = max(box[0] - u, 0.0, u - box[2])
    dy = max(box[1] - v, 0.0, v - box[3])
    lat = math.hypot(dx, dy) * ref_z / fx
    gap = max(ref_z - z_pt, 0.0, z_pt - (ref_z + thick))
    return math.hypot(lat, gap)


def screen_dist_mm(u, v, box, ref_z, fx):
    if box is None or not np.isfinite(ref_z) or ref_z <= 0:
        return np.nan
    dx = max(box[0] - u, 0.0, u - box[2])
    dy = max(box[1] - v, 0.0, v - box[3])
    return math.hypot(dx, dy) * ref_z / fx


# ---------- F4 손 3D·가려짐 추출 ----------
def extract_hand_f4(lms_uv, depth_mm, K, plane=None, box=None, ref_z=np.nan, thick=85.0):
    """손 21점 화소 좌표 [(u, v), ...] → F4 3D 좌표·손가락 가려짐·물체 거리·엄지-검지 거리."""
    if not lms_uv or len(lms_uv) < 21:
        return None
    fx = float(K[0])
    pts_z = np.array([med5(depth_mm, int(round(u)), int(round(v))) for u, v in lms_uv], dtype=np.float64) if depth_mm is not None else np.full(21, np.nan)
    valid_all = pts_z[np.isfinite(pts_z)]
    hand_depth = float(np.median(valid_all)) if valid_all.size else np.nan

    xs = [p[0] for p in lms_uv]
    ys = [p[1] for p in lms_uv]
    hand_box = [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]

    has_ref = np.isfinite(ref_z) and ref_z > 0
    lo = ref_z - REACH_FRONT_MM if has_ref else np.nan
    hi = ref_z + thick + REACH_BACK_PAD_MM if has_ref else np.nan

    def is_plausible(idx):
        z = pts_z[idx]
        return bool(np.isfinite(z) and np.isfinite(hand_depth) and abs(z - hand_depth) <= PLAUSIBLE_MM)

    key_3d = {}
    for idx in (WRIST,) + TIPS:
        if is_plausible(idx):
            u, v = lms_uv[idx]
            key_3d[idx] = deproject_pt(u, v, pts_z[idx], K)
        else:
            key_3d[idx] = None

    wrist_h = plane_height(key_3d[WRIST], plane)
    tips_info = {}
    any_in_box = False
    any_vis_in_reach = False
    contact = False
    n_touch = 0
    for idx in TIPS:
        u, v = lms_uv[idx]
        z = float(pts_z[idx]) if np.isfinite(pts_z[idx]) else None
        ok = is_plausible(idx)
        in_box = bool(box is not None and box[0] <= u <= box[2] and box[1] <= v <= box[3])
        if not ok:
            status = "깊이없음"
            in_reach = False
        elif has_ref and z > hi:
            status = "가려짐"
            in_reach = False
        else:
            status = "보임"
            in_reach = bool(has_ref and lo <= z <= hi)
        if in_box:
            any_in_box = True
        if status == "보임" and in_reach:
            any_vis_in_reach = True
        if status == "보임" and in_box and in_reach:
            contact = True
            n_touch += 1
        tips_info[idx] = {
            "name": TIP_NAMES_KO[idx], "u": int(round(u)), "v": int(round(v)),
            "z_mm": None if z is None else round(z, 1),
            "ok": ok, "status": status, "in_box": in_box, "in_reach": in_reach,
        }

    # 4-2 3D 거리: 손끝 4·8·손목 0 가운데 손 깊이와 15cm 안인 점 중 최소
    d3_cands = []
    idx_d3 = np.nan
    for idx in (THUMB_TIP, INDEX_TIP, WRIST):
        if is_plausible(idx):
            u, v = lms_uv[idx]
            d = pt_to_box_d3(u, v, pts_z[idx], box, ref_z, thick, fx)
            if np.isfinite(d):
                d3_cands.append(d)
                if idx == INDEX_TIP:
                    idx_d3 = d
    d3_mm = min(d3_cands) if d3_cands else np.nan
    if not np.isfinite(idx_d3):
        idx_d3 = d3_mm

    # 화면 거리 (손 숨음 쥠 진입 / E0 참고용)
    scr_cands = [screen_dist_mm(lms_uv[i][0], lms_uv[i][1], box, ref_z, fx) for i in (INDEX_TIP, WRIST)]
    scr_cands = [x for x in scr_cands if np.isfinite(x)]
    scr_mm = min(scr_cands) if scr_cands else np.nan

    # 엄지-검지 2D 거리 → mm (깊이 가려짐과 무관, 기획서 F5 표)
    u4, v4 = lms_uv[THUMB_TIP]
    u8, v8 = lms_uv[INDEX_TIP]
    z_for_pinch = ref_z if has_ref else hand_depth
    pinch_mm = math.hypot(u4 - u8, v4 - v8) * z_for_pinch / fx if (np.isfinite(z_for_pinch) and z_for_pinch > 0) else np.nan

    # 4-2 쥠 중 끝내는 조건: "손가락 박스 밖" AND "보이는 손끝 깊이가 닿음 범위 밖"
    both_out = bool(box is not None and not any_in_box and not any_vis_in_reach)

    return {
        "lms_uv": [(int(round(u)), int(round(v))) for u, v in lms_uv],
        "hand_box": hand_box,
        "hand_depth_mm": None if not np.isfinite(hand_depth) else round(hand_depth, 1),
        "wrist_3d": None if key_3d[WRIST] is None else [round(float(x), 1) for x in key_3d[WRIST]],
        "thumb_3d": None if key_3d[THUMB_TIP] is None else [round(float(x), 1) for x in key_3d[THUMB_TIP]],
        "index_3d": None if key_3d[INDEX_TIP] is None else [round(float(x), 1) for x in key_3d[INDEX_TIP]],
        "wrist_h_mm": None if not np.isfinite(wrist_h) else round(wrist_h, 1),
        "d3_mm": None if not np.isfinite(d3_mm) else round(d3_mm, 1),
        "index_d3_mm": None if not np.isfinite(idx_d3) else round(idx_d3, 1),
        "screen_mm": None if not np.isfinite(scr_mm) else round(scr_mm, 1),
        "pinch_mm": None if not np.isfinite(pinch_mm) else round(pinch_mm, 1),
        "contact": contact,
        "n_touch": n_touch,
        "both_out": both_out,
        "any_in_box": any_in_box,
        "any_in_reach": any_vis_in_reach,
        "tips": tips_info,
    }


# ---------- 4-2 물체 박스 선택기 ----------
class ObjectSelector:
    """기획서 4-2 물체 박스 고르기:
    - 지정 클래스(target_cls)만 후보로 쓴다 (None이면 첫 잠긴 물체 또는 최고 점수).
    - 직전 물체 박스와 IoU > 0.3인 것 중 최대 IoU 선택. 없으면 그 프레임은 물체 안 보임.
    - 1.0초 연속 못 찾으면 다시 고른다 (마지막 손목이 1초 안에 있었으면 3D 최근접, 아니면 최고 점수).
    """

    def __init__(self, target_cls=None, iou_min=IOU_MIN, reacquire_s=REACQUIRE_S):
        self.target_cls = target_cls
        self.iou_min = iou_min
        self.reacquire_s = reacquire_s
        self.locked_cls = target_cls
        self.last_box = None
        self.lost_since = None
        self.reacquire_logs = []

    def reset(self, target_cls=None, box=None):
        self.target_cls = target_cls
        self.locked_cls = target_cls
        self.last_box = list(box) if box is not None else None
        self.lost_since = None

    def pick(self, objs, t_s, frame_idx=0, last_wrist_3d=None, last_hand_t=None, preferred_idx=None):
        """objs: list of dict(cls, conf, box, xyz, z_mm, ...). 반환: 선택된 obj dict 또는 None."""
        if preferred_idx is not None and 0 <= preferred_idx < len(objs):
            o = objs[preferred_idx]
            self.locked_cls = o["cls"]
            self.last_box = list(o["box"])
            self.lost_since = None
            return o

        cls_filter = self.target_cls or self.locked_cls
        cands = [o for o in objs if cls_filter is None or o["cls"] == cls_filter]
        if not cands:
            if self.last_box is not None and self.lost_since is None:
                self.lost_since = t_s
            return None

        if self.last_box is None:
            best = max(cands, key=lambda o: o.get("conf", 0.0))
            self.locked_cls = best["cls"]
            self.last_box = list(best["box"])
            self.lost_since = None
            return best

        scored = [(box_iou(o["box"], self.last_box), o) for o in cands]
        best_iou, best_obj = max(scored, key=lambda x: x[0])
        if best_iou > self.iou_min:
            self.last_box = list(best_obj["box"])
            self.lost_since = None
            return best_obj

        # IoU <= 0.3: 즉시 갈아타지 않고 물체 안 보임 처리
        if self.lost_since is None:
            self.lost_since = t_s
        if t_s - self.lost_since < self.reacquire_s - 1e-6:
            return None

        # 1.0초 연속 못 찾음 → 다시 고르기
        hand_recent = last_wrist_3d is not None and last_hand_t is not None and (t_s - last_hand_t) <= self.reacquire_s
        picked = None
        reason = "최고 점수"
        if hand_recent:
            w3 = np.asarray(last_wrist_3d, dtype=np.float64)
            with_3d = [o for o in cands if o.get("xyz") and all(c is not None and np.isfinite(c) for c in o["xyz"])]
            if with_3d:
                picked = min(with_3d, key=lambda o: float(np.linalg.norm(np.asarray(o["xyz"], dtype=np.float64) - w3)))
                reason = "마지막 손목 3D 최근접"
        if picked is None:
            picked = max(cands, key=lambda o: o.get("conf", 0.0))
        self.last_box = list(picked["box"])
        self.lost_since = None
        self.reacquire_logs.append({"frame": frame_idx, "t_s": round(t_s, 3), "cls": picked["cls"], "reason": reason})
        return picked


# ---------- F5 7상태 잡기 판단기 ----------
class F5StateMachine:
    """기획서 4절 F5 7상태 기계 (+ E0 / E1 / E2 모드)."""

    def __init__(self, mode="E2", target_cls=None, allow_live_bootstrap=False):
        self.mode = mode  # "E0" | "E1" | "E2"
        self.selector = ObjectSelector(target_cls=target_cls)
        self.allow_live_bootstrap = allow_live_bootstrap
        self.reset_state()

    def reset_state(self):
        self.state = "없음"
        self.state_since_t = None
        self.ref = None  # {"z", "thick", "width", "area", "h", "box", "pos", "frames", "cls"}
        self.track_box = None
        self.track_z = np.nan
        self.track_pos = None

        # 4-2 쉴 때 기준 버퍼
        self.rest_buf = collections.deque()
        self.seen_hand = False
        self.last_hand_far_15 = None  # 마지막으로 잡힌 손이 15cm 넘게 떨어져 있었는지
        self.no_ref_frames = 0

        # 최근 손 상태
        self.last_hand_t = None
        self.last_wrist_3d = None
        self.last_hand_near_5 = False
        self.last_hand_in_box = False
        self.last_hand_out = True

        # 접근 기울기·엄지-검지 이력
        self.dist_hist = collections.deque()   # (t_s, d3_mm)
        self.pinch_hist = collections.deque()  # (t_s, pinch_mm)
        self.wrap_since = None                 # 손끝 WRAP_TIPS개 이상이 닿기 시작한 시각 (감싸 쥐기)

        # 시간 조건 누적
        self.far20_since = None
        self.out_since = None
        self.lost_since = None
        self.release_since = None
        self.open_since = None
        self.grasp_wrist_h = np.nan
        self.hidden_contact_since = None
        self.obj_h_last_t = None  # 물체 높이(lift_obj)를 마지막으로 잰 시각 (손목 대체 판단용)
        self.lost_ts = None       # 손이 물체 밖에서 사라지기 시작한 프레임 시각·번호 (놓기 기록용)
        self.lost_frame = None

        # 손 숨음 쥠 (4-1)
        self.hide = None  # {"t0", "ref_pos", "ref_vis", "still"}
        self.reap_left = 0
        self.reap_far_run = 0
        self.reap_first_ts = None

        # 디바운스 (150ms + 손 결과 2개)
        self.pend = None  # {"state", "t0", "cam_ts0", "frame0", "hand_n", "why"}

        # 전이·사건 기록
        self.transitions = []
        self.events = []
        self.cur_event = None
        self.frame_count = 0

    def set_mode(self, mode):
        if mode in ("E0", "E1", "E2") and mode != self.mode:
            self.mode = mode
            self.pend = None

    def _enter(self, new_state, t_s, cam_ts_ms, frame_idx, why, rec_ts_ms=None, rec_frame=None):
        if new_state == self.state:
            return
        prev = self.state
        ts_rec = cam_ts_ms if rec_ts_ms is None else rec_ts_ms
        fr_rec = frame_idx if rec_frame is None else rec_frame
        self.transitions.append({
            "from": prev, "to": new_state, "frame": fr_rec, "confirm_frame": frame_idx,
            "cam_ts_ms": round(float(ts_rec), 3), "confirm_cam_ts_ms": round(float(cam_ts_ms), 3),
            "t_s": round(float(t_s), 3), "why": why,
        })
        self.state = new_state
        self.state_since_t = t_s
        self.pend = None
        self.out_since = self.far20_since = self.open_since = None
        # 감싸 쥠 시간: 상태가 바뀌면 처음부터 다시 센다. 손이 처음 닿아 접촉으로 들어갈 때만 이어 센다
        # (닿기 시작한 그 손이 그대로 감싸 쥐는 것이라, 여기서 지우면 잡기가 디바운스만큼 늦어질 뿐이다).
        if not (new_state == "접촉" and prev in ("없음", "접근", "놓기")):
            self.wrap_since = None

        # 사건(쥠 에피소드) 관리
        if prev not in HOLD_STATES and new_state in HOLD_STATES:
            self.cur_event = {
                "start_frame": fr_rec, "start_cam_ts_ms": round(float(ts_rec), 3),
                "start_state": new_state, "states": [new_state],
                "state_times_ms": {new_state: round(float(ts_rec), 3)},
                "max_lift_mm": 0.0, "lifted": new_state == "들기", "hidden_frames": 0,
                "ref_frames": self.ref["frames"] if self.ref else None,
            }
        elif self.cur_event is not None and new_state in HOLD_STATES:
            if new_state not in self.cur_event["states"]:
                self.cur_event["states"].append(new_state)
            self.cur_event["state_times_ms"].setdefault(new_state, round(float(ts_rec), 3))
            if new_state == "들기":
                self.cur_event["lifted"] = True
        elif self.cur_event is not None and new_state not in HOLD_STATES:
            self.cur_event["end_frame"] = fr_rec
            self.cur_event["end_cam_ts_ms"] = round(float(ts_rec), 3)
            self.cur_event["end_state"] = new_state
            self.cur_event["why_end"] = why
            self.cur_event["state_times_ms"].setdefault(new_state, round(float(ts_rec), 3))
            self.events.append(self.cur_event)
            self.cur_event = None

        if new_state == "놓기":
            self.release_since = t_s
            self.hide = None
            self.reap_left = 0
        else:
            self.release_since = None
        if new_state == "없음":
            self.hide = None
            self.reap_left = 0
            self.grasp_wrist_h = np.nan

    def _try_debounced(self, target_state, t_s, cam_ts_ms, frame_idx, why, is_new_hand=False, needs_hand=True):
        if target_state == self.state:
            self.pend = None
            return False
        if self.pend is None or self.pend["state"] != target_state:
            self.pend = {
                "state": target_state, "t0": t_s, "cam_ts0": cam_ts_ms, "frame0": frame_idx,
                "hand_n": 1 if is_new_hand else 0, "why": why,
            }
            return False
        if is_new_hand:
            self.pend["hand_n"] += 1
        time_ok = (t_s - self.pend["t0"]) >= DEB_S - 1e-6
        hand_ok = (not needs_hand) or (self.pend["hand_n"] >= DEB_HAND_MIN)
        if time_ok and hand_ok:
            p = self.pend
            self._enter(target_state, t_s, cam_ts_ms, frame_idx, p["why"], rec_ts_ms=p["cam_ts0"], rec_frame=p["frame0"])
            return True
        return False

    def _update_rest_baseline(self, obj, hand_f4, t_s, frame_idx, fx, obj_h, obj_pos):
        """4-2 쉴 때 기준 갱신 (0.5초 연속: 손 없음/15cm 초과 + 중심 ≤ 5px + 넓이 ≤ 5%)."""
        if self.state not in ("없음", "놓기"):
            self.rest_buf.clear()
            return
        if obj is None or not np.isfinite(obj.get("z_mm", np.nan)) or obj["z_mm"] <= 0:
            self.rest_buf.clear()
            return
        b = obj["box"]
        z = float(obj["z_mm"])
        cls_name = obj["cls"]
        thick_est = OBJECT_THICK_MM.get(cls_name, (b[2] - b[0]) * z / fx)

        if hand_f4 is not None:
            d3_now = hand_f4.get("d3_mm")
            if d3_now is None:
                # 아직 ref가 없어 d3_mm이 안 나온 경우 현재 물체로 바로 계산
                d_cands = []
                for idx in (THUMB_TIP, INDEX_TIP, WRIST):
                    ti = hand_f4["tips"].get(idx)
                    u, v = hand_f4["lms_uv"][idx]
                    zt = ti["z_mm"] if ti is not None else (hand_f4["wrist_3d"][2] if hand_f4["wrist_3d"] else None)
                    if zt is not None:
                        d = pt_to_box_d3(u, v, zt, b, z, thick_est, fx)
                        if np.isfinite(d):
                            d_cands.append(d)
                d3_now = min(d_cands) if d_cands else None
            far_ok = (d3_now is not None) and (d3_now > REST_FAR_MM)
            self.last_hand_far_15 = far_ok if d3_now is not None else None
            if not far_ok:
                self.rest_buf.clear()
                return
        else:
            # 4-2: 손이 안 보이면 "한 번도 안 잡혔거나 마지막 손이 15cm 넘게 떨어져 있었을 때만" 인정
            if self.seen_hand and self.last_hand_far_15 is not True:
                self.rest_buf.clear()
                return

        cx = (b[0] + b[2]) / 2.0
        cy = (b[1] + b[3]) / 2.0
        area = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
        self.rest_buf.append({
            "t": t_s, "frame": frame_idx, "cls": cls_name, "box": list(b), "cx": cx, "cy": cy,
            "area": area, "w_px": b[2] - b[0], "z": z, "h": obj_h, "pos": obj_pos,
        })
        while len(self.rest_buf) > 2 and (t_s - self.rest_buf[0]["t"]) > REST_S + 0.15:
            self.rest_buf.popleft()

        # REST_S 이상 쌓였는지 확인
        if len(self.rest_buf) < 2:
            return
        span = self.rest_buf[-1]["t"] - self.rest_buf[0]["t"]
        if span < REST_S - 0.035:  # 15fps 8프레임=0.467s, 30fps 15프레임=0.467s 허용
            return
        # 최근 REST_S 구간만 추출
        w = [x for x in self.rest_buf if (t_s - x["t"]) <= REST_S + 0.035]
        if len(w) < 4:
            return
        c0 = np.array([w[0]["cx"], w[0]["cy"]])
        cs = np.array([[x["cx"], x["cy"]] for x in w])
        max_shift = float(np.linalg.norm(cs - c0, axis=1).max())
        areas = np.array([x["area"] for x in w])
        area_rel = float((areas.max() - areas.min()) / max(np.median(areas), 1.0))
        if max_shift > REST_PX or area_rel > REST_AREA_FRAC:
            return

        z_med = float(np.median([x["z"] for x in w]))
        w_med_px = float(np.median([x["w_px"] for x in w]))
        width_mm = w_med_px * z_med / fx
        thick_mm = OBJECT_THICK_MM.get(cls_name, width_mm)
        hs = [x["h"] for x in w if np.isfinite(x["h"])]
        h_med = float(np.median(hs)) if hs else np.nan
        self.ref = {
            "cls": cls_name, "z": z_med, "thick": thick_mm, "width": width_mm,
            "area": float(np.median(areas)), "h": h_med,
            "box": [float(np.median([x["box"][k] for x in w])) for k in range(4)],
            "frames": (w[0]["frame"], w[-1]["frame"]),
        }

    def _set_grasp_wrist(self, wrist_h, by_pinch):
        """잡기가 설 때 손목 높이 기준. 엄지-검지 조건이면 새로 잡고(옛 그대로), 감싸 쥠만이면 이미 있는 기준을 둔다.

        감싸 쥐는 동안에는 손목이 내려가 있어서, 그때 새로 잡으면 물체 높이를 못 재는 녹화에서 손을 뺄 때
        손목 +3cm 들기가 새로 생긴다(12-07 텀블러 2번 녹화에서 1건 확인).
        """
        if np.isfinite(wrist_h) and (by_pinch or not np.isfinite(self.grasp_wrist_h)):
            self.grasp_wrist_h = wrist_h

    def _approach_decreasing(self, t_s):
        """0.3초 이동평균 기울기가 감소(음수)인지 확인."""
        pts = [(t, d) for t, d in self.dist_hist if (t_s - t) <= APPROACH_SLOPE_S + 0.05]
        if len(pts) < 3:
            return False
        mid = len(pts) // 2
        m1 = float(np.mean([d for _, d in pts[:mid]]))
        m2 = float(np.mean([d for _, d in pts[mid:]]))
        return m2 < m1 - 1.0  # 최소 1mm 이상 가까워지는 추세

    def _pinch_grasped(self, t_s, obj_width):
        """엄지-검지 거리가 줄다가 0.2초 멈춤 + 폭 × 0.5 ~ 1.2 사이."""
        if not np.isfinite(obj_width) or obj_width <= 0:
            return False
        cur_pts = [(t, p) for t, p in self.pinch_hist if (t_s - t) <= PINCH_HOLD_S + 0.05]
        if len(cur_pts) < 2 or (cur_pts[-1][0] - cur_pts[0][0]) < PINCH_HOLD_S - 0.04:
            return False
        p_vals = [p for _, p in cur_pts]
        p_med = float(np.median(p_vals))
        if not (PINCH_LO_FRAC * obj_width <= p_med <= PINCH_HI_FRAC * obj_width):
            return False
        if (max(p_vals) - min(p_vals)) > PINCH_STABLE_MM * 2.0:
            return False
        # 앞 0.5초에 더 넓었던 적이 있거나 이미 좁혀진 상태
        older = [p for t, p in self.pinch_hist if PINCH_HOLD_S < (t_s - t) <= 0.8]
        if older and max(older) > p_med + 3.0:
            return True
        # 이미 손가락이 오므려져 0.2초 유지된 경우(접촉 상태에서 손가락 좁힘)도 인정
        return len(older) == 0 or (max(older) >= p_med - 2.0)

    def step(self, objs, lms_uv, depth_mm, K, plane, cam_ts_ms, is_new_hand=True, frame_idx=None, preferred_idx=None):
        """프레임 1개를 처리하고 F4·F5 결과 dict를 돌려준다."""
        if frame_idx is None:
            frame_idx = self.frame_count
        self.frame_count += 1
        t_s = float(cam_ts_ms) / 1000.0
        fx = float(K[0])

        # 1. 물체 선택 (4-2 IoU 추종)
        obj = self.selector.pick(
            objs, t_s, frame_idx=frame_idx,
            last_wrist_3d=self.last_wrist_3d, last_hand_t=self.last_hand_t,
            preferred_idx=preferred_idx,
        )
        obj_z = float(obj["z_mm"]) if (obj is not None and obj.get("z_mm") and obj["z_mm"] > 0) else np.nan
        obj_pos = (np.asarray(obj["xyz"], dtype=np.float64)
                   if (obj is not None and obj.get("xyz") and all(c is not None and np.isfinite(c) for c in obj["xyz"]))
                   else None)
        obj_h = object_box_height(depth_mm, obj["box"], K, plane) if obj is not None else np.nan

        # 2. 추적 박스·기준 깊이 선택
        use_box = obj["box"] if obj is not None else self.track_box
        ref_z = self.ref["z"] if self.ref is not None else (obj_z if np.isfinite(obj_z) else self.track_z)
        thick = (self.ref["thick"] if self.ref is not None else
                 (OBJECT_THICK_MM.get(obj["cls"], (obj["box"][2] - obj["box"][0]) * ref_z / fx)
                  if (obj is not None and np.isfinite(ref_z)) else 85.0))

        # 3. F4 손 3D·가려짐 추출
        hand_f4 = extract_hand_f4(lms_uv, depth_mm, K, plane=plane, box=use_box, ref_z=ref_z, thick=thick)
        hand_on = hand_f4 is not None
        if hand_on:
            self.seen_hand = True
            self.last_hand_t = t_s
            if hand_f4["wrist_3d"] is not None:
                self.last_wrist_3d = hand_f4["wrist_3d"]

        # 4. 쉴 때 기준 갱신 (4-2)
        self._update_rest_baseline(obj, hand_f4, t_s, frame_idx, fx, obj_h, obj_pos)

        # 물체 추적 유지 (손이 가리기 전/다 보일 때)
        vis = False
        if obj is not None and self.ref is not None:
            area = max(obj["box"][2] - obj["box"][0], 0.0) * max(obj["box"][3] - obj["box"][1], 0.0)
            vis = area >= FULL_FRAC * self.ref["area"]
        if obj is not None and (self.state not in HOLD_STATES or vis):
            self.track_box = list(obj["box"])
            if np.isfinite(obj_z):
                self.track_z = obj_z
            if obj_pos is not None:
                self.track_pos = obj_pos.copy()

        # 기준이 방금 잡혔으면 그 ref로 hand_f4 재계산 (닿음 범위 일관성)
        if self.ref is not None and hand_on:
            use_box = obj["box"] if (obj is not None and vis) else (self.track_box or (obj["box"] if obj else self.ref["box"]))
            hand_f4 = extract_hand_f4(lms_uv, depth_mm, K, plane=plane, box=use_box, ref_z=self.ref["z"], thick=self.ref["thick"])

        # 이력 업데이트 (새 손 결과일 때)
        if hand_on and is_new_hand:
            if hand_f4["index_d3_mm"] is not None:
                self.dist_hist.append((t_s, hand_f4["index_d3_mm"]))
            if hand_f4["pinch_mm"] is not None:
                self.pinch_hist.append((t_s, hand_f4["pinch_mm"]))
            while self.dist_hist and (t_s - self.dist_hist[0][0]) > 1.0:
                self.dist_hist.popleft()
            while self.pinch_hist and (t_s - self.pinch_hist[0][0]) > 1.0:
                self.pinch_hist.popleft()

        # E0 / E1 단순 사다리 모드
        if self.mode == "E0":
            target = "잡기" if (hand_on and use_box is not None and boxes_overlap(hand_f4["hand_box"], use_box)) else "없음"
            self._enter(target, t_s, cam_ts_ms, frame_idx, "E0 2D 박스 겹침")
            return self._pack(obj, hand_f4, np.nan, vis)

        if self.mode == "E1":
            d3 = hand_f4["d3_mm"] if hand_on else None
            if d3 is None:
                target = "없음"
            elif d3 < NEAR_MM:
                target = "잡기"
            elif d3 < APPROACH_MM:
                target = "접근"
            else:
                target = "없음"
            self._enter(target, t_s, cam_ts_ms, frame_idx, "E1 손끝 3D 거리")
            return self._pack(obj, hand_f4, np.nan, vis)

        # ---------- E2 (기획서 4절 · 4-1 · 4-2 전체 상태 기계) ----------
        if self.ref is None:
            self.no_ref_frames += 1
            return self._pack(obj, hand_f4, np.nan, vis)

        lift_obj = (obj_h - self.ref["h"]) if (np.isfinite(obj_h) and np.isfinite(self.ref["h"])) else np.nan
        wrist_h = hand_f4["wrist_h_mm"] if (hand_on and hand_f4["wrist_h_mm"] is not None) else np.nan
        wrist_lift = (wrist_h - self.grasp_wrist_h) if (np.isfinite(wrist_h) and np.isfinite(self.grasp_wrist_h)) else np.nan
        best_lift = max([x for x in (lift_obj, wrist_lift) if np.isfinite(x)], default=np.nan)

        # 들림·낮음 근거 (12-09 리허설 수정): 물체 높이를 잴 수 있으면 물체 높이만 본다.
        # 손목은 물체가 그대로인데도 쥐는 동안 3cm 넘게 올라간다(기존 녹화 6판, 물체 높이를 잰 쥠 24건 중 17건) → 물체 높이를
        # OBJ_BLIND_S 넘게 못 잴 때(가려짐·평면 없음)만 손목 높이로 대신한다. 한 번에 한 신호만 써서 들기↔내려놓음 왕복을 막는다.
        if np.isfinite(lift_obj):
            self.obj_h_last_t = t_s
            lifted_now, low_now, lift_src = bool(lift_obj >= LIFT_MM), bool(lift_obj <= LOW_MM), "물체"
        elif np.isfinite(wrist_lift) and (self.obj_h_last_t is None or (t_s - self.obj_h_last_t) >= OBJ_BLIND_S - 1e-6):
            lifted_now, low_now, lift_src = bool(wrist_lift >= LIFT_MM), bool(wrist_lift <= LOW_MM), "손목(물체 높이 못 봄)"
        else:
            lifted_now, low_now, lift_src = False, False, ""
        # 물체 높이가 끊긴 지 OBJ_BLIND_S가 안 된 프레임: 들림도 낮음도 판단하지 않는다. 이때 대기 중인(디바운스) 들기·내려놓음을
        # 지우면 높이가 2~6프레임마다 끊길 때 끝내 확정되지 않으므로(검수 P2-1), 그 프레임은 건너뛰고 대기를 그대로 둔다.
        lift_gap = (not np.isfinite(lift_obj)) and self.obj_h_last_t is not None and (t_s - self.obj_h_last_t) < OBJ_BLIND_S - 1e-6
        hold_pend = bool(lift_gap and self.pend is not None and self.pend["state"] in ("들기", "내려놓음"))
        if self.cur_event is not None and np.isfinite(best_lift):
            self.cur_event["max_lift_mm"] = max(self.cur_event["max_lift_mm"], float(best_lift))

        d3 = hand_f4["d3_mm"] if hand_on else None
        idx_d3 = hand_f4["index_d3_mm"] if hand_on else None
        contact = bool(hand_on and hand_f4["contact"])
        both_out = bool(hand_on and hand_f4["both_out"])
        pinch_ok = bool(hand_on and self._pinch_grasped(t_s, self.ref["width"]))

        # 감싸 쥐기 (12-12): 새 손 결과마다 닿은 손끝 수를 본다. 손이 안 잡히면 처음부터 다시 센다.
        if not hand_on:
            self.wrap_since = None
        elif is_new_hand:
            if hand_f4["n_touch"] >= WRAP_TIPS:
                self.wrap_since = t_s if self.wrap_since is None else self.wrap_since
            else:
                self.wrap_since = None
        wrap_ok = bool(hand_on and self.wrap_since is not None and (t_s - self.wrap_since) >= WRAP_HOLD_S - 1e-6)
        grasp_ok = pinch_ok or wrap_ok
        grasp_why = "엄지-검지 오므림 0.2초" if pinch_ok else f"감싸 쥠(손끝 {WRAP_TIPS}개 이상 {WRAP_HOLD_S:g}초)"

        # 현재 검출된 물체 기준 3D 거리 (들어 올린 동안 ref_z와 어긋나는 오탐 방지, 내려놓음→놓기 규칙)
        d3_cur = d3
        if hand_on and obj is not None and np.isfinite(obj_z):
            h_cur = extract_hand_f4(lms_uv, depth_mm, K, plane=plane, box=obj["box"], ref_z=obj_z, thick=self.ref["thick"])
            if h_cur and h_cur["d3_mm"] is not None:
                d3_cur = h_cur["d3_mm"]

        # 마지막 손 근접 여부 기억 (손 숨음 쥠 판단용)
        if hand_on:
            near_d = d3_cur if d3_cur is not None else hand_f4["screen_mm"]
            self.last_hand_near_5 = bool(hand_f4["any_in_box"] or (near_d is not None and near_d <= NEAR_MM))
            self.last_hand_in_box = bool(hand_f4["any_in_box"])

        # ===== 상태별 전이 =====
        if self.state == "없음":
            self.lost_since = None
            if hand_on:
                if contact:
                    tgt = "잡기" if grasp_ok else "접촉"
                    why = "손 접촉" if (pinch_ok or not grasp_ok) else "손 접촉 → " + grasp_why
                    if self._try_debounced(tgt, t_s, cam_ts_ms, frame_idx, why, is_new_hand, needs_hand=True):
                        if tgt == "잡기":
                            self._set_grasp_wrist(wrist_h, pinch_ok)
                elif idx_d3 is not None and idx_d3 < APPROACH_MM and self._approach_decreasing(t_s):
                    self._try_debounced("접근", t_s, cam_ts_ms, frame_idx, "손 접근(<15cm, 감소)", is_new_hand, needs_hand=True)
                else:
                    self.pend = None

        elif self.state == "접근":
            if hand_on:
                self.lost_since = None
                self.hidden_contact_since = None
                if contact:
                    tgt = "잡기" if grasp_ok else "접촉"
                    why = "접근 → " + tgt if (pinch_ok or not grasp_ok) else "접근 → " + grasp_why
                    if self._try_debounced(tgt, t_s, cam_ts_ms, frame_idx, why, is_new_hand, needs_hand=True):
                        if tgt == "잡기":
                            self._set_grasp_wrist(wrist_h, pinch_ok)
                elif d3 is not None and d3 > LEAVE_APPROACH_MM:
                    self.pend = None
                    self.far20_since = t_s if self.far20_since is None else self.far20_since
                    if (t_s - self.far20_since) >= LEAVE_APPROACH_S - 1e-6:
                        self._enter("없음", t_s, cam_ts_ms, frame_idx, "접근 이탈(>20cm 0.3초)")
                else:
                    self.far20_since = None
                    self.pend = None
            else:
                self.far20_since = None
                # 손이 물체 박스 안·5cm 안에서 사라지고 0.3초 안에 물체 가림/이동 → 접촉(손 숨음)
                moved_or_occ = (not vis) or (
                    obj_pos is not None and self.track_pos is not None and
                    float(np.linalg.norm(obj_pos - self.track_pos)) > MOVE_MM
                )
                if self.last_hand_near_5 and moved_or_occ:
                    self.hidden_contact_since = t_s if self.hidden_contact_since is None else self.hidden_contact_since
                    if (t_s - self.hidden_contact_since) <= 0.3 + 1e-6:
                        if self._try_debounced("접촉", t_s, cam_ts_ms, frame_idx, "손 가려짐 접촉", False, needs_hand=False):
                            self.hide = {"t0": t_s, "ref_pos": obj_pos, "ref_vis": vis, "still": t_s}
                else:
                    self.lost_since = t_s if self.lost_since is None else self.lost_since
                    if (t_s - self.lost_since) >= GONE_S - 1e-6:
                        self._enter("없음", t_s, cam_ts_ms, frame_idx, "손 안 보임 0.5초")

        elif self.state in HOLD_STATES:
            # --- 손 보임 vs 손 숨음 ---
            if hand_on:
                # 4-1: 손 숨음 쥠에서 손이 다시 잡힘 → 처음 두 손 결과에서 둘 다 >8cm이면 놓기
                if self.hide is not None or self.lost_since is not None:
                    self.reap_left = 2
                    self.reap_far_run = 0
                    self.reap_first_ts = None
                    self.reap_first_frame = None
                self.hide = None
                self.lost_since = None

                if self.reap_left > 0 and is_new_hand:
                    # 현재 물체 박스가 있으면 그 박스로, 없으면 추적 박스·기준 깊이로 3D 거리
                    d_chk = d3
                    if obj is not None and np.isfinite(obj_z):
                        h_chk = extract_hand_f4(lms_uv, depth_mm, K, plane=plane, box=obj["box"], ref_z=obj_z, thick=self.ref["thick"])
                        if h_chk and h_chk["d3_mm"] is not None:
                            d_chk = h_chk["d3_mm"]
                    if d_chk is not None and d_chk > FAR_MM:
                        if self.reap_far_run == 0:
                            self.reap_first_ts = cam_ts_ms
                            self.reap_first_frame = frame_idx
                        self.reap_far_run += 1
                    else:
                        self.reap_far_run = 0
                    self.reap_left -= 1
                    if self.reap_far_run >= 2:
                        self._enter("놓기", t_s, cam_ts_ms, frame_idx, "다시 잡힌 손 >8cm (결과 2개)",
                                    rec_ts_ms=self.reap_first_ts, rec_frame=self.reap_first_frame)
                        self.last_hand_out = both_out
                        return self._pack(obj, hand_f4, lift_obj, vis)

                # --- 손이 보일 때 상태별 규칙 ---
                if hold_pend:
                    pass  # 물체 높이가 잠깐 끊김: 대기 중인 들기·내려놓음 유지, 이 프레임은 판단하지 않음
                elif self.state == "접촉":
                    if not np.isfinite(self.grasp_wrist_h) and np.isfinite(wrist_h):
                        self.grasp_wrist_h = wrist_h
                    if lifted_now:
                        self._try_debounced("들기", t_s, cam_ts_ms, frame_idx, lift_src + " 높이 +3cm(접촉→들기)", is_new_hand, needs_hand=False)
                    elif contact and grasp_ok:
                        if self._try_debounced("잡기", t_s, cam_ts_ms, frame_idx, grasp_why, is_new_hand, needs_hand=True):
                            self._set_grasp_wrist(wrist_h, pinch_ok)
                    elif both_out:
                        self.pend = None
                        self.out_since = t_s if self.out_since is None else self.out_since
                        if (t_s - self.out_since) >= CONTACT_OUT_S - 1e-6:
                            self._enter("접근", t_s, cam_ts_ms, frame_idx, "박스 밖+깊이 밖 0.3초")
                    else:
                        self.out_since = None
                        self.pend = None

                elif self.state == "잡기":
                    if not np.isfinite(self.grasp_wrist_h) and np.isfinite(wrist_h):
                        self.grasp_wrist_h = wrist_h
                    if lifted_now:
                        self._try_debounced("들기", t_s, cam_ts_ms, frame_idx, lift_src + " 높이 +3cm", is_new_hand, needs_hand=False)
                    elif d3_cur is not None and d3_cur > FAR_MM:
                        self._try_debounced("놓기", t_s, cam_ts_ms, frame_idx, "안 들고 놓기(>8cm)", is_new_hand, needs_hand=True)
                    elif both_out:
                        self.pend = None
                        self.out_since = t_s if self.out_since is None else self.out_since
                        if (t_s - self.out_since) >= CONTACT_OUT_S - 1e-6:
                            self._enter("놓기", t_s, cam_ts_ms, frame_idx, "잡기 이탈(박스+깊이 밖 0.3초)")
                    elif hand_f4["pinch_mm"] is not None and hand_f4["pinch_mm"] > PINCH_OPEN_FRAC * self.ref["width"]:
                        self.out_since = None
                        self._try_debounced("접촉", t_s, cam_ts_ms, frame_idx, "손 벌어짐(>폭×1.5)", is_new_hand, needs_hand=True)
                    else:
                        self.out_since = None
                        self.pend = None

                elif self.state == "들기":
                    if low_now:
                        self._try_debounced("내려놓음", t_s, cam_ts_ms, frame_idx, lift_src + " 높이 +1.5cm 이하", is_new_hand, needs_hand=False)
                    elif both_out and (not np.isfinite(lift_obj) or lift_obj <= LOW_MM):
                        self.out_since = t_s if self.out_since is None else self.out_since
                        if (t_s - self.out_since) >= CONTACT_OUT_S - 1e-6:
                            self._enter("놓기", t_s, cam_ts_ms, frame_idx, "들기 후 손 이탈 0.3초")
                    else:
                        self.out_since = None
                        self.pend = None

                elif self.state == "내려놓음":
                    if d3_cur is not None and d3_cur >= FAR_MM:
                        self._try_debounced("놓기", t_s, cam_ts_ms, frame_idx, "물체에서 ≥8cm 멀어짐", is_new_hand, needs_hand=True)
                    elif both_out:
                        self.out_since = t_s if self.out_since is None else self.out_since
                        if (t_s - self.out_since) >= CONTACT_OUT_S - 1e-6:
                            self._enter("놓기", t_s, cam_ts_ms, frame_idx, "내려놓음 후 박스+깊이 밖 0.3초")
                    elif lifted_now:
                        self.out_since = None
                        self._try_debounced("들기", t_s, cam_ts_ms, frame_idx, "다시 들어 올림(" + lift_src + " +3cm)", is_new_hand, needs_hand=False)
                    else:
                        self.out_since = None
                        self.pend = None

                self.last_hand_out = both_out

            else:
                # --- 손이 안 잡힘: 손 숨음 쥠 (기획서 4절 1~4) ---
                self.out_since = None
                self.pend = None
                if self.cur_event is not None:
                    self.cur_event["hidden_frames"] += 1
                if self.hide is None:
                    if not self.last_hand_out or self.last_hand_near_5:
                        self.hide = {"t0": t_s, "ref_pos": obj_pos, "ref_vis": vis, "still": t_s}
                    else:
                        if self.lost_since is None:
                            self.lost_since, self.lost_ts, self.lost_frame = t_s, cam_ts_ms, frame_idx
                        if (t_s - self.lost_since) >= GONE_S - 1e-6:
                            # 12-09 리허설 수정: 쥐었던(잡기·들기) 사건에서 손이 물체 밖으로 나간 채 사라졌고
                            # 물체는 보이며 들려 있지 않으면 놓은 것이다 → "없음"으로 바로 가지 않고 놓기를 찍는다.
                            # 시각은 손이 사라지기 시작한 프레임. 접촉만 한 사건, 물체가 안 보이거나 떠 있는 경우는 그대로 없음.
                            grasped = self.cur_event is not None and any(
                                st in ("잡기", "들기") for st in self.cur_event["states"])
                            obj_rest = obj is not None and (not np.isfinite(lift_obj) or lift_obj <= LOW_MM)
                            if grasped and obj_rest:
                                self._enter("놓기", t_s, cam_ts_ms, frame_idx, "쥔 뒤 손 물체 밖인 채 사라짐 0.5초 → 놓기",
                                            rec_ts_ms=self.lost_ts, rec_frame=self.lost_frame)
                            else:
                                self._enter("없음", t_s, cam_ts_ms, frame_idx, "손 물체 밖인 채 사라짐 0.5초")
                if self.hide is not None:
                    moved = (
                        vis != self.hide["ref_vis"]
                        or ((obj_pos is None) != (self.hide["ref_pos"] is None))
                        or (obj_pos is not None and self.hide["ref_pos"] is not None
                            and float(np.linalg.norm(obj_pos - self.hide["ref_pos"])) > MOVE_MM)
                    )
                    if moved:
                        self.hide = {"t0": t_s, "ref_pos": obj_pos, "ref_vis": vis, "still": t_s}

                    low = np.isfinite(lift_obj) and lift_obj <= LOW_MM
                    high = np.isfinite(lift_obj) and lift_obj >= LIFT_MM

                    # 손 숨은 동안 물체 F2 높이로 들기/내려놓음 갱신
                    if self.state in ("접촉", "잡기") and high:
                        self._enter("들기", t_s, cam_ts_ms, frame_idx, "손 숨음 중 물체 높이 +3cm")
                    elif self.state == "들기" and low:
                        self._enter("내려놓음", t_s, cam_ts_ms, frame_idx, "손 숨음 중 물체 높이 ≤+1.5cm")

                    # 손 숨음 쥠 끝나는 조건 (기획서 3번)
                    if obj is None and (t_s - self.hide["t0"]) >= HIDE_S - 1e-6:
                        self._enter("없음", t_s, cam_ts_ms, frame_idx, "손과 물체 2.0초 안 보임 → 없음")
                    elif vis and low and (t_s - self.hide["still"]) >= STILL_S - 1e-6:
                        self._enter("놓기", t_s, cam_ts_ms, frame_idx, "물체 1.0초 정지+다 보임+낮음 → 놓기")
                    elif low and (t_s - self.hide["t0"]) >= HIDE_S - 1e-6:
                        self._enter("놓기", t_s, cam_ts_ms, frame_idx, "2.0초 변화 없음+낮음 → 놓기")
                    # 높이가 +1.5cm보다 높은 채 멈춤 → 쥠(들기) 유지 (놓기로 안 감)

        elif self.state == "놓기":
            if hand_on and contact:
                self._try_debounced("접촉", t_s, cam_ts_ms, frame_idx, "놓기 직후 재접촉", is_new_hand, needs_hand=True)
            elif self.release_since is not None and (t_s - self.release_since) >= RELEASE_DONE_S - 1e-6:
                self._enter("없음", t_s, cam_ts_ms, frame_idx, "놓기 0.5초 경과")

        return self._pack(obj, hand_f4, lift_obj, vis)

    def finish(self, last_frame, last_cam_ts_ms):
        """녹화 끝날 때 열려 있는 쥠 사건을 닫아 기록한다."""
        if self.cur_event is not None:
            self.cur_event["end_frame"] = last_frame + 1
            self.cur_event["end_cam_ts_ms"] = round(float(last_cam_ts_ms), 3)
            self.cur_event["end_state"] = self.state
            self.cur_event["why_end"] = "녹화 끝"
            self.events.append(self.cur_event)
            self.cur_event = None

    def _pack(self, obj, hand_f4, lift_obj, vis):
        return {
            "mode": self.mode,
            "state": self.state,
            "hidden_hold": self.hide is not None,
            "ref_ready": self.ref is not None,
            "ref": ({
                "cls": self.ref["cls"], "z_mm": round(self.ref["z"], 1),
                "thick_mm": round(self.ref["thick"], 1), "width_mm": round(self.ref["width"], 1),
                "h_mm": None if not np.isfinite(self.ref["h"]) else round(self.ref["h"], 1),
            } if self.ref else None),
            "target_cls": obj["cls"] if obj else (self.ref["cls"] if self.ref else None),
            "obj_visible": bool(vis),
            "obj_lift_mm": None if not np.isfinite(lift_obj) else round(float(lift_obj), 1),
            "hand": hand_f4,
            "n_events": len(self.events) + (1 if self.cur_event is not None else 0),
        }


# ---------- MediaPipe 자식 프로세스 (Jetson ~/vision/.mp_legacy) ----------
def _make_mp_hands(legacy_dir, complexity=0, det_conf=0.5, track_conf=0.5):
    if legacy_dir and os.path.isdir(legacy_dir) and legacy_dir not in sys.path:
        sys.path.insert(0, legacy_dir)
    import mediapipe as mp
    if not hasattr(mp, "solutions"):
        raise RuntimeError(f"legacy mediapipe.solutions를 못 찾음: {mp.__file__}")
    h = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=1, model_complexity=complexity,
        min_detection_confidence=det_conf, min_tracking_confidence=track_conf,
    )
    for _ in range(3):
        h.process(np.zeros((480, 640, 3), np.uint8))
    return h, {"mediapipe": mp.__version__, "path": os.path.dirname(mp.__file__), "pid": os.getpid()}


def _hand_proc_main(conn, legacy_dir, complexity, det_conf, track_conf):
    try:
        h, info = _make_mp_hands(legacy_dir, complexity, det_conf, track_conf)
        conn.send({"ok": True, "info": info})
    except Exception as e:  # noqa: BLE001
        conn.send({"ok": False, "error": str(e)})
        return
    try:
        while True:
            msg = conn.recv()
            if msg is None:
                break
            fid, bgr = msg
            t0 = time.perf_counter()
            r = h.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            ms = (time.perf_counter() - t0) * 1000.0
            if not r.multi_hand_landmarks:
                conn.send((fid, None, None, ms))
            else:
                hh, ww = bgr.shape[:2]
                score = float(r.multi_handedness[0].classification[0].score) if r.multi_handedness else None
                uv = [(lm.x * ww, lm.y * hh) for lm in r.multi_hand_landmarks[0].landmark]
                conn.send((fid, uv, score, ms))
    finally:
        h.close()


class HandWorker:
    """별도 프로세스로 MediaPipe Hands(complexity 0)를 돌린다 (GIL 분리, YOLO와 나란히 실행)."""

    def __init__(self, legacy_dir=None, complexity=0, det_conf=0.5, track_conf=0.5):
        if legacy_dir is None:
            legacy_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mp_legacy")
        ctx = mpc.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_hand_proc_main, args=(child, legacy_dir, complexity, det_conf, track_conf), daemon=True)
        self.proc.start()
        init = self.conn.recv()
        if not init.get("ok"):
            self.proc.join(3)
            raise RuntimeError(init.get("error", "MediaPipe 손 추적 시작 실패"))
        self.info = init["info"]
        self.busy = False
        self.pending_fid = None

    def submit(self, fid, bgr):
        """비동기 제출 (이미 바쁘면 건너뜀 → 큐 적체 방지)."""
        if self.busy:
            return False
        self.conn.send((fid, bgr))
        self.busy = True
        self.pending_fid = fid
        return True

    def poll_result(self, timeout_s=0.0):
        """도착한 결과가 있으면 (fid, lms_uv, score, hand_ms), 없으면 None."""
        if not self.busy:
            return None
        if not self.conn.poll(timeout_s):
            return None
        res = self.conn.recv()
        self.busy = False
        self.pending_fid = None
        return res

    def submit_and_wait(self, fid, bgr, timeout_s=0.5):
        """오프라인 평가용 동기 호출."""
        self.conn.send((fid, bgr))
        self.busy = True
        self.pending_fid = fid
        return self.poll_result(timeout_s=timeout_s)

    def close(self):
        try:
            self.conn.send(None)
        except Exception:  # noqa: BLE001
            pass
        self.proc.join(3)
        if self.proc.is_alive():
            self.proc.terminate()

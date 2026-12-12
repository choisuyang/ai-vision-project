# -*- coding: utf-8 -*-
"""로봇팔 관점 잡기 전 단계 MVP-1 분석 (PC, 읽기만) — AI 비전 프로젝트. 수정 2회차.

기준 문서: 01 기획/2026-12-10 로봇팔 관점 잡기 전 단계 기획.md (sha1 c8d352c1b3). 절 번호는 그 노트의 것이다.
입력(읽기만): 판마다 _f6.jsonl + 같은 이름 .json + 같은 이름 .db3(깊이 프레임만 읽음), 정답 닿음 시각 gt csv 2개.
출력: --out 폴더에 표(csv), 요약(json, txt), 그래프(png). 그림(컬러·깊이 프레임)은 저장하지 않는다.
      입력 파일과 Jetson, F5 판정, 채점 코드는 건드리지 않는다.
실행: python -X utf8 pregrasp_mvp1.py --out <폴더>   (또는 PYTHONIOENCODING=utf-8)

정의 (기획 노트 그대로)
  3-1 TCP = 엄지 끝(4)·검지 끝(8) 3D 점의 가운데. 둘 다 "보임"이고 thumb_3d·index_3d가 있는 줄만. 3D 벌림 = |thumb_3d − index_3d|.
      묵은 손 줄: 앞 손 줄과 손목·엄지·검지의 화소 방향(x/z, y/z) 차가 모두 0.35화소 안이면 묵은 줄. 1~4번 값과 잡음 바닥에서 뺀다.
      문턱 근처 줄 수는 0.25~0.45화소 한 범위로 센다.
  3-2 물체 겉면 모형, 작업대 평면 좌표 (ex, ey, n).
      텀블러 = 세운 원기둥 r 42.5, 높이 160. 거리 = √(max(ρ−42.5,0)² + max(z−160,0)²), 안이면 0.
      상자 눕힘 = 바닥 115×95 높이 40, 상자 옆세움 = 바닥 115×40 높이 95, 마우스 = 바닥 79×120 높이 78.5. 긴 변 방향 = grip_deg − 90.
      미는 양 = min(긴 반/|cosθ|, 짧은 반/|sinθ|) (텀블러는 42.5).
      민다/안 민다 (수정 2회차): 판마다 손이 없는 쉬는 구간의 물체 깊이 점에 두 모형(미는 모형, 안 미는 모형)을 대 보고
      맞춤 오차 = |부호 있는 거리|의 중앙값이 작은 쪽을 고른다. 윗면 15 mm 규칙은 민감도 표에만 남긴다.
  3-2-1 상자 자세는 판별 입력표(POSE_TABLE)가 기준. 쉴 때 앞면 점 높이 60 mm로 교차 확인하고 다르면 경고. 표에 없는 판은 높이로 가른다.
  3-3 턱 각도 차 = 엄지→검지 선을 평면에 눌러 0~180°로 접은 각과 grip_deg의 차.
      접근 고도각 α = asin(−v·n / |v|), v = 손목이 50 mm 통과 줄부터 도착 줄까지 움직인 벡터. α ≥ 45° 위.
      도착 줄이 없거나 통과 줄과 같으면 끝 줄 = F5 잡기 진입 직전의 새 손 줄. 그것도 없으면 "구간 없음".
  3-4 잡음 바닥 (수정 2회차) = 정답 닿음 ±0.1초 안 새 손 줄의 "0으로 자른 TCP–겉면 거리". ④ 도착이 문턱과 견주는 바로 그 값이다.
      도착 문턱 = max(10, p95)를 5 mm 단위로 올림. 세 물체를 모두 넣은 p95로 낸다. p95 > 50이면 1 cm 가설을 버린다.
      참고 표(문턱에 안 씀): 가까운 손끝의 부호 있는 거리(치우침, |x| p95, 흩어짐 p95 |x − 중앙값|),
      손끝별 원래 값(수정 1회차 정의, 정의 결함으로 대체함), 창에서 TCP가 0인 줄의 부호 있는 TCP 거리.
  3-5 가려짐 비율. 분모 = d3_mm ≤ 10 또는 hidden_hold인 첫 줄부터 마지막 줄까지 모든 줄.

이 스크립트가 정한 것 (기획에 없어서 정함, 노트에 적음)
  B. 구간: 손 없고 대상이 보이는 줄이 1초 넘게 이어진 곳을 "쉬는 구간"으로 보고, 그 사이를 한 구간(접근 한 번)으로 본다.
     물체 모형은 쉬는 구간마다 다시 잡는다 (처음 구간은 처음 3초, 뒤 구간은 0.5초 뒤부터 3초).
     판 값 = 기준 시각(닿기 전)이 든 구간, 없으면 50 mm 통과가 있는 첫 구간, 그것도 없으면 손이 있는 첫 구간.
  D. 가려짐 세 갈래가 겹치면 ⓑ 깊이없음을 먼저 센다. 겹친 줄 수를 따로 적는다.
  F. 부호 있는 거리의 안쪽 깊이는 옆면·윗면까지의 가장 가까운 거리다 (바닥면은 작업대라 세지 않는다).
  G. 손이 멈춘 구간의 흔들림은 부호 있는 TCP 거리로 잰다 (0으로 자르면 안쪽에서 흔들림이 0이 되므로).
  H. 깊이 점 (수정 2회차): 기획은 objects[].xyz라고 적었지만 그 점은 모형을 세우는 점 자체라 미는 모형에 늘 0으로 맞는다
     (가를 수 없음, 표에 xyz 오차로 같이 적음). 그래서 검수자가 쓴 것과 같이 .db3 깊이 프레임의 물체 점을 쓴다:
     모형을 잡는 쉬는 구간 창에서 깊이 프레임을 고르게 5장까지 뽑고, 깊이 화소를 컬러 카메라 좌표로 옮긴 뒤(Color_0/tf/ref_0, 회전은 열 우선)
     작업대 위 10 mm 넘는 화소 가운데 앞면 점(xyz)에 가장 가까운 화소와 이어진 덩어리를 물체 점으로 본다 (앞면 점에서 물체 대각선 + 30 mm 안만).
     점이 200개 안 되면 맞추지 않고 15 mm 규칙으로 돌아가 경고를 적는다.
  I. "로봇이 못 잡는 방향(긴 변 양 끝)": 상자 판 가운데 4번 값 |턱 − grip_deg|가 45°를 넘고 그 방향 물체 길이(긴 변 115)가 그리퍼 최대 벌림 100 mm를 넘는 판.
     마우스는 표시하지 않고 45°를 넘는 판 수만 적는다 (평가 1은 상자만 보고, 둥근 마우스의 grip_deg는 따로 확인된 값이 아니다).
  J. 맞춤 오차가 같으면 밀지 않는 쪽. 검수자가 권한 다른 기준(부호 있는 거리 중앙값이 0에 가까운 쪽)으로 갈리는 모형 수를 같이 적는다.
"""
import argparse
import collections
import csv
import glob
import io
import json
import math
import os
import sys

import numpy as np

PLAN_SHA1 = "c8d352c1b3"
TOL_S = 0.3              # score_demo20.py 규칙: 두 표시가 0.3초 안이면 평균, 넘으면 뺌
STALE_PX = 0.35          # 앞 줄과 화소 방향 차가 이 값(화소) 안이면 같은 손 결과
REST_S = 1.0             # 쉬는 구간 최소 길이
FIRST_S = 3.0            # 처음 3초
SETTLE_S = 0.5           # 뒤 쉬는 구간에서 EMA가 가라앉기를 기다리는 시간
PASS_MM = 50.0           # ② 준비 자리 통과
JAW_OK_DEG = 10.0        # ③
ARRIVE_MIN_MM = 10.0     # ④ 도착 문턱 하한 (가설)
NEAR_MM = 30.0           # 4번 값: 닿기 전 30 mm 안
LIFT_MM = 30.0           # ⑥
ALPHA_TOP_DEG = 45.0
MOVE_MIN_MM = 20.0
NOISE_WIN_S = 0.1
STILL_S = 0.5
STILL_MM = 5.0
EMPTY_HAND_S = 1.0
STATIC_MM = 30.0
OPEN_MAX_MM = 100.0      # 2지 평행 그리퍼 최대 벌림
READY_ADD_MM = 20.0      # 준비 벌림 = min(닫는 폭 + 20, 100)
TOP_PT_MM = 15.0         # (민감도 표용) 앞면 점 높이 ≥ 모형 높이 − 15 → 윗면 점으로 보고 밀지 않는 예전 규칙
PUSH_MODES = ("fit", "always", "never", "rule15")
PUSH_KO = {"fit": "맞춤으로 고름", "always": "늘 밂", "never": "늘 안 밂", "rule15": "15 mm 규칙"}
FIT_FRAMES = 5           # 정한 것 H: 쉬는 구간 창에서 뽑는 깊이 프레임 수
FIT_MIN_H_MM = 10.0      # 작업대 위 이 높이를 넘는 화소만 물체 후보
FIT_MARGIN_MM = 30.0     # 앞면 점에서 물체 대각선 + 이 값 안
FIT_MIN_PTS = 200        # 이보다 적으면 맞추지 않음
FIT_MAX_PTS = 3000       # 프레임마다 쓰는 점 수 상한 (고르게 솎음)
PX_NEAR = (0.25, 0.45)   # 묵은 줄 문턱 근처 범위(화소)
JAW_CROSS_DEG = 45.0     # 정한 것 I
POSE_SPLIT_MM = 60.0     # 상자 자세 교차 확인
TUMBLER_H_MM = 160.0     # 12-10 주인 실측
CLS_ALIAS = {"thumbler": "tumbler"}
COLORS = {"tumbler": "#257de0", "box": "#f47230", "mouse": "#00b894"}
KO = {"tumbler": "텀블러", "box": "상자", "mouse": "마우스"}
LYING, SIDE = "눕힘", "옆세움"
POSE_TABLE = {            # 3-2-1 판별 입력표 (PC .db3의 손 나오기 전 프레임으로 정함)
    "demo20_03_box": LYING, "demo20_05_box": LYING, "demo20_12_box_r2": LYING,
    "demo20_07_box": SIDE, "demo20_11_box": SIDE, "demo20_17_box": SIDE, "demo20_19_box": SIDE,
    "test01_box/P01": SIDE,
}


# ---------- 기하 ----------
def plane_axes(n):
    """f023.py와 같다: ex = 카메라 X축을 평면에 눌러 놓은 방향, ey = n × ex."""
    n = np.asarray(n, dtype=np.float64)
    ex = np.array([1.0, 0.0, 0.0]) - n[0] * n
    ex /= np.linalg.norm(ex)
    return ex, np.cross(n, ex)


def to_plane(p, plane):
    """카메라 좌표 점 → 평면 좌표 (ex 쪽, ey 쪽, 높이)."""
    n = np.asarray(plane["n"], dtype=np.float64)
    ex, ey = plane_axes(n)
    p = np.asarray(p, dtype=np.float64)
    return np.array([p @ ex, p @ ey, n @ p + float(plane["d"])])


def fold180(a):
    return float(a % 180.0)


def ang_diff180(a, b):
    """축 각도 차이 (−90, 90]. f023.py와 같다."""
    d = (a - b) % 180.0
    return d - 180.0 if d > 90.0 else d


def axis_median_deg(vals):
    """0~180°로 접힌 축 각도들의 중앙값 (원형 평균 둘레에서 편 뒤 중앙값)."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    a = np.radians(np.asarray(vals, dtype=np.float64) * 2.0)
    m = math.degrees(math.atan2(np.sin(a).mean(), np.cos(a).mean())) / 2.0
    dev = [ang_diff180(v, m) for v in vals]
    return fold180(m + float(np.median(dev)))


def box_pose(key, ref_h_mm, table=None):
    """3-2-1: 입력표가 기준. (자세, 근거, 경고 또는 None). 표에 없으면 높이 60 mm로 가른다."""
    table = POSE_TABLE if table is None else table
    by_h = LYING if ref_h_mm < POSE_SPLIT_MM else SIDE
    if key in table:
        warn = None if table[key] == by_h else f"입력표 {table[key]} ≠ 높이 {ref_h_mm:.1f} mm로 본 {by_h}"
        return table[key], "입력표", warn
    return by_h, f"높이 {POSE_SPLIT_MM:.0f} mm 규칙 (입력표에 없음)", None


def shape_of(cls, dims, pose=None, tumbler_h=TUMBLER_H_MM):
    """자세에 맞는 모형 치수: 긴 반, 짧은 반, 높이, 닫는 폭 (4절 표)."""
    d = dims[cls]
    if cls == "tumbler":
        r = float(d["diameter_mm"]) / 2.0
        return {"r": r, "h": tumbler_h, "close": 2.0 * r}
    if cls == "box":
        L, W, H = float(d["length_mm"]), float(d["width_mm"]), float(d["height_mm"])
        if pose == SIDE:                               # 긴 옆면 115×40이 바닥, 높이 95, 두께 쪽 40을 잡음
            return {"ha": L / 2.0, "hb": H / 2.0, "h": W, "close": H}
        return {"ha": L / 2.0, "hb": W / 2.0, "h": H, "close": W}
    return {"ha": float(d["length_mm"]) / 2.0, "hb": float(d["width_mm"]) / 2.0, "h": float(d["height_mm"]), "close": float(d["width_mm"])}


def ready_open(close_mm):
    return min(close_mm + READY_ADD_MM, OPEN_MAX_MM)


def push_amount(ha, hb, cos_t, sin_t):
    """시선이 직사각형 앞면을 뚫는 지점에서 중심까지의 거리 = min(긴 반/|cosθ|, 짧은 반/|sinθ|)."""
    a = ha / abs(cos_t) if abs(cos_t) > 1e-9 else float("inf")
    b = hb / abs(sin_t) if abs(sin_t) > 1e-9 else float("inf")
    return min(a, b)


def build_model(cls, xyz, grip_deg, plane, dims, pose=None, tumbler_h=TUMBLER_H_MM, push_mode="rule15"):
    """3-2 겉면 모형. xyz = 쉴 때 앞면 점(카메라 좌표) 중앙값, grip_deg = 쉴 때 중앙값.
    push_mode: "always" 밂, "never" 안 밂, "rule15" 윗면 15 mm 규칙(앞면 점이 윗면 점이면 안 밂)."""
    q = to_plane(xyz, plane)
    foot, ref_h = q[:2], float(q[2])
    ray = to_plane(np.asarray(xyz, dtype=np.float64) * 2.0, plane)[:2] - foot   # 카메라→xyz 시선을 평면에 눌러 놓은 방향
    s = ray / np.linalg.norm(ray)
    sh = shape_of(cls, dims, pose, tumbler_h)
    top_pt = sh["h"] is not None and ref_h >= sh["h"] - TOP_PT_MM
    do_push = {"always": True, "never": False}.get(push_mode, not top_pt)
    m = {"cls": cls, "h": sh["h"], "close": sh["close"], "ready_open": ready_open(sh["close"]), "pose": pose,
         "ref_h_mm": round(ref_h, 1), "top_pt": bool(top_pt), "pushed": bool(do_push), "grip_deg": grip_deg, "foot": foot}
    if cls == "tumbler":
        push = sh["r"] if do_push else 0.0
        m.update({"kind": "cyl", "r": sh["r"], "c": foot + push * s, "push_mm": push})
        return m
    if grip_deg is None:
        return None
    axis = math.radians(grip_deg - 90.0)                   # 긴 변 방향
    u = np.array([math.cos(axis), math.sin(axis)])
    w = np.array([-u[1], u[0]])
    push = push_amount(sh["ha"], sh["hb"], float(s @ u), float(s @ w)) if do_push else 0.0
    m.update({"kind": "box", "c": foot + push * s, "u": u, "w": w, "ha": sh["ha"], "hb": sh["hb"], "push_mm": push})
    return m


def signed_dist(p_plane, m):
    """평면 좌표 점과 모형 겉면의 부호 있는 거리. 밖 +, 안 − (안쪽 깊이는 옆면·윗면까지, 정한 것 F)."""
    rel = p_plane[:2] - m["c"]
    z = float(p_plane[2])
    if m["kind"] == "cyl":
        rho = float(np.linalg.norm(rel))
        if m["h"] is None:                                 # 높이 모름 → 옆 거리만
            return rho - m["r"]
        dr, dz = rho - m["r"], z - m["h"]
        if dr <= 0.0 and dz <= 0.0:
            return max(dr, dz)
        return math.sqrt(max(dr, 0.0) ** 2 + max(dz, 0.0) ** 2)
    da = abs(float(rel @ m["u"])) - m["ha"]
    db = abs(float(rel @ m["w"])) - m["hb"]
    dz = z - m["h"]
    if da <= 0.0 and db <= 0.0 and dz <= 0.0 and z >= 0.0:
        return max(da, db, dz)
    return math.sqrt(max(da, 0.0) ** 2 + max(db, 0.0) ** 2 + max(dz, -z, 0.0) ** 2)


def surface_dist(p_plane, m):
    """1~4번 값에 쓰는 최단 거리 (안쪽이면 0)."""
    return max(0.0, signed_dist(p_plane, m))


def fit_radius(m):
    """정한 것 H: 앞면 점에서 이 거리 안의 점만 물체 점으로 본다 (물체 바닥 대각선 + 30 mm)."""
    diag = 2.0 * m["r"] if m["kind"] == "cyl" else 2.0 * math.hypot(m["ha"], m["hb"])
    return diag + FIT_MARGIN_MM


def fit_error(pts, m):
    """맞춤 오차 = 점들과 모형 겉면 사이 |부호 있는 거리|의 중앙값. (오차, 부호 있는 거리 중앙값)"""
    sd = np.asarray([signed_dist(p, m) for p in pts], dtype=np.float64)
    return float(np.median(np.abs(sd))), float(np.median(sd))


def choose_push(m_push, m_no, pts):
    """3-2: 두 모형 가운데 맞춤 오차가 작은 쪽. 같으면 밀지 않는 쪽. (고른 모형, 기록)"""
    ep, sp = fit_error(pts, m_push)
    en, sn = fit_error(pts, m_no)
    m = m_push if ep < en else m_no
    return m, {"n_pts": int(len(pts)), "err_push": round(ep, 2), "err_nopush": round(en, 2),
               "sd_med_push": round(sp, 2), "sd_med_nopush": round(sn, 2), "chosen": "밂" if m is m_push else "안 밂"}


class DepthSource:
    """.db3(librealsense ROS2 bag, SQLite)의 깊이 프레임을 읽기 전용으로 열어 물체 점을 평면 좌표로 준다. 그림은 저장하지 않는다."""
    T_DEPTH = "/device_0/sensor_0/Depth_0/image/data"
    PNG = b"\x89PNG\r\n\x1a\n"

    def __init__(self, db3_path, plane):
        self.path, self.plane = db3_path, plane
        self.par, self.cache, self.last = None, {}, {}

    @staticmethod
    def _cdr(d):
        import struct
        n = struct.unpack_from("<I", d, 4)[0]
        return d[8:8 + n].rstrip(b"\x00").decode("utf-8", "replace")

    @staticmethod
    def _kv(s):
        return dict(x.split("=", 1) for x in s.split(";") if "=" in x)

    def _open(self):
        import sqlite3
        c = sqlite3.connect("file:" + self.path.replace("\\", "/") + "?mode=ro", uri=True)      # 읽기 전용
        if self.par is None:
            t = {name: tid for tid, name in c.execute("select id,name from topics")}
            dt = next(n for n in sorted(t) if n.startswith(self.T_DEPTH))
            one = lambda name: self._cdr(c.execute("select data from messages where topic_id=? order by id limit 1", (t[name],)).fetchone()[0])
            di = self._kv(one("/device_0/sensor_0/Depth_0/camera_info"))
            tf = self._kv(one("/device_0/sensor_1/Color_0/tf/ref_0"))
            ids = [i for (i,) in c.execute("select id from messages where topic_id=? order by id", (t[dt],))]
            ts = [float(self._kv(self._cdr(d))["timestamp"]) for (d,) in
                  c.execute("select data from messages where topic_id=? order by id", (t["/device_0/sensor_0/Depth_0/image/metadata"],))]
            k = min(len(ids), len(ts))
            self.par = {"ids": ids[:k], "ts": np.asarray(ts[:k]), "w": int(di["width"]), "h": int(di["height"]),
                        "fx": float(di["fx"]), "fy": float(di["fy"]), "ppx": float(di["ppx"]), "ppy": float(di["ppy"]),
                        "units": float(one("/device_0/sensor_0/option/Depth_Units/value")),
                        "R": np.array([float(x) for x in tf["rotation"].split(",")]).reshape(3, 3).T,   # 파일의 회전은 열 우선 (12-08 확인)
                        "T": np.array([float(x) for x in tf["translation"].split(",")]) * 1000.0}
        return c

    def _frame(self, c, mid):
        p = self.par
        d = c.execute("select data from messages where id=?", (mid,)).fetchone()[0]
        k = d.find(self.PNG)
        if k >= 0:
            import cv2
            return cv2.imdecode(np.frombuffer(d, np.uint8, offset=k), cv2.IMREAD_UNCHANGED)
        return np.frombuffer(d, dtype="<u2", offset=len(d) - p["w"] * p["h"] * 2).reshape(p["h"], p["w"])   # sensor_msgs/Image mono16

    def points(self, ts0_ms, ts1_ms, xyz, radius_mm):
        """[ts0, ts1] 창의 깊이 프레임(고르게 FIT_FRAMES장까지)에서 물체 점 → N×3 (평면 좌표). 없으면 None."""
        key = (round(ts0_ms, 1), round(ts1_ms, 1), tuple(round(float(x), 1) for x in xyz), round(radius_mm, 1))
        if key in self.cache:
            self.last = self.cache[key][1]
            return self.cache[key][0]
        c = self._open()
        try:
            p = self.par
            idx = np.nonzero((p["ts"] >= ts0_ms - 1e-6) & (p["ts"] <= ts1_ms + 1e-6))[0]
            n_win = int(len(idx))
            if len(idx) > FIT_FRAMES:
                idx = idx[np.unique(np.linspace(0, len(idx) - 1, FIT_FRAMES).round().astype(int))]
            n = np.asarray(self.plane["n"], dtype=np.float64)
            ex, ey = plane_axes(n)
            xyz = np.asarray(xyz, dtype=np.float64)
            foot = np.array([xyz @ ex, xyz @ ey])
            us, vs = np.meshgrid(np.arange(p["w"], dtype=np.float64), np.arange(p["h"], dtype=np.float64))
            out, used = [], 0
            for i in idx:
                z = self._frame(c, p["ids"][int(i)]).astype(np.float64) * p["units"] * 1000.0
                P = np.stack([(us - p["ppx"]) / p["fx"] * z, (vs - p["ppy"]) / p["fy"] * z, z], axis=-1) @ p["R"].T + p["T"]   # 깊이 → 컬러 카메라 좌표
                hgt = P @ n + float(self.plane["d"])
                above = (z > 0) & (hgt > FIT_MIN_H_MM)
                if not above.any():
                    continue
                d3 = np.where(above, np.linalg.norm(P - xyz, axis=-1), np.inf)
                seed = np.unravel_index(int(np.argmin(d3)), d3.shape)
                try:
                    import cv2
                    _, lab = cv2.connectedComponents(above.astype(np.uint8), connectivity=8)
                    blob = lab == lab[seed]
                except ImportError:
                    blob = above
                q = np.stack([P @ ex, P @ ey, hgt], axis=-1)
                sel = blob & (np.hypot(q[..., 0] - foot[0], q[..., 1] - foot[1]) <= radius_mm)
                pts = q[sel]
                if len(pts) > FIT_MAX_PTS:
                    pts = pts[np.linspace(0, len(pts) - 1, FIT_MAX_PTS).round().astype(int)]
                if len(pts):
                    out.append(pts)
                    used += 1
        finally:
            c.close()
        pts = np.vstack(out) if out else None
        self.last = {"frames": used, "frames_in_window": n_win}
        self.cache[key] = (pts, self.last)
        return pts


def jaw_deg(thumb, index, plane):
    """엄지→검지 3D 선을 평면에 눌러 (ex, ey) 각도, 0~180°."""
    v = to_plane(index, plane)[:2] - to_plane(thumb, plane)[:2]
    if float(np.linalg.norm(v)) < 1e-6:
        return None
    return fold180(math.degrees(math.atan2(v[1], v[0])))


def approach_alpha(w0, w1, plane):
    """3-3 고도각. (α 도, |v| mm)."""
    v = np.asarray(w1, dtype=np.float64) - np.asarray(w0, dtype=np.float64)
    L = float(np.linalg.norm(v))
    if L < 1e-9:
        return None, 0.0
    n = np.asarray(plane["n"], dtype=np.float64)
    return math.degrees(math.asin(max(-1.0, min(1.0, float(-(v @ n)) / L)))), L


# ---------- 읽기 ----------
def read_gt(paths):
    """gt csv 2개 → {scene: {"contact_ms": 평균 또는 None, "status": .., "gap_s": .., "has_lift": [..], "has_grasp": [..], "trial": ..}}"""
    per = []
    for p in paths:
        with io.open(p, encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(l for l in f if not l.startswith("#"))]
        per.append({r["scene_name"]: r for r in rows})
    out = {}
    for sc in per[0]:
        vals = []
        for d in per:
            r = d.get(sc)
            v = r.get("gt_contact_cam_ts_ms") if r else None
            vals.append(float(v) if v not in (None, "") else None)
        marked = [v is not None for v in vals]
        gap = None
        if not any(marked):
            status, t = "정답 없음", None
        elif not all(marked):
            status, t = "한쪽만 표시", None
        else:
            gap = (vals[1] - vals[0]) / 1000.0
            if abs(gap) > TOL_S + 1e-9:
                status, t = "표시 갈림", None
            else:
                status, t = "씀", sum(vals) / len(vals)
        out[sc] = {"contact_ms": t, "status": status, "gap_s": gap, "trial": per[0][sc]["trial_id"],
                   "has_lift": [int(d[sc]["gt_has_lift"]) for d in per if sc in d],
                   "has_grasp": [int(d[sc]["gt_has_grasp"]) for d in per if sc in d]}
    return out


def mark_fresh(lines):
    """3-1 묵은 손 줄. 각 줄에 fresh(True/False/None)와 px_diff(앞 손 줄과의 화소 차, 없으면 None)를 붙인다."""
    prev = None
    for l in lines:
        h = l["hand"]
        l["px_diff"] = None
        if not h:
            l["fresh"] = None
            prev = None
            continue
        cur = {}
        for k in ("wrist_3d", "thumb_3d", "index_3d"):
            p = h.get(k)
            if p and p[2]:
                cur[k] = (p[0] / p[2], p[1] / p[2])
        if prev is None:
            l["fresh"] = True
        else:
            common = [k for k in cur if k in prev]
            if not common:
                l["fresh"] = False if (not cur) else True      # 견줄 점이 없으면: 점이 하나도 없을 때만 묵은 줄
            else:
                l["px_diff"] = max(max(abs(cur[k][0] - prev[k][0]), abs(cur[k][1] - prev[k][1])) * l["_fx"] for k in common)
                l["fresh"] = l["px_diff"] > STALE_PX
        if cur:
            prev = {**(prev or {}), **cur} if l["fresh"] is False else cur
    return lines


def load_take(jsonl_path):
    meta_path = jsonl_path[:-len("_f6.jsonl")] + ".json"
    with io.open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    with io.open(jsonl_path, encoding="utf-8") as f:
        lines = [json.loads(x) for x in f if x.strip()]
    fx = float(meta["f0_plane"]["K"][0])
    for l in lines:
        l["_fx"] = fx
    mark_fresh(lines)
    return meta, lines


# ---------- 판 분석 ----------
def target_of(meta, lines, name_hint):
    seen = collections.Counter(o["cls"] for l in lines for o in l["objects"])
    tc = meta.get("f5_target_cls")
    how = "f5_target_cls"
    if tc is None:
        tc = seen.most_common(1)[0][0] if seen else None
        how = "objects[].cls 최빈값"
    hint = None
    low = name_hint.lower()
    for k in ("tumbler", "thumbler", "box", "mouse"):
        if k in low:
            hint = CLS_ALIAS.get(k, k)
            break
    return tc, how, hint, dict(seen)


def obj_of(line, cls):
    c = [o for o in line["objects"] if o["cls"] == cls and o.get("xyz")]
    return max(c, key=lambda o: o["conf"]) if c else None


def tip_ok(h, key3d, tip):
    return bool(h.get(key3d)) and (h.get("tips") or {}).get(tip) == "보임"


def analyze_take(name, group, meta, lines, gt, thr_mm=None, tumbler_h=TUMBLER_H_MM, pose_table=None, push_mode="rule15", depth=None):
    """한 판 → dict. thr_mm이 None이면 도착 문턱이 필요한 값은 비워 둔다 (잡음 바닥을 먼저 낼 때).
    push_mode "fit"이면 depth(DepthSource 같은 것: points(ts0_ms, ts1_ms, xyz, 반경) → 평면 좌표 점)로 민다/안 민다를 고른다."""
    plane = meta["f0_plane"]
    dims = meta["f45_config"]["object_dims_mm"]
    t0 = lines[0]["cam_ts_ms"]
    for l in lines:
        l["t"] = (l["cam_ts_ms"] - t0) / 1000.0
    cls, how, hint, seen = target_of(meta, lines, name)
    res = {"take": name, "group": group, "cls": cls, "target_how": how, "name_cls": hint,
           "name_match": (hint == cls) if hint else None, "cls_seen": seen, "n_lines": len(lines),
           "dur_s": round(lines[-1]["t"], 2), "episodes": [], "pts": [], "exclude": None, "warn": [],
           "noise": [], "noise_tcp": [], "noise_near": [], "noise_pair": [], "still": [], "pose": None, "pose_how": None, "measurable": True}
    hand_lines = [l for l in lines if l["hand"]]
    fresh_lines = [l for l in hand_lines if l["fresh"]]
    dts = np.diff([l["t"] for l in lines]) if len(lines) > 1 else np.array([0.05])
    med_dt = float(np.median(dts))
    res["n_hand"] = len(hand_lines)
    res["n_fresh"] = len(fresh_lines)
    res["hand_s"] = round(len(hand_lines) * med_dt, 2)
    span = (hand_lines[-1]["t"] - hand_lines[0]["t"]) if len(hand_lines) > 1 else 0.0
    res["fresh_per_s"] = round(len(fresh_lines) / span, 1) if span > 0.5 else None
    # 묵은 줄 교차 확인 재료
    pd = [l["px_diff"] for l in hand_lines if l["px_diff"] is not None]
    res["px_near_thr"] = sum(1 for x in pd if PX_NEAR[0] <= x <= PX_NEAR[1])
    res["px_pairs"] = len(pd)
    par = [(l["frame"] % 2, bool(l["fresh"])) for l in hand_lines if l.get("frame") is not None]
    agree = max(sum(1 for p, f in par if (p == k) == f) for k in (0, 1)) if par else 0
    res["parity_agree"], res["parity_n"] = agree, len(par)
    wr = [np.asarray(l["hand"]["wrist_3d"]) for l in fresh_lines if l["hand"].get("wrist_3d")]
    res["wrist_path_mm"] = round(float(sum(np.linalg.norm(b - a) for a, b in zip(wr, wr[1:]))), 1) if len(wr) > 1 else 0.0
    n_obj = sum(1 for l in lines if cls and obj_of(l, cls))
    # 대상 판 거르기 (5절, 연습 녹화만)
    if group != "demo20":
        if cls is None or n_obj == 0 or res["hand_s"] < EMPTY_HAND_S:
            res["exclude"] = "빈 녹화"
        elif res["wrist_path_mm"] < STATIC_MM:
            res["exclude"] = "정지 녹화"
    if cls is None or cls not in dims:
        res["exclude"] = res["exclude"] or "대상 없음"
        return res
    res["measurable"] = not (cls == "tumbler" and tumbler_h is None)

    # 쉬는 구간 (정한 것 B)
    rests, cur = [], None
    for i, l in enumerate(lines):
        if l["hand"] is None and obj_of(l, cls):
            cur = [i, i] if cur is None else [cur[0], i]
        elif l["hand"] is not None:
            if cur and lines[cur[1]]["t"] - lines[cur[0]]["t"] >= REST_S:
                rests.append(tuple(cur))
            cur = None
    if cur and lines[cur[1]]["t"] - lines[cur[0]]["t"] >= REST_S:
        rests.append(tuple(cur))
    models = []                                            # (적용 시작 줄, 모형, 근거)
    for k, (a, b) in enumerate(rests):
        ta = lines[a]["t"]
        if k == 0 and a == 0:
            sel = [l for l in lines[a:b + 1] if l["t"] <= FIRST_S]
            why = "처음 3초"
        else:
            sel = [l for l in lines[a:b + 1] if ta + SETTLE_S <= l["t"] <= ta + SETTLE_S + FIRST_S]
            why = f"쉬는 구간 {ta:.1f}초부터"
        objs = [obj_of(l, cls) for l in sel]
        objs = [o for o in objs if o]
        if not objs:
            continue
        xyz = np.median(np.asarray([o["xyz"] for o in objs], dtype=np.float64), axis=0)
        g = axis_median_deg([o.get("grip_deg") for o in objs])
        pose = None
        if cls == "box":
            pose, pose_how, warn = box_pose(name, float(to_plane(xyz, plane)[2]), pose_table)
            if warn:
                res["warn"].append(f"{why}: {warn}")
            if not models:
                res["pose"], res["pose_how"] = pose, pose_how
        m_rule = build_model(cls, xyz, g, plane, dims, pose, tumbler_h, "rule15")
        if m_rule is None:
            continue
        fit = {"how": PUSH_KO[push_mode], "rule15": "안 밂" if m_rule["top_pt"] else "밂"}
        if push_mode == "fit":
            m_push = build_model(cls, xyz, g, plane, dims, pose, tumbler_h, "always")
            m_no = build_model(cls, xyz, g, plane, dims, pose, tumbler_h, "never")
            pts = depth.points(sel[0]["cam_ts_ms"], sel[-1]["cam_ts_ms"], xyz, fit_radius(m_push)) if depth is not None else None
            if pts is None or len(pts) < FIT_MIN_PTS:
                m = m_rule
                fit["how"] = "깊이 점 없음 → 15 mm 규칙"
                fit["n_pts"] = 0 if pts is None else int(len(pts))
                res["warn"].append(f"{why}: 깊이 점 {fit['n_pts']}개 (최소 {FIT_MIN_PTS}) → 15 mm 규칙으로 정함")
            else:
                m, info = choose_push(m_push, m_no, pts)
                fit.update(info)
                fit["frames"] = getattr(depth, "last", {}).get("frames")
            xp = [to_plane(o["xyz"], plane) for o in objs]         # 기획 글자 그대로(objects[].xyz)면 어떻게 되나 (정한 것 H)
            fit["xyz_err_push"], fit["xyz_err_nopush"] = round(fit_error(xp, m_push)[0], 2), round(fit_error(xp, m_no)[0], 2)
        else:
            m = build_model(cls, xyz, g, plane, dims, pose, tumbler_h, push_mode)
        fit["chosen"] = "밂" if m["pushed"] else "안 밂"
        fit["differs_rule15"] = fit["chosen"] != fit["rule15"]
        m["fit"] = fit
        m["xyz"] = [round(float(x), 1) for x in xyz]
        m["n_ref"] = len(objs)
        models.append((a, m, why))
    res["n_models"] = len(models)
    res["model_refs"] = [{"from_s": round(lines[a]["t"], 2), "why": why, "ref_h_mm": m["ref_h_mm"], "push_mm": round(m["push_mm"], 1),
                          "top_pt": m["top_pt"], "pushed": m["pushed"], "pose": m["pose"], "c": [round(float(x), 1) for x in m["c"]],
                          "fit": m["fit"]} for a, m, why in models]
    m0 = models[0][1] if models else None
    res["first_ref"] = models[0][2] if models else None
    res["ref_h_mm"] = m0["ref_h_mm"] if m0 else None
    res["model_h_mm"] = m0["h"] if m0 else None
    res["push_mm"] = round(m0["push_mm"], 1) if m0 else None
    res["top_pt"] = m0["top_pt"] if m0 else None
    res["pushed"] = m0["pushed"] if m0 else None
    res["fit"] = m0["fit"] if m0 else None
    res["close_mm"] = m0["close"] if m0 else shape_of(cls, dims, LYING if cls == "box" else None, tumbler_h)["close"]
    res["ready_open_mm"] = ready_open(res["close_mm"])
    res["grip_deg_rest"] = None if not m0 or m0["grip_deg"] is None else round(m0["grip_deg"], 1)

    def model_at(i):
        m = None
        for a, mm, _ in models:
            if a <= i:
                m = mm
        return m if m is not None else (models[0][1] if models else None)

    # 줄마다 값
    for i, l in enumerate(lines):
        h = l["hand"]
        l["dist"] = l["sdist"] = l["open"] = l["jaw"] = l["jawd"] = None
        l["tip_sd"] = {}
        l["both"] = False
        if not h:
            continue
        m = model_at(i)
        l["both"] = tip_ok(h, "thumb_3d", "4") and tip_ok(h, "index_3d", "8")
        if not (m and l["fresh"]):
            continue
        for key3d, tip in (("thumb_3d", "4"), ("index_3d", "8")):       # 3-4: 손끝 각각, "보임"만
            if tip_ok(h, key3d, tip):
                l["tip_sd"][tip] = signed_dist(to_plane(h[key3d], plane), m)
        if not l["both"]:
            continue
        th, ix = np.asarray(h["thumb_3d"], dtype=np.float64), np.asarray(h["index_3d"], dtype=np.float64)
        l["sdist"] = signed_dist(to_plane((th + ix) / 2.0, plane), m)
        l["dist"] = max(0.0, l["sdist"])
        l["open"] = float(np.linalg.norm(th - ix))
        l["jaw"] = jaw_deg(th, ix, plane)
        if l["jaw"] is not None and m["grip_deg"] is not None:
            l["jawd"] = ang_diff180(l["jaw"], m["grip_deg"])

    # F5 시각 (score_demo20.py와 같이 전이의 cam_ts_ms)
    trs = meta.get("f5_transitions") or []
    grasp_ts = [(t["cam_ts_ms"] - t0) / 1000.0 for t in trs if t["to"] == "잡기"]
    g = gt.get(meta.get("scene")) if gt else None
    gt_t = None if not g or g["contact_ms"] is None else (g["contact_ms"] - t0) / 1000.0
    res["gt_status"] = g["status"] if g else "정답표 없음"
    res["gt_gap_s"] = None if not g or g["gap_s"] is None else round(g["gap_s"], 3)
    res["gt_contact_s"] = None if gt_t is None else round(gt_t, 3)
    res["trial"] = g["trial"] if g else None
    res["gt_has_lift"] = g["has_lift"] if g else None
    res["gt_has_grasp"] = g["has_grasp"] if g else None

    # 구간 = 쉬는 구간 사이
    bounds, prev_end = [], 0
    for a, b in rests:
        if a > prev_end:
            bounds.append((prev_end, a - 1))
        prev_end = b + 1
    if prev_end < len(lines):
        bounds.append((prev_end, len(lines) - 1))
    for a, b in bounds:
        seg = lines[a:b + 1]
        if not any(l["hand"] for l in seg):
            continue
        ta, tb = seg[0]["t"], seg[-1]["t"]
        ep = {"t_from": round(ta, 3), "t_to": round(tb, 3), "n_hand": sum(1 for l in seg if l["hand"]),
              "n_fresh": sum(1 for l in seg if l["fresh"]), "n_valid": sum(1 for l in seg if l["dist"] is not None)}
        gr = next((t for t in grasp_ts if ta - 1e-6 <= t <= tb + 1e-6), None)
        gtt = gt_t if (gt_t is not None and ta - 1e-6 <= gt_t <= tb + 1e-6) else None
        cands = [x for x in (gr, gtt) if x is not None]
        ref = min(cands) if cands else None
        ep["f5_grasp_s"], ep["gt_contact_s"], ep["ref_s"] = gr, gtt, ref
        ep["ref_how"] = ("기준 없음" if ref is None else "둘 중 이른 쪽" if len(cands) == 2 else "F5 잡기 진입만" if gr is not None else "정답 닿음만")
        valid = [l for l in seg if l["dist"] is not None]
        # ② 50 mm 통과
        cross = next((l for l in valid if l["dist"] <= PASS_MM), None)
        ep["cross_s"] = None if not cross else cross["t"]
        ep["cross_from_far"] = None if not cross else any(l["dist"] > PASS_MM and l["t"] < cross["t"] for l in valid)
        ep["cross_dist_mm"] = None if not cross else cross["dist"]
        # 2번 값
        ep["open_mm"] = None if not cross else cross["open"]
        ep["preshape"] = None if not cross else cross["open"] / res["close_mm"]
        after = [l for l in valid if cross and l["t"] >= cross["t"]]
        # ③
        j = next((l for l in after if l["jawd"] is not None and abs(l["jawd"]) <= JAW_OK_DEG), None)
        ep["jaw_ok_s"] = None if not j else j["t"]
        # ④
        arr = None
        if thr_mm is not None and res["measurable"]:
            arr = next((l for l in after if l["dist"] <= thr_mm), None)
        ep["arrive_s"] = None if not arr else arr["t"]
        ep["arrive_note"] = "" if res["measurable"] else "측정 불가(높이 미정)"
        ep["approach_s"] = None if not arr else arr["t"] - cross["t"]
        ep["approach_n"] = None if not arr else sum(1 for l in after if l["t"] <= arr["t"])
        # ⑥
        lf = next((l for l in seg if l.get("obj_lift_mm") is not None and l["obj_lift_mm"] >= LIFT_MM), None)
        ep["lift_s"] = None if not lf else lf["t"]
        # 3번 값 (3-3)
        ep["alpha_deg"] = ep["move_mm"] = None
        ep["approach_dir"] = "값 없음"
        ep["alpha_end"] = None
        if cross:
            w0 = cross["hand"].get("wrist_3d")
            end, how_end = (arr, "도착 문턱") if (arr is not None and arr is not cross) else (None, None)
            if end is None and gr is not None:             # 도착이 없거나 통과 줄과 같음 → F5 잡기 진입 직전의 새 손 줄
                c = [l for l in seg if l["fresh"] and l["hand"].get("wrist_3d") and cross["t"] < l["t"] < gr - 1e-6]
                end, how_end = (c[-1], "F5 잡기 진입 직전") if c else (None, None)
            if w0 is None:
                ep["approach_dir"] = "손목 없음"
            elif end is None or not end["hand"].get("wrist_3d"):
                ep["approach_dir"] = "구간 없음"
            else:
                al, L = approach_alpha(w0, end["hand"]["wrist_3d"], plane)
                ep["alpha_deg"], ep["move_mm"], ep["alpha_end"] = al, L, how_end
                ep["approach_dir"] = "움직임 적음" if L < MOVE_MIN_MM else ("위" if al >= ALPHA_TOP_DEG else "옆")
        # 4번 값
        ep["jaw_last_deg"] = ep["jaw_minus_f3_deg"] = ep["jaw_last_s"] = ep["jaw_last_dist_mm"] = ep["jaw_last_open_mm"] = None
        ep["jaw_status"] = "기준 없음" if ref is None else "없음"
        if ref is not None:
            c = [l for l in valid if l["t"] < ref and l["dist"] <= NEAR_MM and l["jaw"] is not None]
            if c:
                l = c[-1]
                ep["jaw_last_deg"], ep["jaw_last_s"], ep["jaw_last_dist_mm"], ep["jaw_last_open_mm"] = l["jaw"], l["t"], l["dist"], l["open"]
                ep["jaw_minus_f3_deg"] = l["jawd"]
                ep["jaw_status"] = "있음" if l["jawd"] is not None else "grip_deg 없음"
        mm = model_at(a)                                   # 정한 것 I
        ep["robot_note"] = ""
        if (ep["jaw_minus_f3_deg"] is not None and mm and cls == "box" and abs(ep["jaw_minus_f3_deg"]) > JAW_CROSS_DEG
                and 2.0 * mm["ha"] > OPEN_MAX_MM):
            ep["robot_note"] = "로봇이 못 잡는 방향(긴 변 양 끝)"
        res["episodes"].append(ep)
        for l in valid:                                    # 그래프·속도용 점
            res["pts"].append({"t": l["t"], "dist": l["dist"], "ep": len(res["episodes"]) - 1, "state": l.get("f5_state")})
    eps = res["episodes"]
    main = next((e for e in eps if e["ref_s"] is not None), None) or next((e for e in eps if e["cross_s"] is not None), None) or (eps[0] if eps else None)
    res["main"] = eps.index(main) if main else None
    res["n_episodes"] = len(eps)
    res["n_cross_episodes"] = sum(1 for e in eps if e["cross_s"] is not None)

    # 잡음 바닥 재료 (3-4): 정답 닿음 ±0.1초, 새 손 줄, 손끝 각각
    if gt_t is not None:
        for l in lines:
            if abs(l["t"] - gt_t) <= NOISE_WIN_S + 1e-9 and l["hand"] and l["fresh"]:
                for tip, sd in sorted(l["tip_sd"].items()):
                    res["noise"].append({"t": l["t"], "tip": tip, "sd": sd})
                if len(l["tip_sd"]) == 2:                  # 참고: 두 손끝이 다 있는 줄의 가까운 쪽·먼 쪽
                    v = sorted(l["tip_sd"].values(), key=abs)
                    res["noise_pair"].append({"t": l["t"], "near": v[0], "far": v[1]})
                if l["tip_sd"]:                            # 참고: 보이는 손끝 가운데 부호 있는 거리가 작은 쪽
                    res["noise_near"].append({"t": l["t"], "sd": min(l["tip_sd"].values())})
                if l["dist"] is not None:                  # 3-4 (수정 2회차): 0으로 자른 TCP 거리, 부호 있는 값도 같이 남김
                    res["noise_tcp"].append({"t": l["t"], "dist": l["dist"], "sdist": l["sdist"]})
    # 손이 멈춘 구간 (손목 0.5초 동안 5 mm 안), 부호 있는 TCP 거리의 흔들림 (정한 것 G)
    fw = [l for l in lines if l["fresh"] and l["hand"].get("wrist_3d")]
    i = 0
    while i < len(fw):
        j = i
        pts = [np.asarray(fw[i]["hand"]["wrist_3d"], dtype=np.float64)]
        while j + 1 < len(fw) and fw[j + 1]["t"] - fw[j]["t"] <= 0.3:
            p = np.asarray(fw[j + 1]["hand"]["wrist_3d"], dtype=np.float64)
            if max(float(np.linalg.norm(p - q)) for q in pts) > STILL_MM:
                break
            pts.append(p)
            j += 1
        if fw[j]["t"] - fw[i]["t"] >= STILL_S:
            d = [l["sdist"] for l in fw[i:j + 1] if l["sdist"] is not None]
            if len(d) >= 3:
                res["still"].append({"t_from": fw[i]["t"], "t_to": fw[j]["t"], "n": len(d), "median": float(np.median(d)),
                                     "range": float(max(d) - min(d)), "sd": float(np.std(d)), "state": fw[i].get("f5_state")})
            i = j + 1
        else:
            i += 1

    # 5번 값 가려짐 비율 (3-5, 모든 줄)
    idx = [i for i, l in enumerate(lines) if l.get("hidden_hold") or (l["hand"] and l["hand"].get("d3_mm") is not None and l["hand"]["d3_mm"] <= 10.0)]
    occ = {"n": 0, "a_none": 0, "b_nodepth": 0, "c_hidden": 0, "visible": 0, "overlap_bc": 0, "t_from": None, "t_to": None}
    if idx:
        seg = lines[idx[0]:idx[-1] + 1]
        occ["n"], occ["t_from"], occ["t_to"] = len(seg), round(seg[0]["t"], 3), round(seg[-1]["t"], 3)
        for l in seg:
            h = l["hand"]
            if not h:
                occ["a_none"] += 1
                continue
            st = [(h.get("tips") or {}).get("4"), (h.get("tips") or {}).get("8")]
            if "깊이없음" in st:
                occ["b_nodepth"] += 1
                if "가려짐" in st:
                    occ["overlap_bc"] += 1                 # 정한 것 D: 겹치면 ⓑ로 세고 수를 따로 적음
            elif "가려짐" in st:
                occ["c_hidden"] += 1
            else:
                occ["visible"] += 1
    res["occ"] = occ
    return res


# ---------- 모으기 ----------
def pct(v, q):
    return None if not len(v) else float(np.percentile(np.asarray(v, dtype=np.float64), q))


def stat(v):
    v = [x for x in v if x is not None]
    return {"n": len(v), "median": None if not v else round(float(np.median(v)), 2),
            "p95": None if not v else round(pct(v, 95), 2), "min": None if not v else round(min(v), 2),
            "max": None if not v else round(max(v), 2)}


def noise_stat(sds):
    """부호 있는 거리 목록 → n, 치우침(중앙값), |거리| p95, 최소, 최대, 안쪽(−) 수."""
    if not sds:
        return {"n": 0, "bias_median": None, "abs_p95": None, "min": None, "max": None, "n_inside": 0}
    return {"n": len(sds), "bias_median": round(float(np.median(sds)), 2), "abs_p95": round(pct([abs(x) for x in sds], 95), 2),
            "min": round(min(sds), 2), "max": round(max(sds), 2), "n_inside": sum(1 for x in sds if x < 0)}


def scatter_stat(sds):
    """참고 표: 치우침(중앙값), |x| p95, 흩어짐 p95 |x − 중앙값|."""
    if not sds:
        return {"n": 0, "bias_median": None, "abs_p95": None, "scatter_p95": None}
    med = float(np.median(sds))
    return {"n": len(sds), "bias_median": round(med, 2), "abs_p95": round(pct([abs(x) for x in sds], 95), 2),
            "scatter_p95": round(pct([abs(x - med) for x in sds], 95), 2)}


def tcp_stat(v):
    """3-4: 0으로 자른 TCP 거리 목록 → n, 중앙값, p95, 최대, 0인 줄 수."""
    if not v:
        return {"n": 0, "median": None, "p95": None, "max": None, "n_zero": 0}
    return {"n": len(v), "median": round(float(np.median(v)), 2), "p95": round(pct(v, 95), 2), "max": round(max(v), 2),
            "n_zero": sum(1 for x in v if x == 0.0)}


def threshold_from(sds):
    """3-4: max(10 mm, |거리| p95), 5 mm 단위로 올림. (문턱, p95). 수정 2회차부터 넣는 값은 0으로 자른 TCP 거리다."""
    p95 = pct([abs(x) for x in sds], 95) if sds else None
    raw = max(ARRIVE_MIN_MM, p95) if p95 is not None else ARRIVE_MIN_MM
    return float(math.ceil(raw / 5.0 - 1e-9) * 5.0), p95


def drops_hypothesis(p95):
    """3-4: 잡음 바닥(0으로 자른 TCP 거리) p95가 준비 자리 50 mm를 넘으면 "카메라로 1 cm까지" 가설을 버린다."""
    return bool(p95 is not None and p95 > PASS_MM)


def noise_group(t):
    if t["cls"] == "box":
        return "상자 " + (t["pose"] or "자세 모름")
    return KO.get(t["cls"], t["cls"])


def pick_box_grasp(takes):
    """평가 1: 잡는 상자 판 = 시연 상자 판 가운데 두 표시자 모두 gt_has_grasp = 1 (D12는 지나가는 판이라 뺌)."""
    return [t for t in takes if t["group"] == "demo20" and t["cls"] == "box" and t.get("trial") != "D12"
            and t.get("gt_has_grasp") and all(t["gt_has_grasp"])]


def pick_lift(takes):
    """평가 2: 드는 판 = 시연 판 가운데 두 표시자 모두 gt_has_lift = 1."""
    return [t for t in takes if t["group"] == "demo20" and t.get("gt_has_lift") and all(t["gt_has_lift"])]


def robot_cant(t):
    e = t["episodes"][t["main"]] if t.get("main") is not None else None
    return bool(e and e.get("robot_note"))


def eval_box(demo):
    """평가 1: 잡는 상자 판의 4번 값 |턱 − grip_deg| 중앙값. 로봇이 못 잡는 방향 판을 넣은 값과 뺀 값."""
    rows = []
    for t in pick_box_grasp(demo):
        e = t["episodes"][t["main"]] if t.get("main") is not None else None
        rows.append({"trial": t["trial"], "pose": t["pose"], "diff": e["jaw_minus_f3_deg"] if e else None, "status": e["jaw_status"] if e else "구간 없음",
                     "open_mm": e["jaw_last_open_mm"] if e else None, "grip_deg_rest": t.get("grip_deg_rest"), "robot_note": e.get("robot_note", "") if e else ""})

    def med(sel):
        v = [abs(x["diff"]) for x in sel if x["diff"] is not None]
        return {"takes": len(sel), "n": len(v), "abs_median_deg": None if not v else round(float(np.median(v)), 2), "missing": len(sel) - len(v)}
    return {"by_trial": rows, "all": med(rows), "without_cant": med([x for x in rows if not x["robot_note"]])}


def eval_lift(demo, key="arrive_s"):
    """평가 2: 드는 판의 (key 시각 − 정답 닿음). key = arrive_s(④ 도착) 또는 cross_s(② 50 mm 통과). 텀블러 넣은 값과 뺀 값."""
    rows = []
    for t in pick_lift(demo):
        e = t["episodes"][t["main"]] if t.get("main") is not None else None
        v = None if not e or e[key] is None or e["gt_contact_s"] is None else e[key] - e["gt_contact_s"]
        why = "" if v is not None else ("정답 " + t["gt_status"] if t["gt_status"] != "씀" else ("측정 불가" if not t["measurable"] else ("도착 없음" if key == "arrive_s" else "통과 없음")))
        rows.append((t["trial"], t["cls"], v, why))

    def ev(sel):
        okv = [v for _, _, v, _ in sel if v is not None]
        return {"takes": len(sel), "n": len(okv), "median_s": None if not okv else round(float(np.median(okv)), 3),
                "min_s": None if not okv else round(min(okv), 3), "max_s": None if not okv else round(max(okv), 3),
                "missing": [f"{tr} {w}" for tr, _, v, w in sel if v is None]}
    return {"with_tumbler": ev(rows), "without_tumbler": ev([x for x in rows if x[1] != "tumbler"]), "rows": rows}


def run_once(loaded, gt, push_mode, thr_mm=None):
    """모든 판을 한 번 돌린다: 잡음 바닥(문턱 없이) → 기획 식 문턱 → 문턱을 넣고 다시. (결과, 쓴 문턱, 기획 식 문턱, p95)"""
    def go(thr):
        return [analyze_take(n, g, meta, lines, gt if g == "demo20" else None, thr_mm=thr, push_mode=push_mode, depth=dep)
                for n, g, _, meta, lines, dep in loaded]
    first = go(None)
    tcp = [x["dist"] for t in first if t["group"] == "demo20" for x in t["noise_tcp"]]
    thr_rule, p95 = threshold_from(tcp)
    thr = thr_rule if thr_mm is None else float(thr_mm)
    return go(thr), thr, thr_rule, p95


def brief(res, thr, thr_rule, p95):
    """민감도 표 한 줄에 쓰는 값."""
    used = [t for t in res if not t["exclude"]]
    demo = [t for t in used if t["group"] == "demo20"]
    mains = [t["episodes"][t["main"]] for t in used if t.get("main") is not None]
    tcp = [x["dist"] for t in res if t["group"] == "demo20" for x in t["noise_tcp"]]
    defined = thr < PASS_MM
    e1, e2a, e2c = eval_box(demo), eval_lift(demo, "arrive_s"), eval_lift(demo, "cross_s")
    return {"tcp": tcp_stat(tcp), "p95": p95, "thr": thr, "thr_rule": thr_rule, "dropped": drops_hypothesis(p95), "s4_defined": defined,
            "n_used": len(used), "n_cross": sum(1 for e in mains if e["cross_s"] is not None),
            "n_arrive": sum(1 for e in mains if e["arrive_s"] is not None) if defined else None,
            "n_arrive_eq_cross": sum(1 for e in mains if e["arrive_s"] is not None and e["arrive_s"] == e["cross_s"]) if defined else None,
            "dirs": dict(collections.Counter(e["approach_dir"] for e in mains)),
            "eval1": {"all": e1["all"], "without_cant": e1["without_cant"]},
            "eval2_arrive": {k: e2a[k] for k in ("with_tumbler", "without_tumbler")} if defined else None,
            "ref_cross_minus_gt": {k: e2c[k] for k in ("with_tumbler", "without_tumbler")},
            "pushed": {(t.get("trial") or t["take"]): t.get("pushed") for t in used}}


def r(x, nd=1):
    return "" if x is None else (round(float(x), nd) if isinstance(x, (int, float, np.floating)) else x)


def write_csv(path, rows, cols):
    with io.open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in rows:
            w.writerow([row.get(c, "") if row.get(c) is not None else "" for c in cols])


def find_takes(bags, demo_f6):
    takes = []
    for p in sorted(glob.glob(os.path.join(demo_f6, "*_f6.jsonl"))):
        sc = os.path.basename(p)[:-len("_f6.jsonl")]
        src = glob.glob(os.path.join(bags, "*_" + sc, sc + "_f6.jsonl"))
        if not src:
            raise SystemExit(f"시연 판 원본을 못 찾음: {sc}")
        takes.append((sc, "demo20", src[0]))
    for p in sorted(glob.glob(os.path.join(bags, "20261210_*", "*_f6.jsonl"))):
        folder = os.path.basename(os.path.dirname(p))
        takes.append((folder[len("20261210_"):] + "/" + os.path.basename(p)[:-len("_f6.jsonl")], "practice1210", p))
    return takes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bags", default=r"D:\AI 비전 프로젝트\bags")
    ap.add_argument("--demo-f6", default=r"D:\AI 비전 프로젝트\runs\demo20_score_20261209\f6",
                    help="시연 20판 목록(파일 이름만 씀). 값은 --bags 아래 원본에서 읽는다")
    ap.add_argument("--gt", nargs=2, default=[r"D:\AI 비전 프로젝트\runs\demo20_score_20261209\gt\demo20_gt_labeler1_unblinded.csv",
                                              r"D:\AI 비전 프로젝트\runs\demo20_score_20261209\gt\demo20_gt_labeler2_unblinded.csv"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--push-mode", choices=PUSH_MODES, default="fit", help="민다/안 민다 정하는 법. 기획은 fit(맞춤). 나머지는 민감도 표에 자동으로 실린다")
    ap.add_argument("--no-sens", action="store_true", help="민감도 표(미는 방식 4줄, 문턱별)를 내지 않는다")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gt = read_gt(a.gt)
    takes = find_takes(a.bags, a.demo_f6)
    loaded = []
    for name, group, path in takes:
        meta, lines = load_take(path)
        db3 = path[:-len("_f6.jsonl")] + ".db3"
        loaded.append((name, group, path, meta, lines, DepthSource(db3, meta["f0_plane"]) if os.path.exists(db3) else None))

    # 민감도: 미는 방식 네 가지 (본 결과는 마지막에 돌려 줄마다 붙는 값이 본 결과의 것이 되게 한다)
    sens = {}
    if not a.no_sens:
        for mode in PUSH_MODES:
            if mode != a.push_mode:
                sens[mode] = brief(*run_once(loaded, gt, mode))
    res, thr, thr_rule, p95 = run_once(loaded, gt, a.push_mode)
    sens[a.push_mode] = brief(res, thr, thr_rule, p95)
    defined = thr < PASS_MM                                # 문턱이 50 mm 이상이면 ②~④ 구간이 없어 ④는 정의되지 않는다
    used = [t for t in res if not t["exclude"]]
    demo = [t for t in used if t["group"] == "demo20"]

    out = io.StringIO()

    def say(*s):
        line = " ".join(str(x) for x in s)
        print(line)
        out.write(line + "\n")

    def name_of(t):
        return t.get("trial") or t["take"]

    say(f"기준 문서 sha1 {PLAN_SHA1} · 판 {len(res)} (시연 {sum(1 for t in res if t['group'] == 'demo20')}, 12-10 연습 {sum(1 for t in res if t['group'] != 'demo20')}) · 미는 방식 = {PUSH_KO[a.push_mode]}")
    ex = [t for t in res if t["exclude"]]
    say(f"뺀 판 {len(ex)}: " + ", ".join(f"{t['take']}({t['exclude']}, 손 {t.get('hand_s')}초, 손목 이동 {t.get('wrist_path_mm')}mm)" for t in ex))
    for t in res:
        if t["target_how"] != "f5_target_cls":
            say(f"  대상 고름 {t['take']}: {t['cls']} ({t['target_how']}, 본 물체 {t['cls_seen']}, 파일 이름 물체 {t['name_cls']}, 맞음 {t['name_match']})")
    fps = [t["fresh_per_s"] for t in demo if t.get("fresh_per_s")]
    say(f"[3-1 묵은 손 줄] 시연 20판: 손 줄 {sum(t['n_hand'] for t in demo)} 중 새 결과 {sum(t['n_fresh'] for t in demo)} · 새 결과 초당 중앙 {np.median(fps):.1f} (최소 {min(fps)}, 최대 {max(fps)})")
    pn, pp = sum(t["px_near_thr"] for t in demo), sum(t["px_pairs"] for t in demo)
    pa, pt_ = sum(t["parity_agree"] for t in demo), sum(t["parity_n"] for t in demo)
    say(f"  앞 줄과 견준 손 줄 {pp}개 가운데 화소 차가 {PX_NEAR[0]}~{PX_NEAR[1]}화소(문턱 {STALE_PX} 근처)인 줄 {pn}개 · 프레임 짝·홀수와 맞는 비율 {100.0 * pa / max(pt_, 1):.1f}% ({pa}/{pt_}, 판마다 잘 맞는 쪽으로 셈)")

    # ---- 3-2 모형: 민다/안 민다 ----
    say("\n[3-2 모형] 판 · 자세(근거) · 쉴 때 앞면 점 높이/모형 높이 · 고른 쪽과 미는 양 · 맞춤 오차(민 모형/안 민 모형, 깊이 점 수) · 15 mm 규칙이었다면 · 닫는 폭/준비 벌림")
    frows = []
    for t in used:
        if t.get("ref_h_mm") is None:
            say(f"  {name_of(t)} {KO[t['cls']]}: 모형 없음 (쉬는 구간 없음)")
            continue
        for k, mr in enumerate(t["model_refs"]):
            f = mr["fit"]
            frows.append({"take": t["take"], "trial": t.get("trial"), "cls": t["cls"], "pose": mr["pose"], "model_no": k + 1, "from_s": mr["from_s"], "why": mr["why"],
                          "ref_h_mm": mr["ref_h_mm"], "model_h_mm": t["model_h_mm"], "how": f["how"], "chosen": f["chosen"], "push_mm": mr["push_mm"],
                          "err_push_mm": f.get("err_push"), "err_nopush_mm": f.get("err_nopush"), "sd_med_push_mm": f.get("sd_med_push"),
                          "sd_med_nopush_mm": f.get("sd_med_nopush"), "n_pts": f.get("n_pts"), "frames": f.get("frames"), "rule15": f["rule15"],
                          "differs_rule15": int(f["differs_rule15"]), "xyz_err_push_mm": f.get("xyz_err_push"), "xyz_err_nopush_mm": f.get("xyz_err_nopush")})
        f = t["fit"]
        pose = "" if t["cls"] != "box" else f" {t['pose']}({t['pose_how']})"
        errs = "" if f.get("err_push") is None else f" · 오차 {f['err_push']}/{f['err_nopush']} (점 {f['n_pts']}, 프레임 {f.get('frames')})"
        say(f"  {name_of(t)} {KO[t['cls']]}{pose}: {t['ref_h_mm']}/{t['model_h_mm']} · {f['chosen']} {t['push_mm']} [{f['how']}]{errs} · 15 mm 규칙 {f['rule15']}"
            + (" ← 갈림" if f["differs_rule15"] else "") + f" · {t['close_mm']:.0f}/{t['ready_open_mm']:.0f}" + (f" · 모형 {t['n_models']}번 잡음" if t["n_models"] > 1 else ""))
    write_csv(os.path.join(a.out, "push_fit_by_take.csv"), frows,
              ["take", "trial", "cls", "pose", "model_no", "from_s", "why", "ref_h_mm", "model_h_mm", "how", "chosen", "push_mm", "err_push_mm", "err_nopush_mm",
               "sd_med_push_mm", "sd_med_nopush_mm", "n_pts", "frames", "rule15", "differs_rule15", "xyz_err_push_mm", "xyz_err_nopush_mm"])
    diff15 = [f"{r_['trial'] or r_['take']}" + ("" if r_["model_no"] == 1 else f"(모형 {r_['model_no']})") + f" {r_['rule15']}→{r_['chosen']}" for r_ in frows if r_["differs_rule15"]]
    say(f"  15 mm 규칙과 갈린 모형 {len(diff15)}/{len(frows)}: " + ", ".join(diff15))
    if a.push_mode == "fit":
        fitted = [r_ for r_ in frows if r_["err_push_mm"] is not None]
        alt = [f"{r_['trial'] or r_['take']}" + ("" if r_["model_no"] == 1 else f"(모형 {r_['model_no']})") for r_ in fitted
               if (abs(r_["sd_med_push_mm"]) < abs(r_["sd_med_nopush_mm"])) != (r_["chosen"] == "밂")]
        close = [f"{r_['trial'] or r_['take']}" + ("" if r_["model_no"] == 1 else f"(모형 {r_['model_no']})") + f" {r_['err_push_mm']}/{r_['err_nopush_mm']}" for r_ in fitted
                 if abs(r_["err_push_mm"] - r_["err_nopush_mm"]) < 2.0]
        say(f"  고른 쪽: 밂 {sum(1 for r_ in fitted if r_['chosen'] == '밂')}, 안 밂 {sum(1 for r_ in fitted if r_['chosen'] == '안 밂')} (모형 {len(fitted)}개) · 고른 모형의 맞춤 오차 중앙 "
            f"{np.median([min(r_['err_push_mm'], r_['err_nopush_mm']) for r_ in fitted]):.2f} mm, 최대 {max(min(r_['err_push_mm'], r_['err_nopush_mm']) for r_ in fitted):.2f} mm")
        say(f"  두 오차의 차가 2 mm 안인 모형 {len(close)}: " + ", ".join(close))
        say(f"  (참고) 부호 있는 거리 중앙값이 0에 가까운 쪽으로 고르면 갈리는 모형 {len(alt)}/{len(fitted)}: " + ", ".join(alt))
    nofit = [r_ for r_ in frows if r_["err_push_mm"] is None and a.push_mode == "fit"]
    say(f"  깊이 점이 모자라 맞추지 못한 모형 {len(nofit)}" + ("" if not nofit else ": " + ", ".join(f"{r_['trial'] or r_['take']}" for r_ in nofit)))
    if a.push_mode == "fit":
        xz = [r_ for r_ in frows if r_["xyz_err_push_mm"] is not None]
        say(f"  (정한 것 H) objects[].xyz 점으로 맞추면: 미는 모형 오차 중앙 {np.median([r_['xyz_err_push_mm'] for r_ in xz]):.2f} mm, "
            f"미는 쪽이 더 작거나 같은 모형 {sum(1 for r_ in xz if r_['xyz_err_push_mm'] <= r_['xyz_err_nopush_mm'])}/{len(xz)} → 그 점은 모형을 세운 점이라 가르지 못함. 그래서 .db3 깊이 점을 씀")
    warns = [(t["take"], w) for t in res for w in t["warn"]]
    say(f"  경고 {len(warns)}건" + ("" if not warns else ": " + "; ".join(f"{k} {w}" for k, w in warns)))
    multi = [t for t in used if t["n_episodes"] > 1]
    say(f"  구간이 둘 이상인 판 {len(multi)}: " + ", ".join(f"{name_of(t)}(구간 {t['n_episodes']}, 모형 {t['n_models']})" for t in multi))
    say("  2단계 전에 할 일: 시선과 모형이 만나는 점을 풀어 중심을 구한다 (지금은 민다/안 민다 둘 중 하나만 고름)")

    # ---- 3-4 잡음 바닥 ----
    say("\n[3-4 잡음 바닥] 정답 닿음 ±0.1초 안 새 손 줄의 0으로 자른 TCP–겉면 거리 (mm). ④ 도착이 문턱과 견주는 바로 그 값")
    nrows = []
    for t in res:
        if t["group"] != "demo20":
            continue
        tc, nr, nz = t.get("noise_tcp", []), t.get("noise_near", []), t.get("noise", [])
        vals = " ".join(f"{x['dist']:.1f}" for x in tc)
        zero = " ".join(f"{x['sdist']:+.1f}" for x in tc if x["dist"] == 0.0)
        nrows.append({"take": t["take"], "trial": t["trial"], "cls": t["cls"], "pose": t.get("pose"), "group": noise_group(t), "gt_status": t["gt_status"],
                      "gt_gap_s": t["gt_gap_s"], "gt_contact_s": t["gt_contact_s"], "n_tcp": len(tc), "tcp_clipped_mm": vals,
                      "tcp_median_mm": r(np.median([x["dist"] for x in tc])) if tc else None, "n_zero": sum(1 for x in tc if x["dist"] == 0.0),
                      "tcp_signed_mm": " ".join(f"{x['sdist']:+.1f}" for x in tc), "zero_lines_signed_mm": zero,
                      "ref_near_tip_signed_mm": " ".join(f"{x['sd']:+.1f}" for x in nr),
                      "ref_each_tip_signed_mm": " ".join(f"{x['tip']}:{x['sd']:+.1f}" for x in nz)})
        say(f"  {t['trial']} {noise_group(t):8s} 정답 {t['gt_status']:6s} 표시 차 {t['gt_gap_s']} n={len(tc)} {vals}" + ("" if not zero else f" (0인 줄의 부호 있는 값 {zero})"))
    write_csv(os.path.join(a.out, "noise_floor_by_take.csv"), nrows,
              ["take", "trial", "cls", "pose", "group", "gt_status", "gt_gap_s", "gt_contact_s", "n_tcp", "tcp_clipped_mm", "tcp_median_mm", "n_zero",
               "tcp_signed_mm", "zero_lines_signed_mm", "ref_near_tip_signed_mm", "ref_each_tip_signed_mm"])
    dall = [t for t in res if t["group"] == "demo20"]
    gt_used = [t for t in dall if t["gt_status"] == "씀"]
    nt_used = [t for t in gt_used if t.get("noise_tcp")]
    tcp_all = [x["dist"] for t in nt_used for x in t["noise_tcp"]]
    ts_all, ts_nt = tcp_stat(tcp_all), tcp_stat([x["dist"] for t in nt_used if t["cls"] != "tumbler" for x in t["noise_tcp"]])
    thr_nt = threshold_from([x["dist"] for t in nt_used if t["cls"] != "tumbler" for x in t["noise_tcp"]])[0]
    say(f"  정답을 쓴 판 {len(gt_used)} (값이 있는 판 {len(nt_used)}), 표시 갈림 {sum(1 for t in dall if t.get('gt_status') == '표시 갈림')}, 정답 없음 {sum(1 for t in dall if t.get('gt_status') == '정답 없음')}")
    say(f"  세 물체 모두 (문턱에 씀): 판 {len(nt_used)} · n={ts_all['n']} · 중앙값 {ts_all['median']} · p95 {ts_all['p95']} · 최대 {ts_all['max']} · 0인 줄 {ts_all['n_zero']}")
    say(f"  텀블러 뺌 (참고): n={ts_nt['n']} · 중앙값 {ts_nt['median']} · p95 {ts_nt['p95']} · 최대 {ts_nt['max']} · 0인 줄 {ts_nt['n_zero']} → 이 값으로 내면 문턱 {thr_nt:.0f} mm")
    by_grp = {}
    for gname in ("텀블러", "상자 " + LYING, "상자 " + SIDE, "마우스"):
        by_grp[gname] = tcp_stat([x["dist"] for t in nt_used if noise_group(t) == gname for x in t["noise_tcp"]])
        s = by_grp[gname]
        say(f"    {gname}: 판 {sum(1 for t in nt_used if noise_group(t) == gname)} n={s['n']} 중앙값 {s['median']} p95 {s['p95']} 최대 {s['max']} 0인 줄 {s['n_zero']}")
    drop = drops_hypothesis(p95)
    say(f"  도착 문턱 = max(10, p95 {None if p95 is None else round(p95, 2)}) → 5 mm 단위 올림 = {thr_rule:.0f} mm")
    say(f"  판정: p95 {'>' if drop else '≤'} 50 mm → \"카메라로 1 cm까지\" 가설을 " + ("버린다 (②~④ 구간 없음)" if drop else f"버리지 않는다. 다만 1 cm 가설은 확인 안 됨 (문턱 {thr_rule:.0f} mm, 10 mm가 아님)"))
    say("  틀릴 수 있는 때: 0으로 자르면 TCP가 모형 안으로 잘못 들어간 경우(모형 중심 오차)가 가려진다 · 한 손가락으로 미는 잡기는 TCP가 물체 밖에 남아 값이 커진다")
    # 참고 표
    say("  [참고 표, 문턱에 쓰지 않음]")
    near_all = [x["sd"] for t in gt_used for x in t.get("noise_near", [])]
    near_s = scatter_stat(near_all)
    near_grp = {g_: scatter_stat([x["sd"] for t in gt_used if noise_group(t) == g_ for x in t.get("noise_near", [])]) for g_ in by_grp}
    say(f"   가까운 손끝의 부호 있는 거리(줄마다 보이는 손끝 가운데 작은 쪽, 자르지 않음): n={near_s['n']} · 치우침(중앙값) {near_s['bias_median']} · |x| p95 {near_s['abs_p95']} · 흩어짐 p95 |x − 중앙값| {near_s['scatter_p95']}")
    for g_, s in near_grp.items():
        say(f"     {g_}: n={s['n']} 치우침 {s['bias_median']} |x| p95 {s['abs_p95']} 흩어짐 p95 {s['scatter_p95']}")
    each = [x["sd"] for t in gt_used for x in t.get("noise", [])]
    each_s = noise_stat(each)
    thr_each, p95_each = threshold_from(each)
    say(f"   손끝별 원래 값(수정 1회차 정의, 두 손끝 모두): n={each_s['n']} · 치우침 {each_s['bias_median']} · |거리| p95 {each_s['abs_p95']} → 이 값이면 문턱 {thr_each:.0f} mm"
        + (", 가설 버림" if p95_each is not None and p95_each > PASS_MM else "") + " — 정의 결함으로 대체함 (닿는 순간 아직 벌어진 다른 손끝을 섞고, ④가 견주는 값과 다른 양)"
        + " · 수정 1회차(15 mm 규칙 모형)에서는 치우침 +25.4, p95 63.1이었다")
    zl = [(t["trial"], x["t"], x["sdist"]) for t in gt_used for x in t.get("noise_tcp", []) if x["dist"] == 0.0]
    say(f"   창에서 TCP가 0인 줄 {len(zl)}개의 부호 있는 TCP 거리(안쪽 깊이): " + (", ".join(f"{tr} {sd:+.1f}" for tr, _, sd in zl) if zl else "없음"))
    sg = [x["sdist"] for t in gt_used for x in t.get("noise_tcp", [])]
    sg_s = scatter_stat(sg)
    say(f"   같은 줄의 부호 있는 TCP 거리(자르지 않음): n={sg_s['n']} · 치우침 {sg_s['bias_median']} · |x| p95 {sg_s['abs_p95']} · 흩어짐 p95 {sg_s['scatter_p95']}")
    still = [dict(s, take=t["take"], cls=t["cls"]) for t in used for s in t["still"]]
    write_csv(os.path.join(a.out, "still_windows.csv"), [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()} for s in still],
              ["take", "cls", "t_from", "t_to", "n", "median", "range", "sd", "state"])
    sr, ss = stat([s["range"] for s in still]), stat([s["sd"] for s in still])
    say(f"  손이 멈춘 구간(손목 0.5초 동안 5 mm 안, 거리 값 3개 이상, 부호 있는 TCP 거리): {len(still)}개 · 흔들림 폭 중앙 {sr['median']} p95 {sr['p95']} · 표준편차 중앙 {ss['median']} p95 {ss['p95']}")

    # ---- 5절 다섯 값 ----
    say(f"\n[다섯 값] 판마다 (도착 문턱 {thr:.0f} mm" + ("" if defined else ", 50 mm 이상이라 ④ 정의 안 됨") + "). 3D 벌림은 F5의 2D pinch_mm와 다른 값")
    trows, erows = [], []
    for t in res:
        f = t.get("fit") or {}
        base = {"take": t["take"], "trial": t.get("trial"), "group": t["group"], "cls": t["cls"], "pose": t.get("pose"), "pose_how": t.get("pose_how"),
                "exclude": t["exclude"], "target_how": t["target_how"], "name_match": t["name_match"], "n_lines": t["n_lines"], "n_hand": t.get("n_hand"),
                "n_fresh": t.get("n_fresh"), "fresh_per_s": t.get("fresh_per_s"), "hand_s": t.get("hand_s"),
                "wrist_path_mm": t.get("wrist_path_mm"), "close_mm": t.get("close_mm"), "ready_open_mm": t.get("ready_open_mm"),
                "ref_h_mm": t.get("ref_h_mm"), "model_h_mm": t.get("model_h_mm"), "push_chosen": f.get("chosen"), "push_how": f.get("how"), "push_mm": t.get("push_mm"),
                "fit_err_push_mm": f.get("err_push"), "fit_err_nopush_mm": f.get("err_nopush"), "fit_n_pts": f.get("n_pts"), "rule15": f.get("rule15"),
                "grip_deg_rest": t.get("grip_deg_rest"), "first_ref": t.get("first_ref"), "n_models": t.get("n_models"), "n_episodes": t.get("n_episodes"),
                "n_cross_episodes": t.get("n_cross_episodes"), "gt_status": t.get("gt_status"), "gt_gap_s": t.get("gt_gap_s")}
        o = t.get("occ")
        if o:
            base.update({"occ_from_s": o["t_from"], "occ_to_s": o["t_to"], "occ_n": o["n"], "occ_a_none": o["a_none"],
                         "occ_b_nodepth": o["b_nodepth"], "occ_c_hidden": o["c_hidden"], "occ_visible": o["visible"], "occ_overlap_bc": o["overlap_bc"],
                         "occ_hidden_pct": None if not o["n"] else round(100.0 * (o["n"] - o["visible"]) / o["n"], 1)})
        for k, e in enumerate(t["episodes"]):
            arr_s = e["arrive_s"] if defined else None
            row = {"take": t["take"], "trial": t.get("trial"), "cls": t["cls"], "episode": k + 1, "is_main": int(k == t.get("main")),
                   "t_from": e["t_from"], "t_to": e["t_to"], "n_hand": e["n_hand"], "n_fresh": e["n_fresh"], "n_valid": e["n_valid"],
                   "ref_s": r(e["ref_s"], 3), "ref_how": e["ref_how"], "gt_contact_s": r(e["gt_contact_s"], 3),
                   "s2_cross50_s": r(e["cross_s"], 3), "cross_from_far": e["cross_from_far"], "cross_dist_mm": r(e["cross_dist_mm"]),
                   "s3_jaw10_s": r(e["jaw_ok_s"], 3), "s4_arrive_s": r(arr_s, 3), "s4_note": e["arrive_note"] if defined else "정의 안 됨(문턱 ≥ 50)",
                   "s5_f5_grasp_s": r(e["f5_grasp_s"], 3),
                   "s6_lift_s": r(e["lift_s"], 3), "v1_approach_s": r(e["approach_s"] if defined else None, 3), "v1_n": e["approach_n"] if defined else None,
                   "v2_open_mm": r(e["open_mm"]), "v2_preshape": r(e["preshape"], 2), "v3_alpha_deg": r(e["alpha_deg"]),
                   "v3_move_mm": r(e["move_mm"]), "v3_dir": e["approach_dir"], "v3_end": e["alpha_end"],
                   "v4_status": e["jaw_status"], "v4_jaw_deg": r(e["jaw_last_deg"]), "v4_jaw_minus_f3_deg": r(e["jaw_minus_f3_deg"]),
                   "v4_at_s": r(e["jaw_last_s"], 3), "v4_dist_mm": r(e["jaw_last_dist_mm"]), "v4_open_mm": r(e["jaw_last_open_mm"]),
                   "robot_note": e.get("robot_note", ""),
                   "arrive_minus_gt_s": r(None if arr_s is None or e["gt_contact_s"] is None else arr_s - e["gt_contact_s"], 3),
                   "cross50_minus_gt_s": r(None if e["cross_s"] is None or e["gt_contact_s"] is None else e["cross_s"] - e["gt_contact_s"], 3)}
            erows.append(row)
            if k == t.get("main"):
                base.update({c: v for c, v in row.items() if c not in ("take", "trial", "cls", "is_main")})
        trows.append(base)
    ecols = ["take", "trial", "cls", "episode", "is_main", "t_from", "t_to", "n_hand", "n_fresh", "n_valid", "ref_s", "ref_how", "gt_contact_s",
             "s2_cross50_s", "cross_from_far", "cross_dist_mm", "s3_jaw10_s", "s4_arrive_s", "s4_note", "s5_f5_grasp_s", "s6_lift_s",
             "v1_approach_s", "v1_n", "v2_open_mm", "v2_preshape", "v3_alpha_deg", "v3_move_mm", "v3_dir", "v3_end",
             "v4_status", "v4_jaw_deg", "v4_jaw_minus_f3_deg", "v4_at_s", "v4_dist_mm", "v4_open_mm", "robot_note", "arrive_minus_gt_s", "cross50_minus_gt_s"]
    tcols = ["take", "trial", "group", "cls", "pose", "pose_how", "exclude", "target_how", "name_match", "n_lines", "n_hand", "n_fresh", "fresh_per_s", "hand_s",
             "wrist_path_mm", "close_mm", "ready_open_mm", "ref_h_mm", "model_h_mm", "push_chosen", "push_how", "push_mm", "fit_err_push_mm", "fit_err_nopush_mm",
             "fit_n_pts", "rule15", "grip_deg_rest", "first_ref", "n_models", "n_episodes", "n_cross_episodes", "gt_status", "gt_gap_s"] \
        + ecols[3:4] + ecols[5:] + ["occ_from_s", "occ_to_s", "occ_n", "occ_a_none", "occ_b_nodepth", "occ_c_hidden", "occ_visible", "occ_overlap_bc", "occ_hidden_pct"]
    write_csv(os.path.join(a.out, "takes.csv"), trows, tcols)
    write_csv(os.path.join(a.out, "episodes.csv"), erows, ecols)
    say("  판                 물체      ②50mm ③턱10° ④도착 ⑤F5잡기 ⑥들림 | 1)구간초(n) 2)미리벌림 3)α(방향) 4)턱−F3 5)가려짐%(n)")
    for row in trows:
        if row["exclude"]:
            continue
        f = lambda k, nd=2: "  -  " if row.get(k) in (None, "") else f"{float(row[k]):5.{nd}f}"
        who = KO.get(row["cls"], row["cls"]) + ("" if not row.get("pose") else " " + row["pose"])
        say(f"  {str(row['trial'] or row['take'])[:18]:18s} {who:8s} {f('s2_cross50_s')} {f('s3_jaw10_s')} {f('s4_arrive_s')} {f('s5_f5_grasp_s')} {f('s6_lift_s')} | "
            f"{f('v1_approach_s')}({row.get('v1_n') if row.get('v1_n') not in (None, '') else '-'}) {f('v2_preshape')} {f('v3_alpha_deg', 0)}({row.get('v3_dir')}) "
            f"{f('v4_jaw_minus_f3_deg', 1)}[{row.get('v4_status')}] {f('occ_hidden_pct', 1)}({row.get('occ_n')})" + ("" if not row.get("robot_note") else " ※ " + row["robot_note"]))

    # ---- 모은 값 ----
    say("\n[모은 값]")
    mains = [(t, t["episodes"][t["main"]]) for t in used if t.get("main") is not None]
    b0 = sens[a.push_mode]
    say(f"  ② 50 mm 통과가 있는 판 {b0['n_cross']}/{len(used)} · ④ 도착이 있는 판 " + (f"{b0['n_arrive']}/{len(used)} · 도착 줄 = 통과 줄인 판 {b0['n_arrive_eq_cross']}" if defined else "정의 안 됨(문턱 ≥ 50)"))
    grp_stats = {}
    for gname in ("텀블러", "상자 " + LYING, "상자 " + SIDE, "마우스"):
        sel = [(t, e) for t, e in mains if noise_group(t) == gname]
        pv = stat([e["preshape"] for _, e in sel])
        dirs = collections.Counter(e["approach_dir"] for _, e in sel)
        v1 = stat([e["approach_s"] if defined else None for _, e in sel])
        grp_stats[gname] = {"preshape": pv, "dirs": dict(dirs), "approach_s": v1}
        say(f"  {gname} ({len(sel)}판): 1) 5 cm→도착 n={v1['n']} 중앙 {v1['median']}초 ({v1['min']}~{v1['max']}) · 2) 미리 벌림 n={pv['n']} 중앙 {pv['median']} ({pv['min']}~{pv['max']}) · 3) 접근 방향 {dict(dirs)}")
    dirs_all = collections.Counter(e["approach_dir"] for _, e in mains)
    say(f"  3) 접근 방향 전체: {dict(dirs_all)} (\"구간 없음\"은 위·옆으로 세지 않음)")
    occ_tot = collections.Counter()
    for t in used:
        for k in ("n", "a_none", "b_nodepth", "c_hidden", "visible", "overlap_bc"):
            occ_tot[k] += t["occ"][k]
    if occ_tot["n"]:
        say(f"  5) 가려짐(모든 판 합, 줄 {occ_tot['n']}): ⓐ 손 없음 {100 * occ_tot['a_none'] / occ_tot['n']:.1f}% · ⓑ 깊이없음 {100 * occ_tot['b_nodepth'] / occ_tot['n']:.1f}% · "
            f"ⓒ 가려짐 {100 * occ_tot['c_hidden'] / occ_tot['n']:.1f}% · 둘 다 보임 {100 * occ_tot['visible'] / occ_tot['n']:.1f}% · ⓑ와 ⓒ가 겹친 줄 {occ_tot['overlap_bc']}개(ⓑ로 셈) (구간이 없는 판 {sum(1 for t in used if not t['occ']['n'])})")
    # 평가 1
    e1 = eval_box(demo)
    cant = [x["trial"] for x in e1["by_trial"] if x["robot_note"]]
    say(f"  평가 1) 잡는 상자 {e1['all']['takes']}판의 4번 값 |턱 − D3 grip_deg|: n={e1['all']['n']} 중앙값 {e1['all']['abs_median_deg']}° · 값 없음 {e1['all']['missing']}판"
        f" | 로봇이 못 잡는 방향 판({', '.join(cant) or '없음'})을 빼면 n={e1['without_cant']['n']} 중앙값 {e1['without_cant']['abs_median_deg']}° (D3 출력은 따로 찍은 9판에서 정답과 1.11° 차이)")
    mouse45 = [name_of(t) for t, e in mains if t["cls"] == "mouse" and e["jaw_minus_f3_deg"] is not None and abs(e["jaw_minus_f3_deg"]) > JAW_CROSS_DEG]
    say(f"     (참고) 마우스는 표시하지 않음. |턱 − grip_deg|가 45°를 넘는 마우스 판 {len(mouse45)}: " + ", ".join(mouse45))
    for x in e1["by_trial"]:
        say(f"     {x['trial']} {x['pose']}: " + (f"{x['diff']:+.1f}° (그 줄의 3D 벌림 {x['open_mm']:.0f} mm, 쉴 때 grip_deg {x['grip_deg_rest']})" if x["diff"] is not None else x["status"])
            + ("" if not x["robot_note"] else " ※ " + x["robot_note"]))
    # 평가 2
    e2a, e2c = eval_lift(demo, "arrive_s"), eval_lift(demo, "cross_s")

    def e2line(e2, label):
        return (f"[{label}] n={e2['n']} 중앙값 {e2['median_s']}초 (최소 {e2['min_s']}, 최대 {e2['max_s']}) · 값 없음 {len(e2['missing'])}판"
                + ("" if not e2["missing"] else " (" + ", ".join(e2["missing"]) + ")"))
    n_lift = e2a["with_tumbler"]["takes"]
    if defined:
        for label, k in (("텀블러 넣음", "with_tumbler"), ("텀블러 뺌", "without_tumbler")):
            say(f"  평가 2) 드는 {n_lift}판의 ④ 도착({thr:.0f} mm) − 정답 닿음 {e2line(e2a[k], label)} · 두 표시자 닿음 차 p95 0.53초")
        say("     판별: " + ", ".join(f"{tr} {v:+.2f}" if v is not None else f"{tr} {w}" for tr, _, v, w in e2a["rows"]))
    else:
        say(f"  평가 2) ④ 정의 안 됨: 기획 식 문턱 {thr:.0f} mm가 준비 자리 50 mm 이상이라 ②~④ 구간이 없다")
    for label, k in (("텀블러 넣음", "with_tumbler"), ("텀블러 뺌", "without_tumbler")):
        say(f"  (참고) ② 50 mm 통과 − 닿음 {e2line(e2c[k], label)}")
    say("     판별: " + ", ".join(f"{tr} {v:+.2f}" if v is not None else f"{tr} {w}" for tr, _, v, w in e2c["rows"]))
    # 1번 값: 가까울수록 느려지나 (드는 판을 모아서)
    lift14 = pick_lift(demo)
    bins = [(0, 10), (10, 20), (20, 30), (30, 50), (50, 100)]
    sp = {b: [] for b in bins}
    for t in lift14:
        if t.get("main") is None:
            continue
        e = t["episodes"][t["main"]]
        pts = [p for p in t["pts"] if p["ep"] == t["main"] and (e["ref_s"] is None or p["t"] <= e["ref_s"])]
        for p, q in zip(pts, pts[1:]):
            dt = q["t"] - p["t"]
            if not (0 < dt <= 0.25):
                continue
            mid = (p["dist"] + q["dist"]) / 2.0
            for b in bins:
                if b[0] < mid <= b[1]:
                    sp[b].append((p["dist"] - q["dist"]) / dt)
    srows = []
    say(f"  1) 다가오는 속도(드는 {len(lift14)}판, 닿기 전, 이웃한 두 점 사이 0.25초 안): 거리 구간별 mm/s")
    for b in bins:
        s = stat(sp[b])
        srows.append({"dist_from_mm": b[0], "dist_to_mm": b[1], "n": s["n"], "median_mm_s": s["median"], "min_mm_s": s["min"], "max_mm_s": s["max"]})
        say(f"     {b[0]:3d}~{b[1]:3d} mm: n={s['n']} 중앙 {s['median']}")
    write_csv(os.path.join(a.out, "approach_speed_bins.csv"), srows, ["dist_from_mm", "dist_to_mm", "n", "median_mm_s", "min_mm_s", "max_mm_s"])

    # ---- 민감도 ----
    sens_rows, thr_rows = [], []
    if not a.no_sens:
        say("\n[민감도 1] 민다/안 민다 정하는 법 4줄 (본 결과 = " + PUSH_KO[a.push_mode] + ")")
        say("  방식 | 잡음 바닥 n · 중앙값 · p95 · 0인 줄 | 문턱 · 판정 | 평가 1 중앙값(n) / 못 잡는 방향 판 뺌(n) | 평가 2 ④ 도착 − 닿음: 텀블러 넣음(n) / 뺌(n) | (참고) ② 50 mm 통과 − 닿음: 넣음 / 뺌 | 민 판 수")
        for mode in ("always", "never", "rule15", "fit"):
            b = sens[mode]
            e2 = b["eval2_arrive"]
            row = {"push_mode": PUSH_KO[mode], "is_main": int(mode == a.push_mode), "noise_n": b["tcp"]["n"], "noise_median_mm": b["tcp"]["median"],
                   "noise_p95_mm": b["tcp"]["p95"], "noise_n_zero": b["tcp"]["n_zero"], "thr_mm": b["thr_rule"],
                   "verdict": "가설 버림" if b["dropped"] else "버리지 않음(1 cm는 확인 안 됨)", "s4": "정의됨" if b["s4_defined"] else "정의 안 됨",
                   "eval1_abs_median_deg": b["eval1"]["all"]["abs_median_deg"], "eval1_n": b["eval1"]["all"]["n"],
                   "eval1_without_cant_deg": b["eval1"]["without_cant"]["abs_median_deg"], "eval1_without_cant_n": b["eval1"]["without_cant"]["n"],
                   "eval2_with_tumbler_s": e2["with_tumbler"]["median_s"] if e2 else "④ 정의 안 됨", "eval2_with_tumbler_n": e2["with_tumbler"]["n"] if e2 else None,
                   "eval2_without_tumbler_s": e2["without_tumbler"]["median_s"] if e2 else "④ 정의 안 됨", "eval2_without_tumbler_n": e2["without_tumbler"]["n"] if e2 else None,
                   "ref_cross50_with_tumbler_s": b["ref_cross_minus_gt"]["with_tumbler"]["median_s"], "ref_cross50_with_tumbler_n": b["ref_cross_minus_gt"]["with_tumbler"]["n"],
                   "ref_cross50_without_tumbler_s": b["ref_cross_minus_gt"]["without_tumbler"]["median_s"],
                   "n_pushed": sum(1 for v in b["pushed"].values() if v), "n_models": sum(1 for v in b["pushed"].values() if v is not None)}
            sens_rows.append(row)
            say(f"  {row['push_mode']:8s}{' ★' if row['is_main'] else '  '} | n={row['noise_n']} · {row['noise_median_mm']} · {row['noise_p95_mm']} · {row['noise_n_zero']} | {row['thr_mm']:.0f} mm · {row['verdict']} | "
                f"{row['eval1_abs_median_deg']}°({row['eval1_n']}) / {row['eval1_without_cant_deg']}°({row['eval1_without_cant_n']}) | "
                f"{row['eval2_with_tumbler_s']}({row['eval2_with_tumbler_n']}) / {row['eval2_without_tumbler_s']}({row['eval2_without_tumbler_n']}) | "
                f"{row['ref_cross50_with_tumbler_s']} / {row['ref_cross50_without_tumbler_s']} | {row['n_pushed']}/{row['n_models']}")
        write_csv(os.path.join(a.out, "sensitivity_push.csv"), sens_rows, list(sens_rows[0].keys()))
        say(f"\n[민감도 2] 문턱별 한 줄 (미는 방식 = {PUSH_KO[a.push_mode]}). 10 mm는 민감도로만 둔다")
        say("  문턱 | ④ 도착 있는 판 · 도착 = 통과인 판 | 평가 2 ④ 도착 − 닿음: 텀블러 넣음 중앙(n, 최소~최대) / 뺌 중앙(n) | 3) 접근 방향")
        cand = []
        for v in (10.0, 20.0, 30.0, thr_rule):
            if v not in cand:
                cand.append(v)
        for v in cand:
            is_rule = v == thr_rule
            if v >= PASS_MM:
                thr_rows.append({"thr_mm": v, "is_plan_rule": int(is_rule), "note": "④ 정의 안 됨 (문턱 ≥ 50)"})
                say(f"  {v:.0f} mm{' (기획 식)' if is_rule else ''}: ④ 정의 안 됨 (문턱 ≥ 50)")
                continue
            b = sens[a.push_mode] if (is_rule and v == thr) else brief(*run_once(loaded, gt, a.push_mode, thr_mm=v))
            w, wo = b["eval2_arrive"]["with_tumbler"], b["eval2_arrive"]["without_tumbler"]
            thr_rows.append({"thr_mm": v, "is_plan_rule": int(is_rule), "note": "기획 식 값" if is_rule else ("민감도로만" if v == 10.0 else "참고"),
                             "n_arrive": b["n_arrive"], "n_used": b["n_used"], "n_arrive_eq_cross": b["n_arrive_eq_cross"],
                             "eval2_with_tumbler_s": w["median_s"], "eval2_with_tumbler_n": w["n"], "eval2_with_min_s": w["min_s"], "eval2_with_max_s": w["max_s"],
                             "eval2_without_tumbler_s": wo["median_s"], "eval2_without_tumbler_n": wo["n"],
                             "dirs": " ".join(f"{k}:{n_}" for k, n_ in sorted(b["dirs"].items()))})
            say(f"  {v:.0f} mm{' (기획 식)' if is_rule else ''}: {b['n_arrive']}/{b['n_used']} · {b['n_arrive_eq_cross']} | {w['median_s']}초 (n={w['n']}, {w['min_s']}~{w['max_s']}) / {wo['median_s']}초 (n={wo['n']}) | {b['dirs']}")
        write_csv(os.path.join(a.out, "sensitivity_threshold.csv"), thr_rows,
                  ["thr_mm", "is_plan_rule", "note", "n_arrive", "n_used", "n_arrive_eq_cross", "eval2_with_tumbler_s", "eval2_with_tumbler_n", "eval2_with_min_s",
                   "eval2_with_max_s", "eval2_without_tumbler_s", "eval2_without_tumbler_n", "dirs"])

    summary = {"plan_sha1": PLAN_SHA1, "revision": "수정 2회차", "push_mode": a.push_mode, "n_takes": len(res), "excluded": [{"take": t["take"], "why": t["exclude"]} for t in ex],
               "tumbler_h_mm": TUMBLER_H_MM, "pose_table": POSE_TABLE, "warnings": [{"take": k, "warn": w} for k, w in warns],
               "stale": {"hand_lines": sum(t["n_hand"] for t in demo), "fresh": sum(t["n_fresh"] for t in demo), "pairs": pp,
                         "px_range": list(PX_NEAR), "px_in_range": pn, "parity_agree_pct": round(100.0 * pa / max(pt_, 1), 1)},
               "push_fit": {"models": len(frows), "differs_rule15": diff15, "no_fit": len(nofit)},
               "noise_floor": {"definition": "정답 닿음 ±0.1초 안 새 손 줄의 0으로 자른 TCP–겉면 거리", "all_three": ts_all, "without_tumbler": ts_nt, "by_group": by_grp,
                               "takes_with_values": len(nt_used), "takes_gt_used": len(gt_used),
                               "ref_near_tip": near_s, "ref_near_tip_by_group": near_grp,
                               "ref_each_tip_replaced": dict(each_s, threshold_mm=thr_each, note="정의 결함으로 대체함"),
                               "ref_zero_lines_signed_tcp": [{"trial": tr, "t": round(t_, 3), "signed_mm": round(sd, 1)} for tr, t_, sd in zl],
                               "ref_signed_tcp": sg_s},
               "arrive_threshold_mm": thr, "arrive_threshold_rule_mm": thr_rule, "noise_p95_mm": p95, "arrive_threshold_without_tumbler_mm": thr_nt,
               "hypothesis_1cm_dropped": bool(drop), "hypothesis_1cm_status": "버림" if drop else "확인 안 됨", "s4_defined": defined,
               "still": {"n": len(still), "range": sr, "sd": ss},
               "by_group": grp_stats, "approach_dirs": dict(dirs_all),
               "eval_box_grasp": e1,
               "eval_lift": {"s4_defined": defined, "arrive_minus_gt": None if not defined else {k: e2a[k] for k in ("with_tumbler", "without_tumbler")},
                             "ref_cross50_minus_gt": {k: e2c[k] for k in ("with_tumbler", "without_tumbler")},
                             "by_trial_arrive": {tr: v for tr, _, v, _ in e2a["rows"]} if defined else None, "by_trial_cross50": {tr: v for tr, _, v, _ in e2c["rows"]}},
               "sensitivity_push": sens_rows, "sensitivity_threshold": thr_rows,
               "occlusion_total": dict(occ_tot),
               "inputs": {"bags": a.bags, "gt": a.gt, "takes": [{"take": n, "group": g, "path": p} for n, g, p, _, _, _ in loaded]}}
    with io.open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with io.open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(out.getvalue())
    if not a.no_plots:
        plots(a.out, res, thr, defined)
    return 0


# ---------- 그래프 ----------
def plots(out_dir, res, thr, defined=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, sub, grid = "#1f1f1f", "#6b6b6b", "#e4e4e4"

    def tidy(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bdbdbd")
        ax.tick_params(colors=sub, labelsize=8)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)

    def label(t):
        return f"{t.get('trial') or t['take']} {KO[t['cls']]}" + ("" if not t.get("pose") else " " + t["pose"])

    leg = [Line2D([], [], marker="o", linestyle="", color=COLORS[c], label=KO[c], markersize=6) for c in ("tumbler", "box", "mouse")]
    # 1. 잡음 바닥: 0으로 자른 TCP 거리 (문턱에 씀) + 가까운 손끝 부호 있는 거리 (참고)
    demo = [t for t in res if t["group"] == "demo20"]
    n_tcp = sum(len(t.get("noise_tcp", [])) for t in demo)
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=130)
    labels = []
    short = {"표시 갈림": "갈림", "정답 없음": "정답×", "한쪽만 표시": "한쪽"}
    for i, t in enumerate(demo):
        col = COLORS.get(t["cls"], sub)
        v = [x["dist"] for x in t.get("noise_tcp", [])]
        ax.scatter([i - 0.12] * len(v), v, s=44, marker="o", color=col, edgecolor="white", linewidth=0.9, zorder=3)
        w = [x["sd"] for x in t.get("noise_near", [])]
        ax.scatter([i + 0.12] * len(w), w, s=40, marker="^", facecolor="white", edgecolor=col, linewidth=1.2, zorder=3)
        tag = "" if not t.get("pose") else "\n" + t["pose"]
        labels.append(f"{t['trial']}" + tag + ("" if t["gt_status"] == "씀" else "\n" + short.get(t["gt_status"], t["gt_status"])) + ("" if v or t["gt_status"] != "씀" else "\n값×"))
    ax.axhline(0, color="#9a9a9a", linewidth=0.9)
    ax.axhline(thr, color=ink, linewidth=1.1, linestyle="--")
    ax.text(len(demo) - 0.5, thr, f" 도착 문턱 {thr:.0f} mm", va="bottom", ha="right", fontsize=9, color=ink)
    ax.axhline(PASS_MM, color="#9a9a9a", linewidth=0.9, linestyle=":")
    ax.text(len(demo) - 0.5, PASS_MM, " 준비 자리 50 mm", va="bottom", ha="right", fontsize=8, color=sub)
    ax.set_xticks(range(len(demo)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("겉면까지 거리 (mm, 밖 +, 안 −)", color=sub, fontsize=9)
    ax.set_title(f"잡음 바닥: 정답 닿음 ±0.1초 안 (시연 20판, TCP 점 {n_tcp}개) · 갈림 = 두 표시자 0.3초 넘게 다름, 정답× = 닿음 없는 판",
                 loc="left", fontsize=10, color=ink)
    kinds = [Line2D([], [], marker="o", linestyle="", color="#555555", label="0으로 자른 TCP 거리 (문턱에 씀)", markersize=6),
             Line2D([], [], marker="^", linestyle="", markerfacecolor="white", markeredgecolor="#555555", label="가까운 손끝, 부호 있음 (참고)", markersize=6)]
    ax.legend(handles=leg + kinds, frameon=False, fontsize=8, loc="upper left", ncol=5)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "noise_floor.png"))
    plt.close(fig)

    # 2. 판마다 거리 시간 그래프 (작은 그림 여러 개)
    used = [t for t in res if not t["exclude"] and t.get("main") is not None]
    cols = 5
    rows = int(math.ceil(len(used) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 2.5 * rows), dpi=120, sharey=True)
    axes = np.atleast_2d(axes)
    for k, ax in enumerate(axes.ravel()):
        if k >= len(used):
            ax.axis("off")
            continue
        t = used[k]
        e = t["episodes"][t["main"]]
        z = e["ref_s"] if e["ref_s"] is not None else (e["cross_s"] if e["cross_s"] is not None else e["t_from"])
        pts = [p for p in t["pts"] if p["ep"] == t["main"]]
        xs, ys = [p["t"] - z for p in pts], [p["dist"] for p in pts]
        for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
            if x1 - x0 <= 0.25:
                ax.plot([x0, x1], [y0, y1], color=COLORS[t["cls"]], linewidth=1.0, alpha=0.55, zorder=2)
        ax.scatter(xs, ys, s=12, color=COLORS[t["cls"]], zorder=3)
        ax.axhline(PASS_MM, color="#9a9a9a", linewidth=0.8, linestyle=":")
        ax.axhline(thr, color=ink, linewidth=0.8, linestyle="--")
        if e["gt_contact_s"] is not None:
            ax.axvline(e["gt_contact_s"] - z, color=ink, linewidth=1.0)
        if e["f5_grasp_s"] is not None:
            ax.axvline(e["f5_grasp_s"] - z, color=sub, linewidth=1.0, linestyle="-.")
        ax.set_xlim(-2.5, 1.5)
        ax.set_ylim(0, 200)
        ax.set_title(label(t), fontsize=9, loc="left", color=ink)
        tidy(ax)
    fig.suptitle(f"TCP–겉면 거리 (mm, 안쪽은 0) · 가로: 닿기 전 기준 시각에서 본 초 · 점선 50 mm, 파선 도착 문턱 {thr:.0f} mm, 실선 정답 닿음, 일점쇄선 F5 잡기 진입 · 점 = 새 손 결과 줄(보간 없음)",
                 fontsize=10, x=0.01, ha="left", color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out_dir, "tcp_distance_by_take.png"))
    plt.close(fig)

    # 3. ①~⑥ 시간선 (합격·불합격 아님)
    marks = [("cross_s", "② 50 mm 통과", "o"), ("jaw_ok_s", "③ 턱 10° 안", "s")] + ([("arrive_s", f"④ 도착 {thr:.0f} mm", "D")] if defined else []) \
        + [("f5_grasp_s", "⑤ F5 잡기 진입", "^"), ("lift_s", "⑥ 들림 3 cm", "v")]
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(used) + 1.6), dpi=130)
    for i, t in enumerate(used):
        e = t["episodes"][t["main"]]
        z = e["cross_s"]
        y = len(used) - 1 - i
        ax.plot([-1, 6], [y, y], color=grid, linewidth=0.8, zorder=1)
        if z is None:
            ax.text(0, y, "50 mm 통과 없음", fontsize=7, color=sub, va="center")
            continue
        for key, _, mk in marks:
            if e[key] is not None:
                ax.scatter([e[key] - z], [y], marker=mk, s=38, color=COLORS[t["cls"]], edgecolor="white", linewidth=0.8, zorder=3)
        if e["gt_contact_s"] is not None:
            ax.scatter([e["gt_contact_s"] - z], [y], marker="|", s=120, color=ink, zorder=4)
    ax.set_yticks(range(len(used)))
    ax.set_yticklabels([label(t) for t in reversed(used)], fontsize=7)
    ax.set_xlim(-1, 6)
    ax.set_xlabel("② 50 mm 통과에서 본 초", color=sub, fontsize=9)
    ax.set_title("로봇 기준 ②~⑥ 시각 (사람 손 녹화, 합격·불합격 판정이 아님)" + ("" if defined else " · ④는 정의 안 됨"), loc="left", fontsize=11, color=ink)
    h = [Line2D([], [], marker=mk, linestyle="", color="#555555", label=lb, markersize=6) for _, lb, mk in marks]
    h.append(Line2D([], [], marker="|", linestyle="", color=ink, label="정답 닿음", markersize=9))
    ax.legend(handles=h + leg, frameon=False, fontsize=7, loc="upper right", ncol=3)
    tidy(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "stage_timeline.png"))
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""물체 위치 정답 측정 분석 (PC, 장비 없이) — AI 비전 프로젝트.

기준 문서: 01 기획/2026-12-11 물체 위치 정답 측정 계획.md (판정 잠금본 sha1 189309f713 + 12-11 고침 C·D·J와 4-4 셈 (계획 4761bf03d3)) 1절·6절. 판정 규칙은 계획 그대로다.
입력: 기록 양식(posgt_20261211.csv), 녹화 폴더(bags\\<날짜>_posgt_<모형>\\P01~P07.{db3,json,_f6.jsonl}).
출력(--out): posgt_result.csv(자리마다), posgt_summary.txt(모형별 주 값·등급·방식 고르기·치우침·MuJoCo 추정),
             posgt_plane.png(종이 좌표 위 점 그림, 숫자만 — 사진 아님).
실행: python -X utf8 posgt_analyze.py --form posgt_20261211.csv --out out
마른 실행(정답 없이 흐름만): python -X utf8 posgt_analyze.py --dry-rec "D:\\AI 비전 프로젝트\\bags\\20261210_test01_box" --dry-point P01 --dry-model box_side --out out_dry

지키는 것
  pregrasp_mvp1.py · pregrasp_targets.py는 고치지 않고 중심 계산에 쓰는 함수만 불러 쓴다
  (load_take, obj_of, axis_median_deg, build_model, fit_radius, DepthSource, choose_push, make_choose, ray_dir, to_plane, plane_axes, ang_diff180).
  판 구간·잡음 바닥은 쓰지 않는다. 녹화는 읽기 전용으로 연다. 컬러 프레임은 --dump-p01을 줄 때만 PC 폴더에 저장한다(볼트에 넣지 않는다).
계획에 숫자가 없어 이 스크립트가 정한 것 (요약에도 적는다)
  A. 쓰는 줄: 손이 없고 대상 물체가 잡힌 줄이 가장 길게 이어진 구간 (1초 미만이면 "손 없는 구간 없음").
  B. 강체 맞춤 잔차는 기준점 4개 가운데 최대로 본다.
  C. 종이 높이는 P01 가운데 프레임에서 기준점 네 곳(반지름 12 mm)과 종이 둘레 띠(기준점 사각형의 1.3~1.5배 사이)에 든 깊이 점의 높이 중앙값.
     흰 종이 안쪽은 깊이가 틀리게 나와 쓰지 않는다 (12-11 첫날 확인에서 −20~−85 mm로 읽힘). 기준점 네 곳과 둘레의 값은 참고로 따로 적는다.
  D. 자동 기준점 찾기는 둘레의 흰 바탕보다 진한 덩어리(21화소 안 가장 밝은 값의 0.8배 아래) 가운데 평면 위 간격이 종이의 기준점 사각형(가로×세로)과 맞는 네 개를 고른다 (배율 ±10%까지).
     속 빈 점을 P1으로 본다 (종이가 돌아가 있어도 맞춘다). 속 빈 점을 못 찾으면 P1이 화면 왼쪽 아래라고 보고 경고한다.
     --fid-json으로 화소를 줄 때는 준 순서(P1~P4)를 그대로 믿는다.
  E. "녹화 없음"(빠뜨린 자리)은 분모에서 빼고 "다시 찍을 것"으로 적는다. 녹화는 있는데 잰 값이 없는 자리(검출 없음, grip_deg 없음, 손 없는 구간 없음)는
     분모에 넣고 "여유 밖"으로 센다. 분모가 6이 아니면 등급을 매기지 않는다 (계획에 없는 등급 규칙).
  F. MuJoCo 6-2 추정: 판정 값 ≤ 그 모형이 들린 가장 큰 어긋남 → "들림", ≥ 못 든 가장 작은 어긋남 → "못 듦", 그 사이 → "모름".
     텀블러는 (5, 15)다 (10 mm는 가정에 따라 갈려 "모름"). |각도 오차| ≥ 30°인 자리는 "못 듦".
  G. 방식 고르기에서 짝이 18보다 적어도 "이긴 자리 ≥ 10"을 그대로 쓴다 (r2 쪽으로 보수적).
  H. 번호 확인: 녹화 폴더의 P*.db3에서 note의 "P0x 버림"을 뺀 수가 양식의 그 녹화 줄 수(7)와 같아야 한다. 같으면 번호 순서대로 양식 줄에 댄다.
     다르면 그 녹화는 "자리 확인 필요"로 판정에서 뺀다.
  J. 배율 맞춘 정답 (12-11 주인 결정): 쌍 거리 비 중앙값이 1.00 ± 0.01을 벗어나면 종이 좌표를 잰 배율(가로 비, 세로 비)만큼 늘려 다시 강체로 맞추고
     그 정답으로 등급을 낸다. 잔차 확인(≤ 3 mm)은 맞춘 뒤 값으로 본다. 가로·세로 비 가운데 하나라도 1.00 ± 0.10 밖이면 맞추지 않고 "정답 불확실"로 둔다.
     배율과 맞추기 전 잔차는 요약에 적는다. 이때 어긋남 값은 깊이 눈금의 mm다 (실제 mm보다 그 배율만큼 크다).
  K. 계획 4-4의 셈 (0° 다시 찍기). 상자·마우스에서 양식에 0° 줄과 45° 줄이 다 있으면 주 6자리 = 각도마다 자리(L·C·R)별로 양식에서 먼저 나온 줄
     (= 먼저 찍은 것). 먼저 찍은 것이 못 잼이어도 두 번째로 바꾸지 않고 분모에 넣어 여유 밖으로 센다 (녹화 없음만 분모에서 뺀다, 정한 것 E).
     "0°만", "45°만"은 참고로 따로 낸다. 한 각도만 있으면 주 등급이 아니라 "45° 자리 등급" 또는 "0°만 (참고)"로 적는다.
     로봇 규칙에 쓸 등급은 상자 옆세움·마우스에서 주 등급과 0°만 등급 가운데 낮은 쪽이다. 방식 고르기와 치우침은 주 6자리(없으면 있는 자리)로 본다.
  I. 종이 방향 (재검수 뒤 잠금): 한 녹화의 등급을 지우는 것은 둘 중 하나일 때만이다. (1) 자동 찾기에서 P1 표지 없음. (2) ‖Δc‖(r2) > 50 mm인 자리가
     6자리 중 절반(3) 이상이고, 종이를 180° 돌렸다고 볼 때의 ‖Δc‖ 중앙값이 실제 중앙값의 절반 아래. 그 밖에는 등급을 그대로 매기고,
     50 mm 넘는 자리는 여유 밖으로 세며 경고만 단다.
첫날 확인: python -X utf8 posgt_analyze.py --check-paper tumbler  → 그 모형 녹화의 종이 확인 줄과 있는 자리만 빨리 본다 (등급 없음).
"""
import argparse
import csv
import glob
import io
import json
import math
import os
import re
import sys

import numpy as np

PLAN_SHA1 = "189309f713"
PLAN_REV_SHA1 = "4761bf03d3"      # 12-11 C·D·J와 4-4(0° 다시 찍기 셈)를 잠근 계획
LIB_DEFAULT = os.environ.get("POSGT_LIB", r"D:\AI 비전 프로젝트\runs\pregrasp_mujoco_20261210")     # 다른 컴퓨터에서는 환경 변수로 바꾼다
BAGS_DEFAULT = os.environ.get("POSGT_BAGS", r"D:\AI 비전 프로젝트\bags")
MODELS = ("tumbler", "box_flat", "box_side", "mouse")
KO = {"tumbler": "텀블러", "box_flat": "상자 눕힘", "box_side": "상자 옆세움", "mouse": "마우스"}
CLS_OF = {"tumbler": "tumbler", "box_flat": "box", "box_side": "box", "mouse": "mouse"}
MARGIN_MM = {"tumbler": 7.5, "box_side": 10.0, "mouse": 10.0}      # 1-3 한쪽 여유 (눕힌 상자 2.5는 판정하지 않음)
JUDGED = ("tumbler", "box_side", "mouse")
FLAT_FAIL_MM = 5.0              # 1-2 눕힌 상자: 턱 축 성분이 이 값을 넘은 자리 수
ANGLE_OUT_DEG = 30.0            # 1-3 각도 규칙 (가정)
PASS_MIN, WARN_MIN = 5, 3       # 1-3 등급: 5/6 이상 통과, 3~4 주의, 2 이하 실패
RESID_MAX_MM = 3.0              # 6-2 확인
RATIO_TOL = 0.01
SCALE_MAX = 0.10                # 정한 것 J: 배율 맞춤을 받는 한계
PAPER_H_MAX_MM = 3.0
PICK_MED_MM, PICK_WINS, PICK_N = 2.0, 10, 18      # 1-5 방식 고르기
ORIENT_MM, ORIENT_MIN_N, ORIENT_FLIP = 50.0, 3, 0.5     # 정한 것 I
HOLLOW_MIN, SOLID_MAX = 0.8, 0.7   # 정한 것 D: 점 가운데 밝기 ÷ 둘레 종이 밝기. 속 빈 점은 이 값 이상, 나머지 셋은 이 값 아래
FID_DARK, FID_BOX, FID_SCALE, FID_TOL_MM = 0.8, 21, 0.10, 8.0   # 정한 것 D: 둘레(21화소 안 가장 밝은 값)의 이 비 아래면 진한 것, 사각형 배율 허용, 귀 자리 허용
NO_REC = "녹화 없음"
MIN_RUN_S = 1.0                 # 정한 것 A
DOT_R_MM, RING_IN, RING_OUT = 12.0, 1.3, 1.5     # 정한 것 C
COLOR_TOPIC = "/device_0/sensor_1/Color_0/image/data"
MJ_LIFT = {"tumbler": (5.0, 15.0), "box_side": (10.0, 15.0), "mouse": (10.0, 15.0), "box_flat": (0.0, 5.0)}   # MuJoCo 노트 6-2: (들린 최대, 못 든 최소) mm
MJ_NOTE = "MuJoCo 노트 6-2 (턱 방향으로만 옮김): 0 mm 15/15, 5 mm 13/15, 10 mm 8/15(가정에 따라 8~12), 15 mm 0/15"
MJ_61 = "MuJoCo 노트 6-1 (2D 어긋남 1.0~26.8 mm일 때): 15/15 → 9/15(r2 중심) · 7/15(반대 방향)"
METHODS = (("r2", "r2 (민다/안 민다)"), ("side", "옆면 점"))
COLOR = {"r2": "#257de0", "side": "#f47230"}


# ---------- 양식 ----------
def parse_form(path):
    """(종이 좌표 {모형: {이름: (x, y)}}, 줄 목록). 머리 주석의 "# [<모형> 종이] P1 x,y / …"를 읽는다."""
    sheets, body = {}, []
    with io.open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.rstrip("\r\n")
            m = re.match(r"#\s*\[(\w+) 종이\]\s*(.*)", line)
            if m:
                pts = {}
                for part in m.group(2).split("/"):
                    k = re.match(r"\s*(\w+)\s+(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*$", part)
                    if k:
                        pts[k.group(1)] = (float(k.group(2)), float(k.group(3)))
                sheets[m.group(1)] = pts
            elif line.strip() and not line.startswith("#"):
                body.append(line)
    rows = list(csv.DictReader(body))
    for r in rows:
        r["note"] = (r.get("note") or "").strip()
        apply_actual(r)
    return sheets, rows


def apply_actual(r):
    """actual 칸(예: C45, R, L0)이 있으면 실제 자리·각도로 바꾼다. 원래 값은 planned에 남긴다."""
    a = (r.get("actual") or "").strip().upper()
    r["planned"] = f"{r.get('spot', '')}{r.get('angle_deg', '')}"
    if not a:
        return r
    m = re.match(r"^([LCR])\s*(\d+)?$", a)
    if not m:
        r["note"] = (r["note"] + " | actual 칸을 못 읽음: " + a).strip(" |")
        return r
    r["spot"] = m.group(1)
    if m.group(2) is not None:
        r["angle_deg"] = m.group(2)
    return r


def find_rec(bags, rec_file, rec_time=""):
    """녹화 폴더. bags\\<날짜>_<rec_file> (장면 이름이 rec_file과 같아야 한다. 다른 이름으로 찍었으면 양식의 rec_file을 고친다).
    날짜가 다른 폴더가 여럿이면 rec_time(앞부분이 폴더 날짜와 맞는 것)이나 가장 뒤 것. (폴더 또는 None, 경고)"""
    rec_file = rec_file.strip()
    c = sorted(d for d in glob.glob(os.path.join(bags, "*_" + rec_file)) if os.path.isdir(d) and re.fullmatch(r"\d{8}_" + re.escape(rec_file), os.path.basename(d)))
    if not c:
        return None, f"녹화 폴더 없음 (bags\\<날짜>_{rec_file}). 다른 장면 이름으로 찍었으면 양식의 rec_file을 그 이름으로 고친다"
    if len(c) == 1:
        return c[0], None
    key = re.sub(r"\D", "", rec_time or "")[:8]
    hit = [d for d in c if key and os.path.basename(d).startswith(key)]
    pick = (hit or c)[-1]
    return pick, f"폴더 {len(c)}개 가운데 {os.path.basename(pick)}을 씀"


def discards_of(notes):
    """note들의 "P0x 버림" → 번호 집합."""
    return {int(n) for t in notes for n in re.findall(r"[Pp]\s*0*(\d{1,2})\s*버림", t or "")}


def seq_map(points, nums, discards):
    """양식의 측정점 이름들(순서대로)과 폴더에 있는 번호들 → ({양식 이름: 실제 번호}, 맞는가, 설명). 정한 것 H."""
    nums = sorted(nums)
    keep = [n for n in nums if n not in discards]
    miss = sorted(d for d in discards if d not in nums)
    if len(keep) == len(points) and not miss:
        m = dict(zip(points, keep))
        moved = [f"{p}←P{n:02d}" for p, n in m.items() if p != f"P{n:02d}"]
        return m, True, ("번호 그대로" if not moved else "버림 " + ", ".join(f"P{d:02d}" for d in sorted(discards)) + " 반영: " + ", ".join(moved))
    m = {p: int(p[1:]) for p in points if p[1:].isdigit() and int(p[1:]) in keep}
    why = f"P*.db3 {len(nums)}개" + (f" (버림 {len(discards)}개 빼고 {len(keep)}개)" if discards else "") + f", 양식 {len(points)}줄"
    if miss:
        why += ", 버림이라 적은 " + ", ".join(f"P{d:02d}" for d in miss) + "이 폴더에 없음"
    return m, False, "자리 확인 필요 — " + why


def folder_files(folder):
    """녹화 폴더 → {번호: _f6.jsonl 경로(없으면 None)} (P*.db3 기준)와 번호별 녹화 시각."""
    out, when = {}, {}
    for p in sorted(glob.glob(os.path.join(folder, "P*.db3"))):
        m = re.fullmatch(r"P(\d+)\.db3", os.path.basename(p))
        if not m:
            continue
        k = int(m.group(1))
        j = p[:-4] + "_f6.jsonl"
        out[k] = j if os.path.exists(j) else None
        try:
            with io.open(p[:-4] + ".json", encoding="utf-8") as f:
                when[k] = json.load(f).get("recorded")
        except (OSError, ValueError):
            when[k] = None
    return out, when


def time_order_ok(when):
    """번호 순서와 녹화 시각 순서가 같은가 (시각이 없는 것은 건너뜀)."""
    t = [when[k] for k in sorted(when) if when[k]]
    return t == sorted(t)


def same_plane(a, b):
    """두 f0_plane이 같은 평면인가 (n, d, 잡은 때)."""
    return a.get("at") == b.get("at") and np.allclose(a["n"], b["n"], atol=1e-9) and abs(float(a["d"]) - float(b["d"])) < 1e-6


# ---------- 종이 → 작업대 평면 ----------
def pix_to_plane(uv, K, plane, mvp):
    """컬러 화소 (u, v)의 시선이 작업대 평면과 만나는 점의 평면 좌표 (x, y)."""
    fx, fy, cx, cy = K
    d = np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fy, 1.0])
    t = -float(plane["d"]) / float(np.asarray(plane["n"], dtype=np.float64) @ d)
    return mvp.to_plane(d * t, plane)[:2]


def plane_to_pix(xy, K, plane, mvp, h=0.0):
    """평면 좌표 (x, y, 높이 h) → 컬러 화소. pix_to_plane의 거꾸로 (시험·마른 실행용)."""
    n = np.asarray(plane["n"], dtype=np.float64)
    ex, ey = mvp.plane_axes(n)
    P = xy[0] * ex + xy[1] * ey + (h - float(plane["d"])) * n
    return np.array([K[0] * P[0] / P[2] + K[2], K[1] * P[1] / P[2] + K[3]])


def rigid_fit(A, B, reflect=False):
    """B ≈ R·A + t (회전 + 이동, 배율 1.0). A, B = N×2. (R, t, 점마다 잔차). reflect면 뒤집힌 맞춤(순서 틀림 진단용)."""
    A, B = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T)) * (-1.0 if reflect else 1.0)])
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    return R, t, np.linalg.norm((A @ R.T + t) - B, axis=1)


def pair_ratios(A, B):
    """6쌍의 거리 비 (시선 교점 ÷ 자로 잰 값)."""
    out = []
    for i in range(len(A)):
        for j in range(i + 1, len(A)):
            out.append(float(np.linalg.norm(np.subtract(B[i], B[j])) / np.linalg.norm(np.subtract(A[i], A[j]))))
    return out


def sheet_fit(sheet, pix, K, plane, mvp):
    """기준점 화소 4개(P1~P4 순) → 종이 변환과 확인 두 가지. 종이 높이는 따로 붙인다.
    쌍 거리 비가 벗어나면 종이 좌표를 잰 배율만큼 늘려 다시 맞춘다 (정한 것 J). 그때 "scale" = (가로, 세로), 아니면 (1, 1)."""
    A = np.array([sheet[k] for k in ("P1", "P2", "P3", "P4")])
    B = np.array([pix_to_plane(p, K, plane, mvp) for p in pix])
    R, t, res = rigid_fit(A, B)
    _, _, res_m = rigid_fit(A, B, reflect=True)
    ratios = pair_ratios(A, B)                           # 순서: P1P2, P1P3, P1P4, P2P3, P2P4, P3P4
    rh, rv, med = (ratios[0] + ratios[5]) / 2.0, (ratios[2] + ratios[3]) / 2.0, float(np.median(ratios))
    scale, rigid_max, scaled = np.ones(2), float(res.max()), False
    if abs(med - 1.0) > RATIO_TOL and abs(rh - 1.0) <= SCALE_MAX and abs(rv - 1.0) <= SCALE_MAX:
        scale, scaled = np.array([rh, rv]), True
        R, t, res = rigid_fit(A * scale, B)
        _, _, res_m = rigid_fit(A * scale, B, reflect=True)
    return {"ratio_h": rh, "ratio_v": rv, "R": R, "t": t, "rot_deg": math.degrees(math.atan2(R[1, 0], R[0, 0])), "resid": [float(x) for x in res], "resid_max": float(res.max()),
            "resid_reflect_max": float(res_m.max()), "ratios": ratios, "ratio_med": med, "fid_plane": B, "scale": scale, "scaled": scaled, "resid_rigid_max": rigid_max}


def scale_text(f):
    """배율 맞춘 정답을 썼을 때의 덧글 (정한 것 J)."""
    if not f.get("scaled"):
        return ""
    return f" → 잰 배율로 맞춘 정답 (가로 ×{f['scale'][0]:.4f}, 세로 ×{f['scale'][1]:.4f}; 맞추기 전 잔차 최대 {f['resid_rigid_max']:.2f} mm, 어긋남 값은 깊이 눈금 mm)"


def parts_text(parts):
    """종이 높이의 참고 값 (기준점 네 곳, 둘레)."""
    if not parts:
        return ""
    f = lambda x: "?" if x is None else f"{x:.1f}"
    return "; 참고: P1~P4 " + "/".join(f(x) for x in parts["dots"]) + ", 둘레 " + f(parts["ring"])


def sheet_checks(fit, paper_h):
    """6-2 확인 세 가지. (통과 여부, 까닭 목록)"""
    why = []
    if fit["resid_max"] > RESID_MAX_MM:
        why.append(f"강체 맞춤 잔차 {fit['resid_max']:.1f} mm > {RESID_MAX_MM:g}" + (" (뒤집힌 맞춤이 더 잘 맞음 → 기준점 순서 확인)" if fit["resid_reflect_max"] < fit["resid_max"] / 2 else ""))
    if abs(fit["ratio_med"] - 1.0) > RATIO_TOL and not fit.get("scaled"):
        why.append(f"쌍 거리 비 중앙값 {fit['ratio_med']:.3f} (1.00 ± {RATIO_TOL:g} 밖)")
    if paper_h is None:
        why.append("종이 높이를 못 잼 (깊이 점 없음)")
    elif abs(paper_h) > PAPER_H_MAX_MM:
        why.append(f"종이 높이 중앙값 {paper_h:.1f} mm (|h| > {PAPER_H_MAX_MM:g})")
    return (not why), why


def to_table(sheet_xy, fit):
    return fit["R"] @ (np.asarray(sheet_xy, dtype=np.float64) * fit.get("scale", 1.0)) + fit["t"]


def to_sheet(table_xy, fit):
    return (fit["R"].T @ (np.asarray(table_xy, dtype=np.float64) - fit["t"])) / fit.get("scale", 1.0)


def order_fiducials(pts):
    """화면 위 점 4개 → P1 왼쪽 아래, P2 오른쪽 아래, P3 오른쪽 위, P4 왼쪽 위 (화면 v는 아래로 커진다). 사분면에 하나씩이 아니면 None."""
    pts = np.asarray(pts, dtype=np.float64)
    c = pts.mean(0)
    out = {}
    for p in pts:
        key = ("P1" if p[1] > c[1] else "P4") if p[0] < c[0] else ("P2" if p[1] > c[1] else "P3")
        if key in out:
            return None
        out[key] = p
    return [out[k] for k in ("P1", "P2", "P3", "P4")]


def dark_blobs(g):
    """밝은 바탕 위의 진한 덩어리 (정한 것 D). [(u, v)] — 밝기 가중 중심."""
    import cv2
    gf = g.astype(np.float32)
    loc = cv2.dilate(gf, np.ones((FID_BOX, FID_BOX), np.uint8))      # 둘레에서 가장 밝은 값 = 종이 흰 바탕 (종이 가장자리 쪽에서도 낮아지지 않는다)
    thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((gf < FID_DARK * loc) & (loc > thr)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(dark, 8)
    blobs = []
    for i in range(1, n2):
        a, w, h = st2[i, cv2.CC_STAT_AREA], st2[i, cv2.CC_STAT_WIDTH], st2[i, cv2.CC_STAT_HEIGHT]
        if 12 <= a <= 600 and max(w, h) <= 3 * min(w, h) and a >= 0.35 * w * h:
            yy, xx = np.nonzero(lab2 == i)
            x0, y0 = st2[i, cv2.CC_STAT_LEFT], st2[i, cv2.CC_STAT_TOP]
            ref = float(np.percentile(gf[max(y0 - 8, 0):y0 + h + 8, max(x0 - 8, 0):x0 + w + 8], 90))    # 둘레 종이 밝기 (가장자리 쪽으로 치우치지 않게 한 값으로)
            wgt = np.clip(ref - gf[yy, xx], 1e-3, None).astype(np.float64)
            blobs.append((float((xx * wgt).sum() / wgt.sum()), float((yy * wgt).sum() / wgt.sum())))
    return blobs


def pick_rect(Q, w_mm, h_mm):
    """평면 좌표 점들에서 가로 w × 세로 h 사각형을 이루는 네 점의 번호 (없으면 None). 배율은 ±FID_SCALE까지."""
    Q = np.asarray(Q, dtype=np.float64)
    best = None
    for i in range(len(Q)):
        for j in range(len(Q)):
            if i == j:
                continue
            e = Q[j] - Q[i]
            s = float(np.linalg.norm(e)) / w_mm
            if abs(s - 1.0) > FID_SCALE:
                continue
            perp = np.array([-e[1], e[0]]) / np.linalg.norm(e) * h_mm * s
            d3, d4 = np.linalg.norm(Q - (Q[j] + perp), axis=1), np.linalg.norm(Q - (Q[i] + perp), axis=1)
            k, l = int(np.argmin(d3)), int(np.argmin(d4))
            if len({i, j, k, l}) < 4 or d3[k] > FID_TOL_MM or d4[l] > FID_TOL_MM:
                continue
            if best is None or d3[k] + d4[l] < best[0]:
                best = (float(d3[k] + d4[l]), [i, j, k, l])
    return best[1] if best else None


def find_fiducials(bgr, sheet, K, plane, mvp):
    """빈 종이 프레임에서 기준점 4개를 찾는다 (정한 것 D).
    (P1~P4 화소 또는 None, 설명, 방향 표지: "표지 확인" | "표지로 돌림 n×90°" | "표지 없음" | None)"""
    import cv2
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blobs = dark_blobs(g)
    if len(blobs) < 4:
        return None, f"진한 점 {len(blobs)}개 (4개 필요)", None
    blobs = blobs[:200]
    Q = [pix_to_plane(b, K, plane, mvp) for b in blobs]
    w_mm = float(np.linalg.norm(np.subtract(sheet["P2"], sheet["P1"])))
    h_mm = float(np.linalg.norm(np.subtract(sheet["P4"], sheet["P1"])))
    idx = pick_rect(Q, w_mm, h_mm)
    if idx is None:
        return None, f"진한 점 {len(blobs)}개 가운데 {w_mm:.0f}×{h_mm:.0f} mm 사각형을 이루는 넷이 없음", None
    o = order_fiducials([np.array(blobs[k]) for k in idx])
    if not o:
        return None, "네 점이 사분면에 하나씩 놓이지 않음", None
    how = f"자동 (진한 점 {len(blobs)}개 가운데 {w_mm:.0f}×{h_mm:.0f} mm 사각형을 이루는 4개)"
    sc = []
    for p in o:                                          # 점 가운데 밝기 ÷ 둘레 종이 밝기 (속 빈 P1만 밝다)
        u, v = int(round(p[0])), int(round(p[1]))
        ref = float(np.percentile(g[max(v - 12, 0):v + 13, max(u - 12, 0):u + 13], 90))
        sc.append(float(g[max(v - 1, 0):v + 2, max(u - 1, 0):u + 2].mean()) / max(ref, 1.0))
    i = int(np.argmax(sc))
    how += " | 점 가운데 밝기 비 " + "/".join(f"{x:.2f}" for x in sc)
    if sc[i] < HOLLOW_MIN or sorted(sc)[-2] >= SOLID_MAX:
        return o, how, "표지 없음"
    return o[i:] + o[:i], how, ("표지 확인" if i == 0 else f"표지로 돌림 {i}×90°")


def color_frame(db3, w=640, h=480):
    """.db3 가운데 컬러 프레임 (bgr8). 읽기 전용."""
    import sqlite3
    c = sqlite3.connect("file:" + db3.replace("\\", "/") + "?mode=ro", uri=True)
    try:
        tid = next(i for i, name in c.execute("select id,name from topics") if name == COLOR_TOPIC)
        ids = [i for (i,) in c.execute("select id from messages where topic_id=? order by id", (tid,))]
        d = c.execute("select data from messages where id=?", (ids[len(ids) // 2],)).fetchone()[0]
    finally:
        c.close()
    k = d.find(b"\x89PNG\r\n\x1a\n")
    if k >= 0:
        import cv2
        return cv2.imdecode(np.frombuffer(d, np.uint8, offset=k), cv2.IMREAD_COLOR)
    img = np.frombuffer(d, dtype=np.uint8, offset=len(d) - w * h * 3).reshape(h, w, 3)
    return img[:, :, ::-1].copy() if b"rgb8" in d[:len(d) - w * h * 3] else img       # 머리의 인코딩 이름이 rgb8이면 bgr로 바꾼다 (이 녹화들은 bgr8)


def in_quad(P, quad):
    """볼록 사각형(꼭짓점 순서대로) 안의 점인가. P = N×2."""
    s = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        s.append((b[0] - a[0]) * (P[:, 1] - a[1]) - (b[1] - a[1]) * (P[:, 0] - a[0]))
    s = np.array(s)
    return np.all(s >= 0, axis=0) | np.all(s <= 0, axis=0)


def paper_height(ds, quad_plane, mvp):
    """P01 가운데 깊이 프레임에서 기준점 네 곳과 종이 둘레 띠의 높이 중앙값 (정한 것 C). 흰 종이 안쪽은 쓰지 않는다.
    (mm 또는 None, 점 수, 참고 {"dots": [네 곳], "ring": 둘레})"""
    c = ds._open()
    try:
        p = ds.par
        z = ds._frame(c, p["ids"][len(p["ids"]) // 2]).astype(np.float64) * p["units"] * 1000.0
    finally:
        c.close()
    us, vs = np.meshgrid(np.arange(p["w"], dtype=np.float64), np.arange(p["h"], dtype=np.float64))
    P = np.stack([(us - p["ppx"]) / p["fx"] * z, (vs - p["ppy"]) / p["fy"] * z, z], axis=-1) @ p["R"].T + p["T"]
    n = np.asarray(ds.plane["n"], dtype=np.float64)
    ex, ey = mvp.plane_axes(n)
    ok = z > 0
    xy = np.stack([P[ok] @ ex, P[ok] @ ey], axis=1)
    hgt = P[ok] @ n + float(ds.plane["d"])
    q = np.asarray(quad_plane, dtype=np.float64)
    grow = lambda k: q.mean(0) + (q - q.mean(0)) * k
    ring = in_quad(xy, grow(RING_OUT)) & ~in_quad(xy, grow(RING_IN))
    dots = [np.hypot(xy[:, 0] - a[0], xy[:, 1] - a[1]) <= DOT_R_MM for a in q]
    med = lambda m: float(np.median(hgt[m])) if m.any() else None
    sel = ring | dots[0] | dots[1] | dots[2] | dots[3]
    parts = {"dots": [med(m) for m in dots], "ring": med(ring)}
    return (med(sel), int(sel.sum()), parts) if sel.any() else (None, 0, parts)


# ---------- 카메라 중심 두 방식 ----------
def longest_run(lines, cls, mvp):
    """손이 없고 대상이 잡힌 줄이 가장 길게 이어진 구간 (정한 것 A)."""
    best, cur = [], []
    for l in lines:
        if l["hand"] is None and mvp.obj_of(l, cls):
            cur.append(l)
        else:
            if len(cur) > len(best):
                best = cur
            cur = []
    return cur if len(cur) > len(best) else best


def measure_point(jsonl, model, mvp, tg):
    """한 측정점 → 카메라 중심 두 방식. 중심 계산 함수만 부른다."""
    meta, lines = mvp.load_take(jsonl)
    plane, dims, cls = meta["f0_plane"], meta["f45_config"]["object_dims_mm"], CLS_OF[model]
    out = {"n_lines": len(lines), "n_hand": sum(1 for l in lines if l["hand"]), "status": "ok", "warn": [], "c": {}, "info": {}, "plane": plane}
    sel = longest_run(lines, cls, mvp)
    dur = (sel[-1]["cam_ts_ms"] - sel[0]["cam_ts_ms"]) / 1000.0 if sel else 0.0
    out["n_used"], out["used_s"] = len(sel), round(dur, 2)
    if dur < MIN_RUN_S:
        out["status"] = f"손 없는 구간 없음 (가장 긴 구간 {dur:.2f}초 < {MIN_RUN_S:g}초)" if out["n_hand"] else "검출 없음"
        return out
    objs = [mvp.obj_of(l, cls) for l in sel]
    xyz = np.median(np.asarray([o["xyz"] for o in objs], dtype=np.float64), axis=0)
    g = mvp.axis_median_deg([o.get("grip_deg") for o in objs])
    pose = {"box_flat": mvp.LYING, "box_side": mvp.SIDE}.get(model)
    if cls == "box":
        by_h = mvp.box_pose("posgt", float(mvp.to_plane(xyz, plane)[2]), {})[0]
        if by_h != pose:
            out["warn"].append(f"높이 규칙으로는 {by_h} (양식은 {pose})")
    m_push = mvp.build_model(cls, xyz, g, plane, dims, pose, mvp.TUMBLER_H_MM, "always")
    m_no = mvp.build_model(cls, xyz, g, plane, dims, pose, mvp.TUMBLER_H_MM, "never")
    if m_push is None:
        out["status"] = "grip_deg 없음"
        return out
    out.update({"grip_deg": g, "foot": m_push["foot"], "ray": tg.ray_dir(m_push), "ref_h_mm": m_push["ref_h_mm"]})
    db3 = jsonl[:-len("_f6.jsonl")] + ".db3"
    pts = mvp.DepthSource(db3, plane).points(sel[0]["cam_ts_ms"], sel[-1]["cam_ts_ms"], xyz, mvp.fit_radius(m_push)) if os.path.exists(db3) else None
    out["n_pts"] = 0 if pts is None else int(len(pts))
    if pts is None or len(pts) < mvp.FIT_MIN_PTS:
        m = mvp.build_model(cls, xyz, g, plane, dims, pose, mvp.TUMBLER_H_MM, "rule15")      # MVP-1과 같은 물러서기
        out["warn"].append(f"깊이 점 {out['n_pts']}개 (최소 {mvp.FIT_MIN_PTS}) → 15 mm 규칙, 옆면 점 방식 없음")
        out["c"]["r2"] = np.asarray(m["c"], dtype=np.float64)
        return out
    m, info = mvp.choose_push(m_push, m_no, pts)
    out["c"]["r2"], out["info"]["r2"] = np.asarray(m["c"], dtype=np.float64), info
    m2, info2 = tg.make_choose(True, True)(m_push, m_no, pts)
    out["info"]["side"] = info2
    if "side_t_mm" in info2:
        out["c"]["side"] = np.asarray(m2["c"], dtype=np.float64)
    else:
        out["warn"].append(info2.get("side_note", "옆면 점 방식으로 못 풂"))
    return out


# ---------- 판정 (계획 1절) ----------
def judge(model, c, gt_c, dir_deg, grip_deg, ray, mvp):
    """한 자리, 한 방식. dir_deg = 종이 방향 선의 평면 각도, grip_deg = 카메라 값."""
    d = np.asarray(c, dtype=np.float64) - np.asarray(gt_c, dtype=np.float64)
    o = {"dx": float(d[0]), "dy": float(d[1]), "norm": float(np.linalg.norm(d)), "ray": float(d @ ray), "perp": float(d @ np.array([-ray[1], ray[0]]))}
    if model == "tumbler":
        o.update({"value": o["norm"], "signed": o["ray"], "ang_err": None})
    else:
        a = math.radians(grip_deg)
        b = math.radians(dir_deg + 90.0)
        o["jaw"] = float(d @ np.array([math.cos(a), math.sin(a)]))
        o["gt_axis"] = float(d @ np.array([math.cos(b), math.sin(b)]))
        o["finger"] = float(d @ np.array([-math.sin(a), math.cos(a)]))
        o["ang_err"] = float(mvp.ang_diff180(grip_deg, dir_deg + 90.0))
        o.update({"value": abs(o["jaw"]), "signed": o["jaw"]})
    o["angle_out"] = bool(o["ang_err"] is not None and abs(o["ang_err"]) >= ANGLE_OUT_DEG)
    if model in MARGIN_MM:
        o["within"] = bool(o["value"] <= MARGIN_MM[model] and not o["angle_out"])
    else:
        o["within"] = None                               # 눕힌 상자는 판정하지 않음
    return o


def grade(n_in, denom):
    if denom != 6:
        return "등급 없음 (분모가 6이 아님)" if denom else "판정 못 함 ([1]의 정답 불확실·자리 확인 필요·종이 방향 확인, 또는 녹화 없음)"
    return "통과" if n_in >= PASS_MIN else ("주의" if n_in >= WARN_MIN else "실패")


def pick_method(pairs):
    """pairs = [(r2 판정 값, 옆면 점 판정 값)] (판정하는 3모형). 1-5 그대로."""
    d = [a - b for a, b in pairs]
    if not d:
        return {"n": 0, "median": None, "wins": 0, "pick": "r2", "why": "짝 없음"}
    med, wins = float(np.median(d)), sum(1 for x in d if x > 0)
    side = med > PICK_MED_MM and wins >= PICK_WINS
    return {"n": len(d), "median": med, "wins": wins, "pick": "side" if side else "r2",
            "why": f"d = r2 판정 값 − 옆면 점 판정 값 (d > 0이면 옆면 점이 나음). median(d) {med:.2f} mm ({'>' if med > PICK_MED_MM else '≤'} {PICK_MED_MM:g}), 옆면 점이 이긴 자리 {wins}/{len(d)} (기준 {PICK_WINS}/{PICK_N})"}


def bias(signed):
    """한 녹화 6자리의 부호가 모두 같은가 (0은 부호 없음)."""
    s = [x for x in signed if x is not None]
    return len(s) == 6 and (all(x > 0 for x in s) or all(x < 0 for x in s))


def mj_guess(model, value, angle_out=False):
    lift, fail = MJ_LIFT[model]
    if angle_out:
        return "못 듦"
    return "들림" if value <= lift else ("못 듦" if value >= fail else "모름")


def flip180(sheet_xy, sheet):
    """종이를 180° 돌려 붙였다고 볼 때 그 자리의 종이 좌표 (기준점 넷의 가운데를 중심으로 돌림)."""
    c = np.mean([sheet[k] for k in ("P1", "P2", "P3", "P4")], axis=0)
    return 2.0 * c - np.asarray(sheet_xy, dtype=np.float64)


# ---------- 흐름 ----------
def load_lib(lib):
    sys.path.insert(0, lib)
    import pregrasp_mvp1 as mvp
    import pregrasp_targets as tg
    return mvp, tg


def analyze(sheets, rows, files_of, mvp, tg, fid=None, fake_fid=None, log=print):
    """files_of(rec_file) → (폴더 또는 None, {번호: _f6.jsonl 경로 또는 None}, {번호: 녹화 시각}, 경고 또는 None).
    fid = {rec_file: 화소 4개 (P1~P4 순)}. fake_fid(rec_file, sheet, K, plane) → 화소 4개 (마른 실행)."""
    recs, out, paths = {}, [], {}
    for rec in dict.fromkeys(r["rec_file"] for r in rows):
        rr = [r for r in rows if r["rec_file"] == rec]
        model = next((r["model"] for r in rr if r["model"] in MODELS), None)
        folder, files, when, warn = files_of(rec)
        info = {"rec": rec, "model": model, "ok": False, "why": [], "fit": None, "paper_h": None, "fid_how": None, "orient": None, "plane": None, "suspect": None,
                "folder": folder, "n_files": len(files), "when": when, "time_ok": time_order_ok(when), "find_warn": warn}
        recs[rec] = info
        if folder is None:
            mapping, info["seq_ok"], info["seq_why"] = {}, False, warn or "녹화 폴더 없음"
        else:
            mapping, info["seq_ok"], info["seq_why"] = seq_map([r["point"] for r in rr], files.keys(), discards_of([r["note"] for r in rr]))
        for r in rr:
            k = mapping.get(r["point"])
            paths[(rec, r["point"])] = (files.get(k), k)
        p01 = next((r for r in rr if r["model"] == "none"), None)
        path = paths[(rec, p01["point"])][0] if p01 else None
        if model not in sheets or not all(k in sheets[model] for k in ("P1", "P2", "P3", "P4", "L", "C", "R")):
            info["why"].append("양식 머리에 종이 좌표가 없음")
            continue
        if not path:
            info["why"].append("빈 종이(P01) 녹화 없음")
            continue
        with io.open(path[:-len("_f6.jsonl")] + ".json", encoding="utf-8") as f:
            meta = json.load(f)
        plane, K, db3 = meta["f0_plane"], meta["f0_plane"]["K"], path[:-len("_f6.jsonl")] + ".db3"
        info["plane"] = plane
        if fake_fid:
            pix, info["fid_how"], info["orient"] = fake_fid(rec, sheets[model], K, plane), "가짜 (마른 실행)", "가짜"
        elif fid and rec in fid:
            pix, info["fid_how"], info["orient"] = fid[rec], "사람이 찍음 (--fid-json)", "준 순서를 믿음"
        else:
            pix, info["fid_how"], info["orient"] = find_fiducials(color_frame(db3), sheets[model], K, plane, mvp) if os.path.exists(db3) else (None, ".db3 없음", None)
        if pix is None:
            info["why"].append("기준점을 못 찾음: " + str(info["fid_how"]) + " → P01 프레임을 PC에서 열어 화소를 찍고 --fid-json으로 준다")
            continue
        info["pix"] = [[round(float(x), 1) for x in p] for p in pix]
        info["fit"] = sheet_fit(sheets[model], pix, K, plane, mvp)
        info["paper_h"], info["paper_n"], info["paper_parts"] = paper_height(mvp.DepthSource(db3, plane), info["fit"]["fid_plane"], mvp) if os.path.exists(db3) else (None, 0, None)
        info["ok"], info["why"] = sheet_checks(info["fit"], info["paper_h"])
    for r in rows:
        if r["model"] not in MODELS:
            continue
        info = recs[r["rec_file"]]
        o = {"rec_file": r["rec_file"], "point": r["point"], "model": r["model"], "spot": r["spot"], "angle_deg": float(r["angle_deg"] or 0), "planned": r["planned"],
             "note": r["note"], "status": "ok", "warn": [], "j": {}}
        out.append(o)
        if "종이 밀림" in r["note"]:
            o["warn"].append("note에 종이 밀림 — 이 모형은 새 장면 이름으로 P01부터 다시 찍어야 한다 (계획 4-3)")
        path, num = paths[(r["rec_file"], r["point"])]
        o["file"] = "" if num is None else f"P{num:02d}"
        if not path:
            o["status"] = NO_REC
            continue
        log(f"  {r['rec_file']} {r['point']} {r['spot']}{r['angle_deg']} …")
        m = measure_point(path, r["model"], mvp, tg)
        o.update({k: m.get(k) for k in ("status", "n_lines", "n_hand", "n_used", "used_s", "grip_deg", "n_pts", "ref_h_mm")})
        o["warn"] += m["warn"]
        o["cam"] = m["c"]
        if info["plane"] is not None and not same_plane(m["plane"], info["plane"]):
            o["warn"].append(f"이 점의 f0_plane(잡은 때 {m['plane'].get('at')})이 P01({info['plane'].get('at')})과 다름 — 평면을 중간에 다시 잡았는지 확인")
        if info["fit"] is None or r["spot"] not in sheets[r["model"]]:
            continue
        fit, sheet = info["fit"], sheets[r["model"]]
        o["gt_c"] = to_table(sheet[r["spot"]], fit)
        o["dir_deg"] = o["angle_deg"] + fit["rot_deg"]
        o["gt_sheet"] = sheet[r["spot"]]
        for key, c in m["c"].items():
            o["j"][key] = judge(r["model"], c, o["gt_c"], o["dir_deg"], m["grip_deg"], m["ray"], mvp)
            o["j"][key]["c_sheet"] = to_sheet(c, fit)
            o["j"][key]["norm_flip"] = float(np.linalg.norm(np.asarray(c) - to_table(flip180(sheet[r["spot"]], sheet), fit)))
    for o in out:
        for j in o["j"].values():
            mark_far(j)
    for rec, info in recs.items():                       # 정한 것 I: 등급을 지울지
        js = [o["j"].get("r2") or o["j"].get("side") for o in out if o["rec_file"] == rec]
        js = [j for j in js if j]
        info["suspect"], info["far_warn"] = orient_suspect([j["norm"] for j in js], [j["norm_flip"] for j in js], info["orient"])
    for o in out:
        i = recs[o["rec_file"]]
        o["gt_ok"] = bool(i["ok"] and i["seq_ok"] and not i["suspect"])
    return recs, out


def mark_far(j):
    """정한 것 I: ‖Δc‖ > 50 mm인 자리는 여유 밖으로 센다 (눕힌 상자는 판정하지 않으므로 표시만)."""
    j["far"] = bool(j["norm"] > ORIENT_MM)
    if j["far"] and j["within"] is not None:
        j["within"] = False
    return j


def orient_suspect(norms, norms_flip, orient=None):
    """정한 것 I. (등급을 지우는 까닭 또는 None, 경고만 다는 글 또는 None)."""
    big = sum(1 for x in norms if x > ORIENT_MM)
    txt = None
    if big:
        txt = (f"‖Δc‖ > {ORIENT_MM:g} mm인 자리 {big}/{len(norms)} (여유 밖으로 셈). ‖Δc‖ 중앙값 {np.median(norms):.1f} mm, "
               f"종이를 180° 돌렸다고 보면 {np.median(norms_flip):.1f} mm")
    if orient == "표지 없음":
        return "종이 방향 확인 — P1 표지(속 빈 점)를 못 찾음" + (". " + txt if txt else ""), None
    if big >= ORIENT_MIN_N and np.median(norms_flip) < ORIENT_FLIP * np.median(norms):
        return "종이 방향(180°)·자리 순서 확인 — " + txt, None
    return None, txt


GRADE_RANK = {"실패": 0, "주의": 1, "통과": 2}
LABEL_45 = "45° 자리 등급 (3자리 × 2번, 0° 없음)"
LABEL_0 = "0°만 (참고. 양식에 45° 줄이 없어 주 등급을 내지 못한다 → 12-11 양식과 합친 양식으로 돌린다)"
LABEL_MAIN = "주 등급 (계획 4-4: 0°·45° 자리마다 먼저 찍은 것)"


def split_sets(rr, model):
    """계획 4-4의 셈 (정한 것 K). → (이름, 주로 보이는 줄들, 계획의 주 등급인가, 참고 [(이름, 줄들)])"""
    if model == "tumbler":
        return "", rr, True, []
    a0 = [o for o in rr if round(float(o["angle_deg"])) == 0]
    a45 = [o for o in rr if round(float(o["angle_deg"])) == 45]
    first = lambda rows: [next(o for o in rows if o["spot"] == s) for s in ("L", "C", "R") if any(o["spot"] == s for o in rows)]
    if a0 and a45 and len(a0) + len(a45) == len(rr):
        if len(a0) == 3 and len(a45) == 3:
            return "", rr, True, []                      # 계획 4-2 그대로 찍은 6자리
        return LABEL_MAIN, first(a0) + first(a45), True, [("0°만 (참고)", a0), ("45°만 (참고)", a45)]
    if a45 and len(a45) == len(rr):
        return LABEL_45, rr, False, []
    if a0 and len(a0) == len(rr):
        return LABEL_0, rr, False, []
    return "", rr, True, []


def set_stats(rr, model, key):
    """한 묶음(주 6자리, 0°만, 45°만 …)의 주 값·등급·치우침."""
    ok = [o for o in rr if o["gt_ok"] and o["status"] != NO_REC]          # 정한 것 E: 녹화 없음은 분모에서 뺀다
    js = [o["j"][key] for o in ok if key in o["j"]]
    vals = [j["value"] for j in js]
    s = {"n_rows": len(rr), "denom": len(ok), "n_meas": len(vals), "n_norec": sum(1 for o in rr if o["status"] == NO_REC),
         "n_nomeas": len(ok) - len(vals), "median": float(np.median(vals)) if vals else None, "max": max(vals) if vals else None,
         "norms": [j["norm"] for j in js], "angle_out": sum(1 for j in js if j["angle_out"]),
         "bias": bias([o["j"][key]["signed"] if key in o["j"] else None for o in ok])}
    if model in MARGIN_MM:
        s["n_in"] = sum(1 for j in js if j["within"])
        s["grade"] = grade(s["n_in"], s["denom"])
    else:
        s["over5"] = sum(1 for v in vals if v > FLAT_FAIL_MM)
    s["mj"] = [mj_guess(model, j["value"], j["angle_out"]) for j in js]
    return s


def robot_grade(main, zero):
    """로봇 규칙에 쓸 등급 (계획 4-4): 주 등급과 0°만 등급 가운데 낮은 쪽. 둘 중 하나라도 등급이 없으면 None."""
    if main not in GRADE_RANK or zero not in GRADE_RANK:
        return None
    return main if GRADE_RANK[main] <= GRADE_RANK[zero] else zero


def summarize(recs, out):
    """모형·방식마다 주 값, 등급, 중앙값, 최대, 치우침. 방식 고르기. 계획 4-4의 셈은 split_sets."""
    S, used = {}, []
    for model in MODELS:
        label, rows, is_main, refs = split_sets([o for o in out if o["model"] == model], model)
        if model in JUDGED:
            used += rows
        for key, _ in METHODS:
            s = set_stats(rows, model, key)
            s.update({"label": label, "is_main": is_main, "refs": [(nm, set_stats(r, model, key)) for nm, r in refs], "robot": None})
            if model in ("box_side", "mouse") and label == LABEL_MAIN:
                z = next(x for nm, x in s["refs"] if nm.startswith("0°만"))
                s["robot"] = (robot_grade(s["grade"], z["grade"]), s["grade"], z["grade"])
            S[(model, key)] = s
    pairs = [(o["j"]["r2"]["value"], o["j"]["side"]["value"]) for o in used if o["gt_ok"] and "r2" in o["j"] and "side" in o["j"]]
    return S, pick_method(pairs)


F = lambda x, nd=1: "" if x is None else (f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else str(x))


def write_csv(path, out):
    cols = ["rec_file", "point", "file", "model", "spot", "angle_deg", "planned", "status", "gt_ok", "gt_x", "gt_y", "dir_deg", "grip_deg", "ang_err", "angle_out",
            "n_lines", "n_hand", "n_used", "used_s", "n_pts", "ref_h_mm"]
    per = ["c_x", "c_y", "dx", "dy", "norm", "ray", "perp", "jaw", "gt_axis", "finger", "value", "within", "mj_guess", "norm_flip180"]
    cols += [f"{k}_{p}" for k, _ in METHODS for p in per] + ["warn", "note"]
    with io.open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for o in out:
            j0 = o["j"].get("r2") or o["j"].get("side") or {}
            row = [o["rec_file"], o["point"], o.get("file", ""), o["model"], o["spot"], F(o["angle_deg"], 0), o["planned"], o["status"], o["gt_ok"],
                   F(o["gt_c"][0]) if "gt_c" in o else "", F(o["gt_c"][1]) if "gt_c" in o else "", F(o.get("dir_deg")), F(o.get("grip_deg")),
                   F(j0.get("ang_err")), j0.get("angle_out", ""), o.get("n_lines", ""), o.get("n_hand", ""), o.get("n_used", ""), o.get("used_s", ""), o.get("n_pts", ""), F(o.get("ref_h_mm"))]
            for k, _ in METHODS:
                j, c = o["j"].get(k), (o.get("cam") or {}).get(k)
                row += [F(c[0]) if c is not None else "", F(c[1]) if c is not None else ""]
                row += [F(j.get(p)) if j else "" for p in ("dx", "dy", "norm", "ray", "perp", "jaw", "gt_axis", "finger", "value")]
                row += ["" if not j or j["within"] is None else j["within"], mj_guess(o["model"], j["value"], j["angle_out"]) if j else "", F(j.get("norm_flip")) if j else ""]
            w.writerow(row + [" | ".join(o["warn"]), o["note"]])


def paper_lines(recs):
    """[1] 종이 확인 줄 (첫날 확인에서도 쓴다)."""
    L = []
    for rec, i in recs.items():
        head = f"- {rec}: 번호 확인 — {i['seq_why']}" + ("" if i["time_ok"] else " | 번호 순서와 녹화 시각 순서가 다름") + (f" | {i['find_warn']}" if i.get("find_warn") and i.get("folder") else "")
        L.append(head)
        if i.get("when"):
            L.append("    녹화 시각: " + ", ".join(f"P{k:02d} {str(v)[11:19] if v else '?'}" for k, v in sorted(i["when"].items())))
        if i["fit"] is None:
            L.append("    정답 없음 — " + "; ".join(i["why"]))
            continue
        f, p = i["fit"], i["plane"] or {}
        L.append(f"    종이 확인: {'통과' if i['ok'] else '정답 불확실'} | 기준점 {i['fid_how']} | 방향 표지: {i['orient']} | 잔차 최대 {f['resid_max']:.2f} mm | "
                 f"쌍 거리 비 중앙값 {f['ratio_med']:.4f} (참고: 가로 {f['ratio_h']:.4f}, 세로 {f['ratio_v']:.4f}){scale_text(f)} | 종이 높이 {F(i['paper_h'], 2)} mm (기준점 네 곳·종이 둘레, 점 {i.get('paper_n', 0)}개{parts_text(i.get('paper_parts'))}) | 종이 회전 {f['rot_deg']:.1f}°"
                 + ("" if i["ok"] else " | 까닭: " + "; ".join(i["why"])))
        if i["orient"] == "표지 없음":
            L.append("    경고: 속 빈 P1 점을 못 찾아 P1이 화면 왼쪽 아래라고 보았다. 종이가 180° 돌아가 있으면 L·R 정답이 바뀐다. 화소를 찍어 --fid-json으로 주거나 종이를 다시 인쇄한다.")
        elif i["orient"] and i["orient"].startswith("표지로 돌림"):
            L.append(f"    알림: 종이가 돌아가 붙어 있다 ({i['orient']}). 속 빈 P1 점에 맞춰 순서를 바로잡았다.")
        L.append(f"    작업대 평면 (P01): 카메라 높이 {F(p.get('camera_height_mm'))} mm, 내려다보는 각 {F(p.get('look_down_deg'))}°, 잡은 때 {p.get('at')} (12-09 시연 때: 518.8 mm, 51.7°)")
        if i["suspect"]:
            L.append("    " + i["suspect"] + " → 이 녹화는 등급을 매기지 않는다")
        elif i.get("far_warn"):
            L.append("    경고: " + i["far_warn"] + " → 등급은 그대로 매긴다. 그 자리의 놓은 곳·양식 자리를 확인")
    return L


def spot_lines(out):
    L = []
    for o in out:
        v = " / ".join(F(o["j"][k]["value"]) if k in o["j"] else "-" for k, _ in METHODS)
        j0 = o["j"].get("r2") or o["j"].get("side") or {}
        L.append(f"- {o['rec_file']} {o['point']}" + (f"(파일 {o['file']})" if o.get("file") and o["file"] != o["point"] else "") + f" {o['spot']}{o['angle_deg']:g}: {o['status']} | {v}"
                 + (f" | 각도 오차 {j0['ang_err']:.1f}°" if j0.get("ang_err") is not None else "") + (" | " + "; ".join(o["warn"]) if o["warn"] else ""))
    return L


def summary_text(recs, out, S, pick, head):
    L = [head, f"기준: 물체 위치 정답 측정 계획 1절·6절 (판정 잠금본 {PLAN_SHA1} + 12-11 고침 C·D·J (계획 {PLAN_REV_SHA1}))", ""]
    L.append("[1] 번호 확인과 종이 → 작업대 평면 (녹화마다)")
    L += paper_lines(recs)
    L += ["", "[2] 모형별 주 값 (판정 값 ≤ 한쪽 여유인 자리 수 / 분모). 정답 불확실·자리 확인 필요·종이 방향 확인인 녹화와 '녹화 없음' 자리는 분모에서 뺐다.",
          "    [ ] 안의 이름이 붙은 줄은 계획 4-4의 셈이다 (정한 것 K). '45° 자리 등급'과 '0°만'은 계획의 주 등급(0°·45° 각 3자리)이 아니다."]
    def grade_line(model, name, s, lab):
        tail = (f"잰 자리 {s['n_meas']}/{s['n_rows']} (녹화 없음 {s['n_norec']}, 녹화는 있는데 못 잼 {s['n_nomeas']} → 여유 밖), 판정 값 중앙값 {F(s['median'])} · 최대 {F(s['max'])} mm, "
                f"|각도 오차| ≥ {ANGLE_OUT_DEG:g}° {s['angle_out']}자리")
        head = f"{KO[model]} · {name}" + (f" [{lab}]" if lab else "") + ": "
        if model in MARGIN_MM:
            return head + f"{s['n_in']}/{s['denom']} → {s['grade']} (여유 {MARGIN_MM[model]:g} mm) | " + tail
        return head + f"판정하지 않음. 턱 축 성분 > {FLAT_FAIL_MM:g} mm인 자리 {s['over5']}/{s['n_meas']} | " + tail

    for model in MODELS:
        for key, name in METHODS:
            s = S[(model, key)]
            L.append("- " + grade_line(model, name, s, s.get("label", "")))
            for nm, r in s.get("refs", []):
                L.append("    · " + grade_line(model, name, r, nm + (" — 치우침 가능" if r["bias"] else "")))
            if s.get("robot"):
                rg, gm, gz = s["robot"]
                L.append(f"    · 로봇 규칙에 쓸 등급 (계획 4-4: 주 등급과 0°만 등급 가운데 낮은 쪽): {rg if rg else '정하지 못함 (등급 없는 쪽이 있음)'} (주 {gm}, 0°만 {gz})")
    redo = [f"{o['rec_file']} {o['point']} {o['spot']}{o['angle_deg']:g}" for o in out if o["status"] == NO_REC]
    L.append("- 다시 찍을 것 (녹화 없음): " + (", ".join(redo) if redo else "없음"))
    L += ["", "[3] 방식 고르기 (1-5, 판정하는 3모형 18자리의 짝 비교)",
          f"- 고른 방식: {dict(METHODS)[pick['pick']]} — {pick['why']}" + ("" if pick["n"] == PICK_N else f" | 짝이 {pick['n']}개뿐이다. '이긴 자리 ≥ {PICK_WINS}'을 그대로 썼다 (정한 것 G)")]
    L += ["", "[4] 치우침 확인 (한 녹화 6자리 부호가 모두 같은가. 상자·마우스는 턱 축 성분, 텀블러는 시선 방향 성분)"]
    for model in MODELS:
        for key, name in METHODS:
            if S[(model, key)]["bias"]:
                L.append(f"- {KO[model]} · {name}: 정답 쪽 치우침 가능 (후보 둘을 같은 무게로 본다: 깊이↔컬러 옆 정렬 밀림, 물체 쪽 까닭 — 중심 계산 방식·물체 모양)")
    if L[-1].startswith("[4]"):
        L.append("- 없음 (또는 6자리가 다 재지지 않음)")
    L += ["", "[5] MuJoCo 표에 대어 본 추정 (잰 값이 아니다. 모두 추정)", "- " + MJ_61]
    for model in MODELS:
        for key, name in METHODS:
            n = S[(model, key)]["norms"]
            if n:
                L.append(f"  · {KO[model]} · {name}: ‖Δc‖ 중앙값 {np.median(n):.1f} · 최대 {max(n):.1f} mm")
    L.append("- " + MJ_NOTE + ". 텀블러 10 mm는 가정에 따라 갈려 '모름'으로 센다. |각도 오차| ≥ 30°인 자리는 '못 듦'으로 센다.")
    for model in MODELS:
        for key, name in METHODS:
            g = S[(model, key)]["mj"]
            if g:
                L.append(f"  · {KO[model]} · {name}: 들림 {g.count('들림')} · 모름 {g.count('모름')} · 못 듦 {g.count('못 듦')} (자리 {len(g)}개, 들린 어긋남 ≤ {MJ_LIFT[model][0]:g}, 못 든 어긋남 ≥ {MJ_LIFT[model][1]:g} mm)")
    L += ["", "[6] 자리마다 (판정 값 mm: r2 / 옆면 점)"] + spot_lines(out)
    L += ["", "[7] 읽을 때", "- 정답 자체가 약 ±3 mm 흔들린다. 절대 오차 3 mm 아래는 가를 수 없다 (짝 비교는 2 mm까지).",
          "- n은 모형마다 6이다. 30°는 가정이다. 렌즈 왜곡은 넣지 않았다 (이 카메라의 컬러 왜곡 계수는 0으로 적혀 있다).",
          "- 스크립트가 정한 것 A~K는 posgt_analyze.py 머리말에 있다."]
    sc = [(rec, i["fit"]) for rec, i in recs.items() if i.get("fit") and i["fit"].get("scaled")]
    if sc:
        L.append("- 배율 맞춘 정답을 쓴 녹화 (정한 것 J): " + ", ".join(f"{rec} 가로 ×{f['scale'][0]:.3f}" for rec, f in sc)
                 + ". 평면 위 길이가 종이보다 이만큼 크게 나온다는 뜻이다 (깊이가 그만큼 멀게 읽힘). 어긋남 값은 깊이 눈금의 mm라 실제 mm보다 이 배율만큼 크다.")
    return "\n".join(L) + "\n"


def plot(path, sheets, out, title):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = ["Malgun Gothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "DejaVu Sans"]
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    import posgt_paper as pp
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.6))
    for ax, model in zip(axes.ravel(), MODELS):
        ax.set_title(f"{KO[model]} — 종이 좌표 (mm)", fontsize=11, loc="left")
        ax.set_xlim(0, pp.A4[0])
        ax.set_ylim(0, pp.A4[1])
        ax.set_aspect("equal")
        ax.grid(color="#dddddd", lw=0.5)
        ax.tick_params(labelsize=8, colors="#555555")
        for o in [o for o in out if o["model"] == model and "gt_sheet" in o]:
            c = o["gt_sheet"]
            kind, lg, sh = pp.SHEETS[model][1:4]
            ax.add_patch(Circle(c, lg / 2, fill=False, ec="#999999", lw=0.8) if kind == "circle"
                         else Polygon(pp.rect_corners(c, lg, sh, o["angle_deg"]), closed=True, fill=False, ec="#999999", lw=0.8, ls="-" if o["angle_deg"] == 0 else (0, (4, 3))))
            ax.plot(*c, marker="+", color="#222222", ms=9, mew=1.2)
            for (key, name), mk in zip(METHODS, ("o", "x")):
                if key in o["j"]:
                    q = o["j"][key]["c_sheet"]
                    ax.plot([c[0], q[0]], [c[1], q[1]], color=COLOR[key], lw=0.8)
                    ax.plot(q[0], q[1], marker=mk, color=COLOR[key], ms=6, mew=1.5, ls="none")
            v = "/".join(F(o["j"][k]["value"]) if k in o["j"] else "-" for k, _ in METHODS)
            ax.annotate(f"{o['point']} {o['spot']}{o['angle_deg']:g}: {v}", (c[0], c[1]), xytext=(4, 10 if o["angle_deg"] == 0 else -16), textcoords="offset points", fontsize=7.5, color="#333333")
    h = [plt.Line2D([], [], marker="+", color="#222222", ls="none", ms=9, label="정답 중심 (종이 윤곽 가운데)")]
    h += [plt.Line2D([], [], marker=mk, color=COLOR[k], ls="none", ms=6, mew=1.5, label=f"카메라 중심 · {n}") for (k, n), mk in zip(METHODS, ("o", "x"))]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle(title + " — 숫자는 판정 값 mm (r2/옆면 점)", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--form", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "posgt_20261211.csv"))
    ap.add_argument("--bags", default=BAGS_DEFAULT)
    ap.add_argument("--lib", default=LIB_DEFAULT, help="pregrasp_mvp1.py · pregrasp_targets.py가 있는 폴더 (고치지 않는다)")
    ap.add_argument("--out", help="출력 폴더 (--check-paper에서는 안 줘도 된다)")
    ap.add_argument("--fid-json", help='기준점 화소를 사람이 찍은 값: {"posgt_tumbler": [[u,v],[u,v],[u,v],[u,v]]} (P1~P4 순, 속 빈 점이 P1)')
    ap.add_argument("--dump-p01", help="빈 종이(P01) 컬러 프레임을 이 폴더(PC 전용)에 png로 저장한다. 손이 찍혔을 수 있으니 볼트에 넣지 않는다")
    ap.add_argument("--check-paper", choices=MODELS, help="첫날 확인: 이 모형 녹화의 번호·종이 확인 줄과 있는 자리만 본다 (등급 없음). 종이 확인에 걸리면 끝 코드 2")
    ap.add_argument("--dry-rec", help="마른 실행: 이 녹화 폴더 하나를 가짜 종이에 대어 흐름만 돌린다 (정답은 가짜)")
    ap.add_argument("--dry-point", default="P01")
    ap.add_argument("--dry-model", default="box_side", choices=MODELS)
    a = ap.parse_args()
    if not a.out and not a.check_paper:
        ap.error("--out이 필요하다")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    mvp, tg = load_lib(a.lib)
    fake = None
    if a.dry_rec:
        import posgt_paper as pp
        m = a.dry_model
        sheets = {m: {**pp.REF, **pp.spots(m)}}
        rec = "dry_" + os.path.basename(a.dry_rec.rstrip("\\/"))
        rows = [{"rec_file": rec, "point": "P01", "model": "none", "spot": "", "angle_deg": "", "note": "", "planned": ""},
                {"rec_file": rec, "point": "P02", "model": m, "spot": "C", "angle_deg": "0", "note": "마른 실행", "planned": "C0"}]
        src = os.path.join(a.dry_rec, a.dry_point + "_f6.jsonl")
        files_of = lambda r: (a.dry_rec, {1: src, 2: src}, {}, None) if os.path.exists(src) else (None, {}, {}, "녹화 없음")

        def fake(rec_file, sheet, K, plane):
            """가짜 종이: C 자리가 화면 가운데 화소의 작업대 점에 오고, 종이 x축이 평면 x축과 나란하다."""
            c = pix_to_plane((K[2], K[3]), K, plane, mvp)
            return [plane_to_pix(c + np.subtract(sheet[k], sheet["C"]), K, plane, mvp) for k in ("P1", "P2", "P3", "P4")]
        head = f"물체 위치 정답 측정 — 마른 실행 (흐름만). 정답은 가짜다: {a.dry_rec} {a.dry_point}을 {KO[m]} C 0°로 보았다. 아래 숫자는 결과가 아니다."
    else:
        sheets, rows = parse_form(a.form)
        if a.check_paper:
            rows = [r for r in rows if r["rec_file"] in {x["rec_file"] for x in rows if x["model"] == a.check_paper}]
        cache = {}

        def files_of(r):
            if r not in cache:
                rt = next((x.get("rec_time", "") for x in rows if x["rec_file"] == r and x.get("rec_time")), "")
                d, warn = find_rec(a.bags, r, rt)
                cache[r] = (d,) + (folder_files(d) if d else ({}, {})) + (warn,)
            return cache[r]
        head = f"물체 위치 정답 측정 결과 — 양식 {a.form}"
    fid = json.load(io.open(a.fid_json, encoding="utf-8")) if a.fid_json else None
    if a.dump_p01:
        import cv2
        os.makedirs(a.dump_p01, exist_ok=True)
        for rec in dict.fromkeys(r["rec_file"] for r in rows):
            files = files_of(rec)[1]
            path = files.get(min(files)) if files else None
            if path:
                ok, buf = cv2.imencode(".png", color_frame(path[:-len("_f6.jsonl")] + ".db3"))
                with open(os.path.join(a.dump_p01, f"{rec}_P01_PC전용.png"), "wb") as f:
                    f.write(buf.tobytes())
                print("PC 전용 그림 (볼트에 넣지 않는다):", os.path.join(a.dump_p01, f"{rec}_P01_PC전용.png"))
    recs, out = analyze(sheets, rows, files_of, mvp, tg, fid=fid, fake_fid=fake)
    if a.check_paper:
        bad = [r for r, i in recs.items() if not i["ok"] or i["orient"] == "표지 없음" or i["suspect"]]
        none = [r for r, i in recs.items() if i["fit"] is None]
        why0 = f"먼저 볼 것: 장면 이름이 <날짜>_posgt_{a.check_paper} 인지 (bags 폴더 이름), 다른 이름이면 양식의 rec_file을 그 이름으로 고친다."
        txt = "\n".join([f"첫날 확인 — {KO[a.check_paper]} (등급 없음. 일곱 개를 다 찍기 전에는 번호 확인이 '자리 확인 필요'로 나오는 것이 정상이다)", why0, "", "[1] 번호 확인과 종이 → 작업대 평면"]
                        + paper_lines(recs) + ["", "[6] 있는 자리 (판정 값 mm: r2 / 옆면 점)"] + spot_lines(out)
                        + ["", "결론: " + ("종이 확인을 못 함 — 위 까닭을 본다 (녹화 폴더·P01·기준점)" if none else "걸림 — 종이·평면·방향을 고치고 그 자리에서 다시 찍는다" if bad else "종이 확인 통과 — 이어서 찍어도 된다")]) + "\n"
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            with io.open(os.path.join(a.out, f"posgt_check_{a.check_paper}.txt"), "w", encoding="utf-8", newline="\n") as f:
                f.write(txt)
        print(txt)
        sys.exit(2 if bad else 0)
    os.makedirs(a.out, exist_ok=True)
    S, pick = summarize(recs, out)
    write_csv(os.path.join(a.out, "posgt_result.csv"), out)
    txt = summary_text(recs, out, S, pick, head)
    with io.open(os.path.join(a.out, "posgt_summary.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    plot(os.path.join(a.out, "posgt_plane.png"), sheets, out, "마른 실행 (정답은 가짜)" if a.dry_rec else "물체 위치 정답 측정")
    print(txt)


if __name__ == "__main__":
    main()

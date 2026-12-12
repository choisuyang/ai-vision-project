# -*- coding: utf-8 -*-
"""posgt_paper.py · posgt_analyze.py 시험. 실행: python -X utf8 test_posgt.py  (녹화가 없어도 돈다. 가짜 값만 쓴다)"""
import hashlib
import io
import math
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import posgt_analyze as pa
import posgt_paper as pp

mvp, tg = pa.load_lib(pa.LIB_DEFAULT)
N = {"pass": 0, "fail": 0}


def check(name, cond, extra=""):
    N["pass" if cond else "fail"] += 1
    print(("PASS" if cond else "FAIL"), name, extra)


def sha(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()[:10]


PLANE = {"n": [-0.04923635811203797, -0.6173901975515267, -0.7851147209211848], "d": 518.8044650149836}
K = [617.855, 618.313, 333.367, 242.72]
DIMS = {"tumbler": {"diameter_mm": 85.0}, "box": {"length_mm": 115.0, "width_mm": 95.0, "height_mm": 40.0}, "mouse": {"width_mm": 79.0, "length_mm": 120.0, "height_mm": 78.5}}

# --- 잠긴 파일 ---
check("01 pregrasp_mvp1.py는 확정본 그대로", sha(os.path.join(pa.LIB_DEFAULT, "pregrasp_mvp1.py")) == "6bc87ac2ad")
check("02 pregrasp_targets.py 그대로", sha(os.path.join(pa.LIB_DEFAULT, "pregrasp_targets.py")) == "ab927eac4f")

# --- 종이 ---
for m in pp.ORDER:
    sp = pp.spots(m)
    gap = sp["C"][0] - sp["L"][0]
    lim = (80, 90) if m in ("tumbler", "box_side") else (0, 70)
    check(f"03 {m} 자리 간격 {gap:g} mm가 계획 범위", lim[0] <= gap <= lim[1] and sp["R"][0] - sp["C"][0] == gap)
    xs = [q for c in sp.values() for a in pp.angles(m) for q in (pp.rect_corners(c, pp.SHEETS[m][2], pp.SHEETS[m][3], a) if pp.SHEETS[m][1] != "circle"
                                                               else [(c[0] - 42.5, c[1] - 42.5), (c[0] + 42.5, c[1] + 42.5)])]
    check(f"04 {m} 윤곽이 종이 안 (가장자리 5 mm 넘게)", min(q[0] for q in xs) > 5 and max(q[0] for q in xs) < 292 and min(q[1] for q in xs) > 5 and max(q[1] for q in xs) < 205)
c45 = pp.rect_corners((0, 0), 115, 40, 45)
check("05 45° 윤곽은 시계 반대 방향 (긴 변이 +x에서 +y 쪽으로)", abs(math.degrees(math.atan2(c45[1][1] - c45[0][1], c45[1][0] - c45[0][0])) - 45) < 1e-9)
check("06 기준점 순서 P1 왼쪽 아래 → P2 오른쪽 아래 → P3 오른쪽 위 → P4 왼쪽 위",
      pp.REF["P1"][0] < pp.REF["P2"][0] and pp.REF["P1"][1] == pp.REF["P2"][1] < pp.REF["P3"][1] and pp.REF["P4"][0] == pp.REF["P1"][0] and pp.REF["P3"][0] == pp.REF["P2"][0])
check("07 측정점 순서 (텀블러 L C R L C R, 나머지 L0 L45 C0 C45 R0 R45)",
      [(r[2], r[3]) for r in pp.rows_of("tumbler")[1:]] == [("L", 0), ("C", 0), ("R", 0)] * 2 and
      [(r[2], r[3]) for r in pp.rows_of("mouse")[1:]] == [("L", 0), ("L", 45), ("C", 0), ("C", 45), ("R", 0), ("R", 45)] and pp.rows_of("mouse")[0][:2] == ("P01", "none"))

# --- 양식 ---
tmp = tempfile.mkdtemp(prefix="posgt_test_")
form = os.path.join(tmp, "form.csv")
with io.open(form, "w", encoding="utf-8-sig", newline="") as f:
    f.write(pp.form_text().replace("\n", "\r\n"))
sheets, rows = pa.parse_form(form)
check("08 양식: 종이 4장 좌표를 읽음", set(sheets) == set(pp.ORDER) and all(sheets[m]["P3"] == pp.REF["P3"] and sheets[m]["L"] == pp.spots(m)["L"] for m in pp.ORDER))
check("09 양식: 28줄 (모형마다 P01 빈 종이 + 6자리)", len(rows) == 28 and sum(1 for r in rows if r["model"] == "none") == 4 and all(r["rec_file"].startswith("posgt_") for r in rows))
check("10 양식: 열 이름이 계획 5절과 같음", list(rows[0].keys())[:8] == pp.FORM_COLS)
real = os.path.join(HERE, pp.FORM_NAME)
check("11 만들어 둔 양식이 스크립트 출력과 같음 (주인이 채우기 전)", (not os.path.exists(real)) or io.open(real, encoding="utf-8-sig", newline="").read().replace("\r\n", "\n") == pp.form_text(), "(채운 뒤에는 FAIL이 맞다)")
r = pa.apply_actual({"spot": "L", "angle_deg": "0", "actual": "C45", "note": ""})
check("12 actual C45 → 자리 C, 45°", r["spot"] == "C" and r["angle_deg"] == "45" and r["planned"] == "L0")
r = pa.apply_actual({"spot": "L", "angle_deg": "0", "actual": "r", "note": ""})
check("13 actual R → 자리만 바뀜", r["spot"] == "R" and r["angle_deg"] == "0")
r = pa.apply_actual({"spot": "L", "angle_deg": "0", "actual": "가운데", "note": ""})
check("14 못 읽는 actual은 그대로 두고 note에 적음", r["spot"] == "L" and "못 읽음" in r["note"])

# --- 화소 ↔ 평면 ---
uv = np.array([400.0, 300.0])
xy = pa.pix_to_plane(uv, K, PLANE, mvp)
check("15 화소 → 평면 → 화소 왕복", np.allclose(pa.plane_to_pix(xy, K, PLANE, mvp), uv, atol=1e-6))
n = np.asarray(PLANE["n"])
ex, ey = mvp.plane_axes(n)
P = xy[0] * ex + xy[1] * ey - PLANE["d"] * n
check("16 시선 교점의 평면 높이는 0", abs(mvp.to_plane(P, PLANE)[2]) < 1e-9)
check("17 평면 축은 위에서 볼 때 오른손 (ex × ey = n, n은 카메라 쪽)", np.allclose(np.cross(ex, ey), n) and PLANE["d"] > 0)

# --- 강체 맞춤 ---
A = np.array([pp.REF[k] for k in ("P1", "P2", "P3", "P4")])
th = math.radians(33.0)
R0 = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
B = A @ R0.T + np.array([40.0, -120.0])
R, t, res = pa.rigid_fit(A, B)
check("18 강체 맞춤: 회전 33°와 이동을 되찾음", np.allclose(R, R0) and np.allclose(t, [40, -120]) and res.max() < 1e-9)
R, t, res = pa.rigid_fit(A, B * 1.03)
check("19 강체 맞춤: 배율은 1.0 고정 (3% 큰 점에는 잔차가 남음)", abs(np.linalg.det(R) - 1) < 1e-9 and res.max() > 3.0)
Bm = A * np.array([-1.0, 1.0])
check("20 뒤집힌 종이는 바른 회전으로 안 맞고 진단 맞춤으로는 맞음", pa.rigid_fit(A, Bm)[2].max() > 50 and pa.rigid_fit(A, Bm, reflect=True)[2].max() < 1e-9)
check("21 쌍 거리 비: 6쌍, 2% 크면 중앙값 1.02", len(pa.pair_ratios(A, B)) == 6 and abs(np.median(pa.pair_ratios(A, B * 1.02)) - 1.02) < 1e-9)
Bs = B.copy()
Bs[3] += [0.0, 4.0]                                      # 짧은 변 한 점만 4 mm 틀림
check("22 한 점만 틀리면 쌍 거리 비 중앙값은 1.00 ± 0.01 안 (잠금: 중앙값으로 봄)", abs(np.median(pa.pair_ratios(A, Bs)) - 1.0) <= 0.01)

# --- 종이 확인 세 가지 ---
c0 = pa.pix_to_plane((K[2], K[3]), K, PLANE, mvp)
sheet = {**pp.REF, **pp.spots("box_side")}
pix = [pa.plane_to_pix(c0 + R0 @ np.subtract(sheet[k], sheet["C"]), K, PLANE, mvp) for k in ("P1", "P2", "P3", "P4")]
fit = pa.sheet_fit(sheet, pix, K, PLANE, mvp)
check("23 종이 변환: 잔차 0, 비 1, 회전 33°", fit["resid_max"] < 1e-6 and abs(fit["ratio_med"] - 1) < 1e-9 and abs(fit["rot_deg"] - 33.0) < 1e-6)
check("24 종이 C 자리 → 평면 좌표, 그리고 거꾸로", np.allclose(pa.to_table(sheet["C"], fit), c0, atol=1e-6) and np.allclose(pa.to_sheet(c0, fit), sheet["C"], atol=1e-6))
check("25 확인 통과 (높이 2.9)", pa.sheet_checks(fit, 2.9)[0] and pa.sheet_checks(fit, -2.9)[0])
check("26 종이 높이 3.1 → 정답 불확실", not pa.sheet_checks(fit, 3.1)[0] and not pa.sheet_checks(fit, None)[0])
bad = [p.copy() for p in pix]
bad[0] = bad[0] + [8.0, 0.0]
f2 = pa.sheet_fit(sheet, bad, K, PLANE, mvp)
check("27 기준점 하나를 8화소 틀리게 찍으면 잔차 > 3 mm → 정답 불확실", f2["resid_max"] > 3.0 and not pa.sheet_checks(f2, 0.0)[0], f"{f2['resid_max']:.1f} mm")
f3 = pa.sheet_fit(sheet, [K[2] + (np.asarray(p) - K[2]) * 1.02 if False else np.array([K[2] + (p[0] - K[2]) * 1.02, K[3] + (p[1] - K[3]) * 1.02]) for p in pix], K, PLANE, mvp)
check("28 화면에서 2% 큰 종이 → 쌍 거리 비가 벗어나 배율 맞춘 정답으로 감 (정한 것 J, 12-11 주인 결정 전에는 정답 불확실이었음)", abs(f3["ratio_med"] - 1.0) > 0.01 and f3["scaled"] and pa.sheet_checks(f3, 0.0)[0], f"{f3['ratio_med']:.3f}")

# --- 기준점 순서·자동 찾기 ---
pix0 = [pa.plane_to_pix(c0 + np.subtract(sheet[k], sheet["C"]), K, PLANE, mvp) for k in ("P1", "P2", "P3", "P4")]
o = pa.order_fiducials([pix0[2], pix0[0], pix0[3], pix0[1]])
check("30 섞어 준 네 점을 P1 왼쪽 아래 … P4 왼쪽 위로 되돌림", o is not None and all(np.allclose(a, b) for a, b in zip(o, pix0)))
check("31 사분면에 하나씩이 아니면 None", pa.order_fiducials([(0, 0), (1, 0), (2, 0), (3, 0.1)]) is None)
import cv2
img = np.full((480, 640, 3), 70, np.uint8)
S = 8                                                    # 8배로 그려 줄여서 부드러운 가장자리를 만든다
big = np.full((480 * S, 640 * S, 3), 70, np.uint8)
corner = [pa.plane_to_pix(c0 + np.subtract(q, sheet["C"]), K, PLANE, mvp) for q in ((0, 0), (297, 0), (297, 210), (0, 210))]
cv2.fillConvexPoly(big, np.round(np.array(corner) * S).astype(np.int32), (235, 235, 235))
def disc(canvas, sheet_xy, r_mm, col, turn=0.0):
    """종이 좌표의 원을 가짜 그림에 그린다. turn = 종이를 가운데(C) 둘레로 돌린 각도."""
    a0 = math.radians(turn)
    Rt = np.array([[math.cos(a0), -math.sin(a0)], [math.sin(a0), math.cos(a0)]])
    ring = [pa.plane_to_pix(c0 + Rt @ (np.subtract(sheet_xy, sheet["C"]) + r_mm * np.array([math.cos(a), math.sin(a)])), K, PLANE, mvp) for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)]
    cv2.fillConvexPoly(canvas, np.round(np.array(ring) * S).astype(np.int32), col)


def fake_paper(turn=0.0, hollow=True):
    """가짜 빈 종이 그림 (P1은 속 빈 점). 8배로 그려 줄인다."""
    a0 = math.radians(turn)
    Rt = np.array([[math.cos(a0), -math.sin(a0)], [math.sin(a0), math.cos(a0)]])
    big = np.full((480 * S, 640 * S, 3), 70, np.uint8)
    cor = [pa.plane_to_pix(c0 + Rt @ np.subtract(q, sheet["C"]), K, PLANE, mvp) for q in ((0, 0), (297, 0), (297, 210), (0, 210))]
    cv2.fillConvexPoly(big, np.round(np.array(cor) * S).astype(np.int32), (235, 235, 235))
    for k in ("P1", "P2", "P3", "P4"):
        disc(big, sheet[k], (pp.P1_DOT_MM if (k == "P1" and hollow) else pp.DOT_MM) / 2.0, (20, 20, 20), turn)
    if hollow:
        disc(big, sheet["P1"], pp.P1_HOLE_MM / 2.0, (235, 235, 235), turn)
    disc(big, sheet["C"], 1.2, (20, 20, 20), turn)       # 자리 가운데의 작은 점 (기준점으로 뽑히면 안 됨)
    return cv2.resize(big, (640, 480), interpolation=cv2.INTER_AREA)


img = fake_paper()
found, how, orient = pa.find_fiducials(img, sheet, K, PLANE, mvp)
err = max(np.linalg.norm(np.asarray(a) - (np.asarray(b) - 0.5 + 0.5 / S)) for a, b in zip(found, pix0)) if found else None
check("32 가짜 종이 그림에서 기준점 4개를 자동으로 찾음 (1화소 안)", found is not None and err < 1.0, f"{how}, 최대 {err if err is None else round(float(err), 2)}화소")
if found:
    fa = pa.sheet_fit(sheet, found, K, PLANE, mvp)
    check("33 자동으로 찾은 점으로 맞춘 잔차 ≤ 3 mm, 비 1.00 ± 0.01", fa["resid_max"] <= 3.0 and abs(fa["ratio_med"] - 1) <= 0.01, f"{fa['resid_max']:.2f} mm, {fa['ratio_med']:.4f}")
check("34 종이가 없는 그림 → None", pa.find_fiducials(np.full((480, 640, 3), 70, np.uint8), sheet, K, PLANE, mvp)[0] is None)
check("34a 속 빈 P1 점을 알아봄 (바로 놓은 종이 → 표지 확인)", orient == "표지 확인", str(orient))
f180, _, o180 = pa.find_fiducials(fake_paper(180.0), sheet, K, PLANE, mvp)
e180 = max(np.linalg.norm(np.asarray(a) - (np.asarray(b) - 0.5 + 0.5 / S)) for a, b in zip(f180, [pix0[2], pix0[3], pix0[0], pix0[1]])) if f180 else None
check("34b 180° 돌려 붙인 종이: 속 빈 점으로 P1을 바로잡음 (P1이 화면 오른쪽 위)", f180 is not None and o180 == "표지로 돌림 2×90°" and e180 < 1.0, f"{o180}, {e180}")
if f180:
    fa180 = pa.sheet_fit(sheet, f180, K, PLANE, mvp)
    check("34c 바로잡은 뒤 종이 회전은 180°, 자리 L이 평면에서 오른쪽에 옴", abs(abs(fa180["rot_deg"]) - 180.0) < 1.0 and pa.to_table(sheet["L"], fa180)[0] > pa.to_table(sheet["R"], fa180)[0], f"{fa180['rot_deg']:.1f}°")
fno, _, ono = pa.find_fiducials(fake_paper(180.0, hollow=False), sheet, K, PLANE, mvp)
check("34d 속 빈 점이 없는 종이(손으로 그린 것) → '표지 없음' 경고, 화면 자리 순서로 둠", fno is not None and ono == "표지 없음")
check("34e 가로·세로 비를 따로 냄 (참고)", abs(fa["ratio_h"] - 1) < 0.01 and abs(fa["ratio_v"] - 1) < 0.02, f"{fa['ratio_h']:.4f}, {fa['ratio_v']:.4f}")
squash = [np.array([p[0], K[3] + (p[1] - K[3]) * 1.05]) for p in pix0]
fs = pa.sheet_fit(sheet, squash, K, PLANE, mvp)
check("34f 세로만 늘어난 종이는 세로 비에서 드러남", abs(fs["ratio_v"] - 1) > 2 * abs(fs["ratio_h"] - 1), f"가로 {fs['ratio_h']:.3f}, 세로 {fs['ratio_v']:.3f}")

# --- 12-11 첫날 확인 뒤 고친 것: 주변 밝기 대비로 기준점 찾기 (정한 것 D), 기준점 네 곳·둘레 깊이로 종이 높이 (정한 것 C) ---
def real_like(turn=0.0):
    """실제 화면처럼: 종이 귀에 밝은 책상 띠가 붙고, 띠 위에 진한 얼룩이 있고, 점은 흐리고 덜 진하다."""
    a0 = math.radians(turn)
    Rt = np.array([[math.cos(a0), -math.sin(a0)], [math.sin(a0), math.cos(a0)]])
    big = np.full((480 * S, 640 * S, 3), 65, np.uint8)
    strip = [pa.plane_to_pix(c0 + np.array(q), K, PLANE, mvp) for q in ((60, 90), (400, 90), (400, 200), (60, 200))]     # 종이 위쪽 귀와 겹치는 밝은 띠
    cv2.fillConvexPoly(big, np.round(np.array(strip) * S).astype(np.int32), (180, 180, 180))
    for q in ((250, 150), (300, 170), (200, 180)):                                                                 # 띠 위의 진한 얼룩 (기준점이 아님)
        blot = [pa.plane_to_pix(c0 + np.array(q) + 5.0 * np.array([math.cos(a), math.sin(a)]), K, PLANE, mvp) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
        cv2.fillConvexPoly(big, np.round(np.array(blot) * S).astype(np.int32), (60, 60, 60))
    cor = [pa.plane_to_pix(c0 + Rt @ np.subtract(q, sheet["C"]), K, PLANE, mvp) for q in ((0, 0), (297, 0), (297, 210), (0, 210))]
    cv2.fillConvexPoly(big, np.round(np.array(cor) * S).astype(np.int32), (212, 212, 212))
    for k in ("P1", "P2", "P3", "P4"):
        disc(big, sheet[k], (pp.P1_DOT_MM if k == "P1" else pp.DOT_MM) / 2.0, (95, 95, 95), turn)
    disc(big, sheet["P1"], pp.P1_HOLE_MM / 2.0, (212, 212, 212), turn)
    for k in ("L", "C", "R"):
        disc(big, sheet[k], 1.2, (95, 95, 95), turn)
    return cv2.GaussianBlur(cv2.resize(big, (640, 480), interpolation=cv2.INTER_AREA), (0, 0), 1.0)


rimg = real_like()
gray_r = cv2.cvtColor(rimg, cv2.COLOR_BGR2GRAY)
dmin = min(int(gray_r[int(round(p[1])), int(round(p[0]))]) for p in pix0[1:])
check("34o 가짜 그림의 속 찬 점은 실제처럼 덜 진함 (가장 진한 곳이 종이 밝기의 35~60%)", 0.35 < dmin / 212.0 < 0.60, f"{dmin / 212.0:.2f}")
rf, rhow, rori = pa.find_fiducials(rimg, sheet, K, PLANE, mvp)
rerr = max(np.linalg.norm(np.asarray(a) - (np.asarray(b) - 0.5 + 0.5 / S)) for a, b in zip(rf, pix0)) if rf else None
check("34p 밝은 책상 띠·얼룩이 있고 점이 흐려도 기준점 4개를 찾음 (1화소 안)", rf is not None and rerr < 1.0, f"{rhow}, 최대 {rerr if rerr is None else round(float(rerr), 2)}화소")
check("34q 그 그림에서 속 빈 P1을 알아봄", rori == "표지 확인", str(rori))
rf2, _, rori2 = pa.find_fiducials(real_like(180.0), sheet, K, PLANE, mvp)
check("34r 그 그림을 180° 돌려도 속 빈 점으로 P1을 바로잡음", rf2 is not None and rori2 == "표지로 돌림 2×90°", str(rori2))
if rf:
    far = pa.sheet_fit(sheet, rf, K, PLANE, mvp)
    check("34s 그렇게 찾은 점의 맞춤 잔차 ≤ 1 mm, 비 1.00 ± 0.005 (중심이 종이 안쪽으로 치우치지 않음)", far["resid_max"] <= 1.0 and abs(far["ratio_med"] - 1) <= 0.005, f"{far['resid_max']:.2f} mm, {far['ratio_med']:.4f}")
rect = [(0.0, 0.0), (267.0, 0.0), (267.0, 180.0), (0.0, 180.0)]
rot = lambda q, d=20.0: (math.cos(math.radians(d)) * q[0] - math.sin(math.radians(d)) * q[1] + 31.0, math.sin(math.radians(d)) * q[0] + math.cos(math.radians(d)) * q[1] - 12.0)
noise = [(130.0, 90.0), (40.0, 100.0), (267.0, 90.0), (300.0, 250.0), (-50.0, -40.0)]
pts = [rot(q) for q in noise[:2]] + [rot((1.034 * q[0], 1.034 * q[1])) for q in rect] + [rot(q) for q in noise[2:]]
check("34t 사각형 고르기: 다른 점이 섞이고 배율이 1.034여도 네 귀를 고름", sorted(pa.pick_rect(pts, 267.0, 180.0) or []) == [2, 3, 4, 5])
check("34u 사각형 고르기: 배율 1.2는 받지 않음, 한 귀가 없으면 None", pa.pick_rect([rot((1.2 * q[0], 1.2 * q[1])) for q in rect], 267.0, 180.0) is None
      and pa.pick_rect([rot(q) for q in rect[:3]] + [rot(q) for q in noise], 267.0, 180.0) is None)


class FakeDS:
    """가짜 깊이 한 장. 높이 그림(mm)을 받아 평면에서 그만큼 뜬 깊이를 만든다 (깊이 카메라 = 컬러 카메라로 둔다)."""
    def __init__(self, hmap):
        self.plane = PLANE
        self.par = {"ids": [0], "w": 640, "h": 480, "fx": K[0], "fy": K[1], "ppx": K[2], "ppy": K[3], "units": 0.001, "R": np.eye(3), "T": np.zeros(3)}
        us, vs = np.meshgrid(np.arange(640, dtype=np.float64), np.arange(480, dtype=np.float64))
        nd = np.stack([(us - K[2]) / K[0], (vs - K[3]) / K[1], np.ones_like(us)], -1) @ np.asarray(PLANE["n"], dtype=np.float64)
        self.z = np.round((hmap - float(PLANE["d"])) / nd).astype(np.uint16)

    def _open(self):
        class C:
            def close(self):
                pass
        return C()

    def _frame(self, c, mid):
        return self.z


fq = pa.sheet_fit(sheet, pix0, K, PLANE, mvp)["fid_plane"]
bowl = np.zeros((480, 640), np.float64)
inner = np.array(pix0).mean(0) + (np.array(pix0) - np.array(pix0).mean(0)) * 0.8
cv2.fillConvexPoly(bowl, np.round(inner).astype(np.int32), -40.0)                # 흰 종이 안쪽만 40 mm 멀게 읽히는 깊이
hb, nb, pb = pa.paper_height(FakeDS(bowl), fq, mvp)
check("34v 종이 안쪽 깊이가 −40 mm로 틀려도 종이 높이는 0 근처 (기준점 네 곳·둘레만 봄)", hb is not None and abs(hb) < 1.0 and nb > 500, f"{hb} mm, 점 {nb}개")
check("34w 참고 값: 기준점 네 곳과 둘레를 따로 냄", len(pb["dots"]) == 4 and all(x is not None and abs(x) < 1.5 for x in pb["dots"]) and abs(pb["ring"]) < 1.0, str(pb))
h5, _, p5 = pa.paper_height(FakeDS(bowl + 5.0), fq, mvp)
check("34x 평면이 책상에서 5 mm 떠 있으면 종이 높이 5 → 정답 불확실", abs(h5 - 5.0) < 1.0 and not pa.sheet_checks(fa, h5)[0] and pa.sheet_checks(fa, hb)[0], f"{h5:.2f}")
check("34y 참고 글: 기준점 네 곳·둘레 값이 요약 줄에 들어감", "P1~P4" in pa.parts_text(pb) and "둘레" in pa.parts_text(pb) and pa.parts_text(None) == "")

# --- 정한 것 J: 배율 맞춘 정답 (12-11 주인 결정) ---
def big_pix(sh, sv, turn=0.0):
    """종이가 평면 위에서 가로 sh배, 세로 sv배로 보일 때의 기준점 화소 (깊이가 멀게 읽힐 때의 모습)."""
    a0 = math.radians(turn)
    Rt = np.array([[math.cos(a0), -math.sin(a0)], [math.sin(a0), math.cos(a0)]])
    return [pa.plane_to_pix(c0 + Rt @ (np.subtract(sheet[k], sheet["C"]) * [sh, sv]), K, PLANE, mvp) for k in ("P1", "P2", "P3", "P4")]


fj = pa.sheet_fit(sheet, big_pix(1.033, 1.042, 5.6), K, PLANE, mvp)
check("34z 배율 1.033×1.042인 종이: 배율을 맞추고 잔차 0, 맞추기 전 잔차는 3 mm 넘음", fj["scaled"] and fj["resid_max"] < 1e-6 and fj["resid_rigid_max"] > 3.0 and abs(fj["scale"][0] - 1.033) < 1e-6 and abs(fj["scale"][1] - 1.042) < 1e-6,
      f"{fj['resid_max']:.3g}, 전 {fj['resid_rigid_max']:.2f}")
check("35a 배율 맞춘 종이는 확인을 통과 (비 때문에 걸리지 않음)", pa.sheet_checks(fj, 0.5)[0] and "잰 배율로 맞춘 정답" in pa.scale_text(fj))
a56 = math.radians(5.6)
wantL = c0 + np.array([[math.cos(a56), -math.sin(a56)], [math.sin(a56), math.cos(a56)]]) @ (np.subtract(sheet["L"], sheet["C"]) * [1.033, 1.042])
check("35b 배율 맞춘 정답: 자리 L이 늘어난 종이의 L 자리에 옴 (0.01 mm 안), 거꾸로도 맞음", np.linalg.norm(pa.to_table(sheet["L"], fj) - wantL) < 0.01 and np.allclose(pa.to_sheet(wantL, fj), sheet["L"], atol=0.01))
frig = dict(fj, scale=np.ones(2))
check("35c 맞추지 않았다면 L 자리가 3 mm쯤 어긋났을 것 (가로 배율 × 자리 간격)", 2.0 < np.linalg.norm((frig["R"] @ np.asarray(sheet["L"]) + frig["t"]) - wantL) < 6.0)
f1 = pa.sheet_fit(sheet, big_pix(1.005, 1.005), K, PLANE, mvp)
check("35d 비가 1.00 ± 0.01 안이면 배율을 맞추지 않음 (전과 같음)", not f1["scaled"] and np.allclose(f1["scale"], 1.0) and pa.scale_text(f1) == "")
f2 = pa.sheet_fit(sheet, big_pix(1.15, 1.15), K, PLANE, mvp)
check("35e 배율이 1.00 ± 0.10 밖이면 맞추지 않고 정답 불확실", not f2["scaled"] and not pa.sheet_checks(f2, 0.0)[0])
f3 = pa.sheet_fit(sheet, [p + (np.array([9.0, 0.0]) if i == 0 else 0.0) for i, p in enumerate(big_pix(1.033, 1.042))], K, PLANE, mvp)
check("35f 배율을 맞춰도 한 점이 어긋나 있으면 잔차로 걸림", f3["scaled"] and f3["resid_max"] > 3.0 and not pa.sheet_checks(f3, 0.0)[0], f"{f3['resid_max']:.2f}")
check("34g 180° 돌린 가정의 자리: L ↔ R, C는 그대로", np.allclose(pa.flip180(sheet["L"], sheet), sheet["R"]) and np.allclose(pa.flip180(sheet["C"], sheet), sheet["C"]))
kill, warn = pa.orient_suspect([3, 4, 160, 5, 6, 2], [150, 4, 3, 160, 140, 2])
check("34h 정한 것 I: 50 mm 넘는 자리가 하나뿐 → 등급 그대로, 경고만", kill is None and warn is not None and "1/6" in warn, str(warn))
kill, warn = pa.orient_suspect([160, 4, 165, 150, 6, 170], [3, 4, 5, 2, 6, 3])
check("34i 정한 것 I: 절반 이상이 50 mm를 넘고 180° 가정의 중앙값이 절반 아래 → 등급 없음", kill is not None and "180°" in kill and warn is None, str(kill))
kill, warn = pa.orient_suspect([160, 4, 165, 150, 6, 170], [150, 140, 160, 150, 130, 170])
check("34j 정한 것 I: 절반 이상이 넘어도 180° 가정이 작지 않으면 등급 그대로, 경고", kill is None and warn is not None)
kill, warn = pa.orient_suspect([160, 4, 165, 5, 6, 2], [3, 4, 5, 150, 160, 170])
check("34k 정한 것 I: 넘는 자리가 둘(절반 아래)이면 등급 그대로", kill is None and warn is not None)
check("34l 정한 것 I: P1 표지 없음 → 넘는 자리가 없어도 등급 없음", pa.orient_suspect([3, 4, 5, 2, 6, 3], [150] * 6, "표지 없음")[0] is not None and pa.orient_suspect([3, 4, 5], [9, 9, 9], "표지 확인") == (None, None))
jf = pa.mark_far(pa.judge("box_side", (60.0, 2.0), (0.0, 0.0), 0.0, 90.0, np.array([0.0, 1.0]), mvp))
jn = pa.mark_far(pa.judge("box_side", (40.0, 2.0), (0.0, 0.0), 0.0, 90.0, np.array([0.0, 1.0]), mvp))
jb = pa.mark_far(pa.judge("box_flat", (60.0, 2.0), (0.0, 0.0), 0.0, 90.0, np.array([0.0, 1.0]), mvp))
check("34n 정한 것 I: ‖Δc‖ 60 mm 자리는 턱 축 성분이 2 mm여도 여유 밖, 40 mm는 그대로 안, 눕힌 상자는 표시만", jf["far"] and jf["within"] is False and jn["within"] is True and jb["far"] and jb["within"] is None)
check("34m 정한 것 I: 넘는 자리가 없으면 아무것도 없음, 50.0은 넘지 않음", pa.orient_suspect([3, 4, 50.0, 5], [1, 1, 1, 1]) == (None, None))
check("35 사각형 안 판별", list(pa.in_quad(np.array([[1.0, 1.0], [5.0, 1.0], [-1.0, 0.5]]), np.array([[0, 0], [2, 0], [2, 2], [0, 2.0]]))) == [True, False, False])

# --- 판정 ---
ray = np.array([0.0, 1.0])
j = pa.judge("tumbler", (3.0, 4.0), (0.0, 0.0), 0.0, 77.0, ray, mvp)
check("36 텀블러: 판정 값 = ‖Δc‖ 5.0, 시선 성분 4, 직각 성분 −3, 여유 7.5 안", abs(j["value"] - 5) < 1e-9 and abs(j["ray"] - 4) < 1e-9 and abs(j["perp"] + 3) < 1e-9 and j["within"] and j["ang_err"] is None)
check("37 텀블러: 7.5는 안, 7.6은 밖", pa.judge("tumbler", (7.5, 0), (0, 0), 0, None, ray, mvp)["within"] and not pa.judge("tumbler", (7.6, 0), (0, 0), 0, None, ray, mvp)["within"])
j = pa.judge("box_side", (30.0, 6.0), (0.0, 0.0), 0.0, 90.0, ray, mvp)          # 방향 선 0°, 턱 90° → 턱 축은 y
check("38 옆세움 상자: 판정 값 = 턱 축 성분 6 (긴 변 쪽 30은 안 셈), 각도 오차 0", abs(j["value"] - 6) < 1e-9 and abs(abs(j["finger"]) - 30) < 1e-9 and abs(j["ang_err"]) < 1e-9 and j["within"] and abs(j["norm"] - math.hypot(30, 6)) < 1e-9)
check("39 여유 10: 10.0 안, 10.1 밖", pa.judge("mouse", (0, 10.0), (0, 0), 0.0, 90.0, ray, mvp)["within"] and not pa.judge("mouse", (0, 10.1), (0, 0), 0.0, 90.0, ray, mvp)["within"])
j = pa.judge("box_side", (0.0, 1.0), (0.0, 0.0), 0.0, 60.0, ray, mvp)
check("40 각도 오차 = grip_deg − (방향 선 + 90°): 60 − 90 = −30 → 위치가 맞아도 여유 밖", abs(j["ang_err"] + 30) < 1e-9 and j["angle_out"] and not j["within"])
j = pa.judge("box_side", (0.0, 1.0), (0.0, 0.0), 0.0, 60.5, ray, mvp)
check("41 각도 오차 −29.5°는 안", not j["angle_out"] and j["within"])
check("42 각도 오차는 (−90, 90]로 접음", abs(pa.judge("mouse", (0, 0), (0, 0), 45.0, 10.0, ray, mvp)["ang_err"] - 55.0) < 1e-9 and abs(pa.judge("mouse", (0, 0), (0, 0), 0.0, 179.0, ray, mvp)["ang_err"] + 91 - 180) < 1e-9)
j = pa.judge("box_side", (5.0, 5.0), (0.0, 0.0), 45.0, 135.0, ray, mvp)
check("43 45° 자리: 턱 축(135°) 성분 0, 종이 정답 축 성분도 0", abs(j["jaw"]) < 1e-9 and abs(j["gt_axis"]) < 1e-9 and abs(j["ang_err"]) < 1e-9)
j = pa.judge("box_flat", (0.0, 6.0), (0.0, 0.0), 0.0, 90.0, ray, mvp)
check("44 눕힌 상자는 판정하지 않음 (within 없음), 값은 냄", j["within"] is None and abs(j["value"] - 6) < 1e-9)

# --- 등급 ---
check("45 등급: 6/6·5/6 통과, 4/6·3/6 주의, 2/6·0/6 실패", [pa.grade(k, 6) for k in (6, 5, 4, 3, 2, 0)] == ["통과", "통과", "주의", "주의", "실패", "실패"])
check("46 분모가 6이 아니면 등급을 매기지 않음", "등급 없음" in pa.grade(5, 5) and "판정 못 함" in pa.grade(0, 0))

# --- 방식 고르기 ---
mk = lambda ds: [(10.0 + d, 10.0) for d in ds]
check("47 median 2.5, 이긴 자리 18 → 옆면 점", pa.pick_method(mk([2.5] * 18))["pick"] == "side")
check("48 median 2.0 (넘지 않음) → r2", pa.pick_method(mk([2.0] * 18))["pick"] == "r2")
check("49 median > 2지만 이긴 자리 9 → r2", pa.pick_method(mk([5.0] * 9 + [-0.1] * 9))["pick"] == "r2" and pa.pick_method(mk([5.0] * 9 + [-0.1] * 9))["wins"] == 9)
check("50 이긴 자리 10이고 median 2.1 → 옆면 점", pa.pick_method(mk([2.1] * 10 + [2.1] * 8))["pick"] == "side")
check("51 이긴 자리 12여도 median 1.0 → r2", pa.pick_method(mk([1.0] * 12 + [-3.0] * 6))["pick"] == "r2")
check("52 짝이 없으면 r2", pa.pick_method([])["pick"] == "r2")

# --- 치우침 ---
check("53 6자리 부호가 모두 같으면 치우침", pa.bias([1, 2, 3, 0.1, 5, 6]) and pa.bias([-1] * 6))
check("54 하나라도 다르거나 6자리가 안 되면 아님", not pa.bias([1, 2, 3, -0.1, 5, 6]) and not pa.bias([1, 2, 3, 4, 5]) and not pa.bias([1, 2, 3, 4, 5, None]))

# --- MuJoCo 추정 ---
check("55 MuJoCo 6-2: 마우스 10 들림, 12 모름, 15 못 듦", [pa.mj_guess("mouse", v) for v in (10, 12, 15)] == ["들림", "모름", "못 듦"])
check("56 MuJoCo 6-2: 텀블러 5 들림, 10 모름(가정에 따라 갈림), 15 못 듦 / 눕힌 상자 0 들림, 3 모름, 5 못 듦",
      [pa.mj_guess("tumbler", v) for v in (5, 10, 14.9, 15)] == ["들림", "모름", "모름", "못 듦"] and [pa.mj_guess("box_flat", v) for v in (0, 3, 5)] == ["들림", "모름", "못 듦"])
check("56a 각도 30° 밖인 자리는 위치가 맞아도 못 듦", pa.mj_guess("mouse", 2.0, True) == "못 듦" and pa.mj_guess("mouse", 2.0, False) == "들림")

# --- 손 없는 구간 ---
L = [{"hand": None, "objects": [{"cls": "box", "conf": 0.9, "xyz": [0, 0, 500]}], "k": i} for i in range(10)]
L[3]["hand"] = {"x": 1}
L[8]["objects"] = []
run = pa.longest_run(L, "box", mvp)
check("57 손 없고 대상이 잡힌 가장 긴 구간 (4~7)", [l["k"] for l in run] == [4, 5, 6, 7])

# --- 중심 계산 함수 (가짜 원기둥 점) ---
rng = np.random.default_rng(0)
c_true = np.array([20.0, -350.0])
xyz_plane_dir = None
cam = np.array([0.0, 0.0, 0.0])
Pc = c_true[0] * ex + c_true[1] * ey - PLANE["d"] * n     # 중심의 바닥 점 (카메라 좌표)
s = mvp.to_plane(Pc * 2.0, PLANE)[:2] - mvp.to_plane(Pc, PLANE)[:2]
s /= np.linalg.norm(s)
front = c_true - 42.5 * s                                 # 카메라 쪽 앞면
xyz = front[0] * ex + front[1] * ey + (80.0 - PLANE["d"]) * n
m_push = mvp.build_model("tumbler", xyz, None, PLANE, DIMS, None, 160.0, "always")
m_no = mvp.build_model("tumbler", xyz, None, PLANE, DIMS, None, 160.0, "never")
ang = math.atan2(-s[1], -s[0]) + rng.uniform(-1.2, 1.2, 1500)
pts = np.stack([c_true[0] + 42.5 * np.cos(ang), c_true[1] + 42.5 * np.sin(ang), rng.uniform(12, 140, 1500)], axis=1)
m1, i1 = mvp.choose_push(m_push, m_no, pts)
m2, i2 = tg.make_choose(True, True)(m_push, m_no, pts)
check("58 가짜 원기둥: r2는 '밂'을 고르고 중심이 참값 2 mm 안", i1["chosen"] == "밂" and np.linalg.norm(m1["c"] - c_true) < 2.0, f"{np.linalg.norm(m1['c'] - c_true):.2f} mm")
check("59 가짜 원기둥: 옆면 점 중심이 참값 1 mm 안", "side_t_mm" in i2 and np.linalg.norm(m2["c"] - c_true) < 1.0, f"{np.linalg.norm(m2['c'] - c_true):.2f} mm")
check("60 불러 쓴 뒤에도 mvp.choose_push는 원래 함수", mvp.choose_push is tg._ORIG_CHOOSE)
jj = pa.judge("tumbler", m2["c"], c_true + np.array([3.0, 0.0]), 0.0, None, tg.ray_dir(m_push), mvp)
check("61 참값에서 3 mm 옮긴 정답에 대면 판정 값 3 mm 안팎", abs(jj["value"] - 3.0) < 1.0, f"{jj['value']:.2f}")

# --- 요약 흐름 (가짜 자리 6개) ---
recs = {"posgt_mouse": {"fit": None, "why": ["시험"], "ok": True, "seq_why": "번호 그대로", "time_ok": True, "when": {}, "suspect": None, "orient": None, "plane": None}}
out = [{"rec_file": "posgt_mouse", "point": f"P{k + 2:02d}", "model": "mouse", "spot": "C", "angle_deg": 0.0, "planned": "C0", "note": "", "gt_ok": True, "status": "ok", "warn": [],
        "j": {"r2": pa.judge("mouse", (0, v), (0, 0), 0.0, 90.0, ray, mvp), "side": pa.judge("mouse", (0, v - 3), (0, 0), 0.0, 90.0, ray, mvp)}} for k, v in enumerate([4, 6, 8, 9.5, 11, 14])]
Ssum, pick = pa.summarize(recs, out)
check("62 요약: 마우스 r2 4/6 주의, 옆면 점 5/6 통과, 치우침 표시", Ssum[("mouse", "r2")]["n_in"] == 4 and Ssum[("mouse", "r2")]["grade"] == "주의" and Ssum[("mouse", "side")]["grade"] == "통과" and Ssum[("mouse", "r2")]["bias"])
check("63 요약: 방식 고르기는 짝 6개 (median 3 > 2지만 이긴 자리 6 < 10) → r2", pick["pick"] == "r2" and pick["n"] == 6 and abs(pick["median"] - 3) < 1e-9)
for o in out[:2]:
    o["gt_ok"] = False
Ssum, _ = pa.summarize(recs, out)
check("64 정답 불확실 자리는 분모에서 뺌 (4자리 → 등급 없음)", Ssum[("mouse", "r2")]["denom"] == 4 and "등급 없음" in Ssum[("mouse", "r2")]["grade"])
txt = pa.summary_text(recs, out, Ssum, pa.pick_method([]), "시험")
check("65 요약 글에 추정 표시와 계획 sha", "추정" in txt and pa.PLAN_SHA1 in txt)
out[2]["status"], out[2]["j"] = pa.NO_REC, {}
out[3]["status"], out[3]["j"] = "검출 없음", {}
Ssum, _ = pa.summarize(recs, out)
s2 = Ssum[("mouse", "r2")]
check("64a 녹화 없음은 분모에서 빼고, 검출 없음은 분모에 넣어 여유 밖 (정한 것 E)", s2["denom"] == 3 and s2["n_norec"] == 1 and s2["n_nomeas"] == 1 and s2["n_in"] == 0, f"{s2['n_in']}/{s2['denom']}")
check("64b 요약에 다시 찍을 것이 적힘", "다시 찍을 것 (녹화 없음): posgt_mouse P04" in pa.summary_text(recs, out, Ssum, pa.pick_method([]), "시험"))

# --- 계획 4-4의 셈 (정한 것 K): 0° 다시 찍기 ---
def frow(rec, k, spot, ang, v, status="ok", model="box_side"):
    """가짜 한 자리. v = 턱 축 어긋남 mm (None이면 못 잼)."""
    o = {"rec_file": rec, "point": f"P{k:02d}", "model": model, "spot": spot, "angle_deg": float(ang), "planned": f"{spot}{ang}", "note": "", "gt_ok": True, "status": status, "warn": [], "j": {}}
    if v is not None:
        o["j"] = {"r2": pa.judge(model, (0, v), (0, 0), 0.0, 90.0, ray, mvp), "side": pa.judge(model, (0, v + 1), (0, 0), 0.0, 90.0, ray, mvp)}
    return o


def rows45(model="box_side", rec="posgt_box_side"):
    return [frow(rec, k + 2, s, 45, v, model=model) for k, (s, v) in enumerate(zip("LCRLCR", [3, 4, 5, 3, 4, 5]))]


def rows0(vals, model="box_side", rec="posgt_box_side_2", status=None):
    st = status or ["ok"] * 6
    return [frow(rec, k + 2, s, 0, v, st[k], model=model) for k, (s, v) in enumerate(zip("LCRLCR", vals))]


S45, _ = pa.summarize(recs, rows45())
check("66a 45° 줄만 있으면 주 등급이 아니라 '45° 자리 등급 (3자리 × 2번, 0° 없음)'으로 적음 (값은 전과 같음)", S45[("box_side", "r2")]["label"] == pa.LABEL_45 and not S45[("box_side", "r2")]["is_main"] and S45[("box_side", "r2")]["n_in"] == 6
      and "[45° 자리 등급 (3자리 × 2번, 0° 없음)]" in pa.summary_text(recs, rows45(), S45, pa.pick_method([]), "시험"))
S0, _ = pa.summarize(recs, rows0([12, 12, 4, 4, 4, 4]))
check("66b 다시 찍기용 양식만 돌리면 0°만 6자리는 '참고'로만 나오고 주 등급이 되지 않음", S0[("box_side", "r2")]["label"] == pa.LABEL_0 and not S0[("box_side", "r2")]["is_main"] and S0[("box_side", "r2")]["robot"] is None)
both = rows45() + rows0([12, 12, 4, 4, 4, 4])
Sb, pkb = pa.summarize(recs, both)
sb = Sb[("box_side", "r2")]
check("66c 0°·45°가 다 있으면 주 6자리 = 각도마다 자리별 먼저 찍은 것 (0° L·C는 12 mm로 밖 → 4/6 주의)", sb["label"] == pa.LABEL_MAIN and sb["is_main"] and sb["denom"] == 6 and sb["n_in"] == 4 and sb["grade"] == "주의", f"{sb['n_in']}/{sb['denom']}")
ref = dict(sb["refs"])
check("66d 참고: 0°만 6자리 4/6, 45°만 6자리 6/6을 따로 냄 (12자리를 한 분모로 묶지 않음)", ref["0°만 (참고)"]["n_in"] == 4 and ref["0°만 (참고)"]["denom"] == 6 and ref["45°만 (참고)"]["n_in"] == 6 and ref["45°만 (참고)"]["denom"] == 6)
check("66e 방식 고르기는 주 6자리의 짝만 씀 (12짝이 아니라 6짝)", pkb["n"] == 6)
swap = rows45() + rows0([None, 4, 4, 4, 4, 4], status=["검출 없음", "ok", "ok", "ok", "ok", "ok"])
Ss, _ = pa.summarize(recs, swap)
ss = Ss[("box_side", "r2")]
check("66f 먼저 찍은 것이 못 잼이면 두 번째(잰 것)로 바꾸지 않고 분모에 넣어 여유 밖 (5/6, 못 잼 1)", ss["denom"] == 6 and ss["n_in"] == 5 and ss["n_nomeas"] == 1, f"{ss['n_in']}/{ss['denom']}, 못 잼 {ss['n_nomeas']}")
norec = rows45() + rows0([None, 4, 4, 4, 4, 4], status=[pa.NO_REC, "ok", "ok", "ok", "ok", "ok"])
Sn, _ = pa.summarize(recs, norec)
check("66g 먼저 찍은 것이 '녹화 없음'이면 분모에서 빠지고(5) 등급을 매기지 않으며 다시 찍을 것에 적힘", Sn[("box_side", "r2")]["denom"] == 5 and "등급 없음" in Sn[("box_side", "r2")]["grade"]
      and "다시 찍을 것 (녹화 없음): posgt_box_side_2 P02" in pa.summary_text(recs, norec, Sn, pa.pick_method([]), "시험"))
low = rows45() + rows0([4, 4, 12, 12, 12, 12])                # 주: 0° 먼저 찍은 L·C 안, R 밖 → 5/6 통과. 0°만: 2/6 실패
Sl, _ = pa.summarize(recs, low)
sl = Sl[("box_side", "r2")]
check("66h 로봇 규칙에 쓸 등급 = 주 등급과 0°만 등급 가운데 낮은 쪽 (주 통과, 0°만 실패 → 실패)", sl["grade"] == "통과" and sl["robot"] == ("실패", "통과", "실패"), str(sl["robot"]))
tl = pa.summary_text(recs, low, Sl, pa.pick_method([]), "시험")
check("66i 요약에 두 등급과 쓴 쪽이 적힘", "로봇 규칙에 쓸 등급 (계획 4-4: 주 등급과 0°만 등급 가운데 낮은 쪽): 실패 (주 통과, 0°만 실패)" in tl and "0°만 (참고)" in tl and "45°만 (참고)" in tl)
check("66j 낮은 쪽 고르기: 같으면 그 등급, 등급 없는 쪽이 있으면 None", pa.robot_grade("주의", "주의") == "주의" and pa.robot_grade("실패", "통과") == "실패" and pa.robot_grade("통과", "등급 없음 (분모가 6이 아님)") is None)
plan6 = [frow("posgt_box_side", k + 2, s, a, 4) for k, (s, a) in enumerate([("L", 0), ("L", 45), ("C", 0), ("C", 45), ("R", 0), ("R", 45)])]
Sp, _ = pa.summarize(recs, plan6)
check("66k 계획 4-2 그대로 찍은 6자리(L·C·R × 0°·45°)는 전처럼 이름 없이 주 등급", Sp[("box_side", "r2")]["label"] == "" and Sp[("box_side", "r2")]["is_main"] and Sp[("box_side", "r2")]["grade"] == "통과" and not Sp[("box_side", "r2")]["refs"])
tum = [frow("posgt_tumbler_2", k + 2, s, 0, 4, model="tumbler") for k, s in enumerate("LCRLCR")]
St, _ = pa.summarize(recs, tum)
check("66l 텀블러(L·C·R 두 번, 방향 없음)는 전처럼 6자리 그대로", St[("tumbler", "r2")]["label"] == "" and St[("tumbler", "r2")]["denom"] == 6 and St[("tumbler", "r2")]["is_main"])
flat = rows45("box_flat", "posgt_box_flat") + rows0([6, 6, 6, 6, 6, 6], "box_flat", "posgt_box_flat_2")
Sf, _ = pa.summarize(recs, flat)
check("66m 상자 눕힘도 같은 셈 (주 6자리의 5 mm 넘은 수 + 참고), 로봇 등급은 없음", Sf[("box_flat", "r2")]["label"] == pa.LABEL_MAIN and Sf[("box_flat", "r2")]["over5"] == 3 and Sf[("box_flat", "r2")]["robot"] is None)

# --- 번호 확인 (정한 것 H, 기획 P1) ---
PTS = [f"P{k:02d}" for k in range(1, 8)]
m7, ok7, why7 = pa.seq_map(PTS, range(1, 8), set())
check("70 P01~P07 일곱 개 → 번호 그대로", ok7 and m7 == {p: i + 1 for i, p in enumerate(PTS)} and why7 == "번호 그대로")
m8, ok8, why8 = pa.seq_map(PTS, range(1, 9), set())
check("71 여덟 개(시험 녹화가 같은 장면에 섞임) → 자리 확인 필요", not ok8 and "자리 확인 필요" in why8, why8)
m8, ok8, why8 = pa.seq_map(PTS, range(1, 9), {3})
check("72 여덟 개 + 'P03 버림' → 뒤 번호가 한 칸씩 당겨짐 (양식 P03 ← 파일 P04, P07 ← P08)", ok8 and m8["P02"] == 2 and m8["P03"] == 4 and m8["P07"] == 8, why8)
m8, ok8, why8 = pa.seq_map(PTS, range(1, 9), {1})
check("73 시험으로 찍은 P01을 버림 → 빈 종이는 파일 P02", ok8 and m8["P01"] == 2 and m8["P02"] == 3)
check("74 여섯 개(하나 빠짐) → 자리 확인 필요, 있는 번호만 그대로 댐", not pa.seq_map(PTS, [1, 2, 3, 4, 5, 6], set())[1] and pa.seq_map(PTS, [1, 2, 3, 4, 5, 6], set())[0].get("P07") is None)
check("75 다시 찍기가 같은 장면에 들어감 (P01~P14) → 자리 확인 필요", not pa.seq_map(PTS, range(1, 15), set())[1])
check("76 버림이라 적은 번호가 폴더에 없음 → 자리 확인 필요", not pa.seq_map(PTS, range(1, 8), {9})[1] and "폴더에 없음" in pa.seq_map(PTS, range(1, 8), {9})[2])
check("77 note에서 버림 번호를 읽음", pa.discards_of(["P03 버림", "", "종이 밀림, p8버림 P10 버림"]) == {3, 8, 10} and pa.discards_of(["버림 없음", None]) == set())
check("78 번호 순서와 녹화 시각 순서", pa.time_order_ok({1: "2026-12-12T10:00:00", 2: "2026-12-12T10:01:00", 3: None}) and not pa.time_order_ok({1: "2026-12-12T10:05:00", 2: "2026-12-12T10:01:00"}))
fdir = os.path.join(tmp, "20261212_posgt_box_side")
os.makedirs(fdir)
for k in (1, 2, 3):
    open(os.path.join(fdir, f"P{k:02d}.db3"), "wb").close()
    io.open(os.path.join(fdir, f"P{k:02d}.json"), "w", encoding="utf-8").write('{"recorded": "2026-12-12T10:0%d:00"}' % k)
open(os.path.join(fdir, "P01_f6.jsonl"), "wb").close()
ff, when = pa.folder_files(fdir)
check("79 폴더의 P*.db3를 세고 f6 없는 것은 None", sorted(ff) == [1, 2, 3] and ff[1].endswith("P01_f6.jsonl") and ff[2] is None and when[3].endswith("10:03:00"))
pl = {"n": [0.0, -0.6, -0.8], "d": 500.0, "at": "2026-12-12T09:00:00"}
check("80 평면이 같은가 (n, d, 잡은 때)", pa.same_plane(pl, dict(pl)) and not pa.same_plane(pl, {**pl, "at": "2026-12-12T11:00:00"}) and not pa.same_plane(pl, {**pl, "d": 506.0}))

check("66 find_rec: 폴더가 없으면 None", pa.find_rec(tmp, "posgt_none")[0] is None)
os.makedirs(os.path.join(tmp, "20261212_posgt_mouse"))
os.makedirs(os.path.join(tmp, "20261213_posgt_mouse"))
os.makedirs(os.path.join(tmp, "20261212_posgt_mouse_2"))
os.makedirs(os.path.join(tmp, "20261212_test_posgt_mouse"))
check("67a find_rec: 장면 이름이 똑같은 폴더만 (posgt_mouse_2, test_posgt_mouse는 다른 장면)", len([1 for d in os.listdir(tmp) if "mouse" in d]) == 4 and os.path.basename(pa.find_rec(tmp, "posgt_mouse_2")[0]) == "20261212_posgt_mouse_2"
      and all(os.path.basename(pa.find_rec(tmp, "posgt_mouse", t)[0]).endswith("_posgt_mouse") for t in ("", "2026-12-12")))
check("67 find_rec: 둘이면 rec_time 날짜가 맞는 것, 없으면 뒤 것", os.path.basename(pa.find_rec(tmp, "posgt_mouse", "2026-12-12T10:00")[0]).startswith("20261212") and os.path.basename(pa.find_rec(tmp, "posgt_mouse")[0]).startswith("20261213"))

pk = pa.pick_method([(5.0, 7.0), (6.0, 8.0), (9.0, 4.0)])
check("36a 방식 고르기 글에 d의 정의가 들어감 (d = r2 − 옆면 점, 여기서는 중앙값 −2.00)", "d = r2 판정 값 − 옆면 점 판정 값" in pk["why"] and "-2.00" in pk["why"] and pk["pick"] == "r2", pk["why"])

shutil.rmtree(tmp, ignore_errors=True)                  # 이 시험이 만든 임시 폴더만 지운다
print(f"\n{N['pass']} PASS, {N['fail']} FAIL")
sys.exit(1 if N["fail"] else 0)

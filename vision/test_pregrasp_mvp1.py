# -*- coding: utf-8 -*-
"""pregrasp_mvp1.py 시험 (PC, 수정 2회차). 녹화 파일 없이 지어낸 값으로 돈다 (.db3 읽기도 지어낸 작은 파일로 본다).

실행: python -X utf8 test_pregrasp_mvp1.py     (또는 PYTHONIOENCODING=utf-8 python test_pregrasp_mvp1.py)
Windows 기본 콘솔(cp949)에서는 "−" 같은 글자를 못 찍어 멈추므로 위처럼 돌린다.
"""
import io
import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pregrasp_mvp1 as m

PLANE = {"n": [0.0, 0.0, -1.0], "d": 500.0, "K": [600.0, 600.0, 320.0, 240.0]}   # 카메라가 곧게 내려다봄, 작업대는 z = 500
DIMS = {"tumbler": {"diameter_mm": 85.0}, "box": {"length_mm": 115.0, "width_mm": 95.0, "height_mm": 40.0},
        "mouse": {"width_mm": 79.0, "length_mm": 120.0, "height_mm": 78.5}}
REAL_N = [-0.04923635811203797, -0.6173901975515267, -0.7851147209211848]
N = 0


def ok(name, cond, extra=""):
    global N
    N += 1
    print(("PASS " if cond else "FAIL ") + name + ("" if isinstance(extra, str) and extra == "" else " " + str(extra)))
    if not cond:
        raise SystemExit(1)


def near(a, b, tol=1e-6):
    return abs(a - b) <= tol


# 1. 평면 좌표
ex, ey = m.plane_axes(REAL_N)
n = np.asarray(REAL_N)
ok("1 ex·ey·n 서로 직각, 길이 1", near(ex @ n, 0) and near(ey @ n, 0) and near(ex @ ey, 0) and near(np.linalg.norm(ex), 1) and near(np.linalg.norm(ey), 1))
ok("1b ey = n × ex", np.allclose(ey, np.cross(n, ex)))
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import f023
    fx_, fy_ = f023.plane_axes(n)
    ok("1c f023.plane_axes와 같은 값", np.allclose(ex, fx_) and np.allclose(ey, fy_))
    ok("1d ang_diff180이 f023과 같은 값", all(near(m.ang_diff180(a, b), f023.ang_diff180(a, b)) for a in (0, 10, 95, 179) for b in (0, 5, 100, 170)))
except ImportError as e:
    print("SKIP 1c·1d f023을 불러오지 못함:", e)
p = m.to_plane([10.0, 20.0, 450.0], PLANE)
ok("1e 높이 = n·p + d", near(p[2], 50.0), p)

# 2. 텀블러: 세운 원기둥 r 42.5, 높이 160
cyl = m.build_model("tumbler", [100.0, 0.0, 450.0], None, PLANE, DIMS)       # 앞면 점 높이 50 → 옆면 점
ok("2 텀블러 축 = 눌러 놓은 점에서 시선 쪽으로 42.5", np.allclose(cyl["c"], [142.5, 0.0]) and cyl["h"] == 160.0 and not cyl["top_pt"], cyl["c"])
ok("2b 옆으로 100 mm 밖 → 57.5", near(m.surface_dist(np.array([242.5, 0.0, 30.0]), cyl), 57.5))
ok("2c 안쪽 → 0 (자른 거리)", m.surface_dist(np.array([150.0, 5.0, 30.0]), cyl) == 0.0)
ok("2d 윗면 위 40 mm → 40 (높이 160을 씀)", near(m.surface_dist(np.array([150.0, 0.0, 200.0]), cyl), 40.0))
ok("2e 옆 30, 위 40 → 50", near(m.surface_dist(np.array([142.5 + 72.5, 0.0, 200.0]), cyl), 50.0))
ok("2f 부호 있는 거리: 안쪽은 −, 옆면까지 가까운 쪽", near(m.signed_dist(np.array([142.5 + 32.5, 0.0, 30.0]), cyl), -10.0))
ok("2g 부호 있는 거리: 윗면 바로 아래 5 mm → −5", near(m.signed_dist(np.array([142.5, 0.0, 155.0]), cyl), -5.0))
top = m.build_model("tumbler", [100.0, 0.0, 355.0], None, PLANE, DIMS)        # 앞면 점 높이 145 → 윗면 점
ok("2h 앞면 점 높이 ≥ 145이면 밀지 않음", top["top_pt"] and top["push_mm"] == 0.0 and np.allclose(top["c"], [100.0, 0.0]), (top["ref_h_mm"], top["c"]))
side144 = m.build_model("tumbler", [100.0, 0.0, 356.0], None, PLANE, DIMS)    # 144 → 밂
ok("2i 높이 144이면 42.5 밂", (not side144["top_pt"]) and near(side144["push_mm"], 42.5))
no_h = m.build_model("tumbler", [100.0, 0.0, 450.0], None, PLANE, DIMS, tumbler_h=None)
ok("2j 높이를 안 주면 옆 거리만 (윗면 위도 0)", m.surface_dist(np.array([150.0, 0.0, 400.0]), no_h) == 0.0 and not no_h["top_pt"])

# 3. 상자: 자세별 모형, 미는 양
lying = m.build_model("box", [100.0, 0.0, 480.0], 90.0, PLANE, DIMS, pose=m.LYING)     # grip 90 → 긴 변 방향 0° (ex), 앞면 점 높이 20
ok("3 눕힘: 바닥 115×95, 높이 40, 닫는 폭 95, 준비 벌림 100", (lying["ha"], lying["hb"], lying["h"], lying["close"], lying["ready_open"]) == (57.5, 47.5, 40.0, 95.0, 100.0))
ok("3b 시선이 긴 변과 나란하면 57.5 밂", near(lying["push_mm"], 57.5) and np.allclose(lying["c"], [157.5, 0.0]), (lying["push_mm"], lying["c"]))
ok("3c 시선이 긴 변과 직각이면 47.5", near(m.build_model("box", [100.0, 0.0, 480.0], 0.0, PLANE, DIMS, pose=m.LYING)["push_mm"], 47.5))
ok("3d 45°이면 min(57.5, 47.5)/cos45 = 67.18", near(m.build_model("box", [100.0, 0.0, 480.0], 45.0, PLANE, DIMS, pose=m.LYING)["push_mm"], 47.5 / math.cos(math.radians(45)), 1e-6))
ok("3e push_amount: 0°, 90°, 45° (세운 상자 57.5/20)", near(m.push_amount(57.5, 20.0, 1.0, 0.0), 57.5) and near(m.push_amount(57.5, 20.0, 0.0, 1.0), 20.0)
   and near(m.push_amount(57.5, 20.0, math.sqrt(0.5), math.sqrt(0.5)), 20.0 / math.sqrt(0.5)))
c = lying["c"]
ok("3f 윗면 위 10 mm → 10", near(m.surface_dist(np.array([c[0], c[1], 50.0]), lying), 10.0))
ok("3g 긴 변 끝 밖 20 mm → 20", near(m.surface_dist(np.array([c[0] + 77.5, c[1], 20.0]), lying), 20.0))
ok("3h 모서리 밖 (3, 4, 0) → 5", near(m.surface_dist(np.array([c[0] + 60.5, c[1] + 51.5, 20.0]), lying), 5.0))
ok("3i 안쪽 → 0, 부호 있는 거리는 윗면까지 −5", m.surface_dist(np.array([c[0], c[1], 35.0]), lying) == 0.0 and near(m.signed_dist(np.array([c[0], c[1], 35.0]), lying), -5.0))
ok("3j grip_deg 없으면 모형 없음", m.build_model("box", [100.0, 0.0, 480.0], None, PLANE, DIMS, pose=m.LYING) is None)
lying_top = m.build_model("box", [100.0, 0.0, 475.0], 90.0, PLANE, DIMS, pose=m.LYING)  # 높이 25 = 40 − 15 → 윗면 점
ok("3k 눕힘에서 앞면 점 높이 ≥ 25이면 밀지 않음", lying_top["top_pt"] and lying_top["push_mm"] == 0.0)
side = m.build_model("box", [100.0, 0.0, 405.0], 90.0, PLANE, DIMS, pose=m.SIDE)        # 앞면 점 높이 95 → 윗면 점
ok("3l 옆세움: 바닥 115×40, 높이 95, 닫는 폭 40, 준비 벌림 60", (side["ha"], side["hb"], side["h"], side["close"], side["ready_open"]) == (57.5, 20.0, 95.0, 40.0, 60.0))
ok("3m 옆세움 윗면 점은 밀지 않음", side["top_pt"] and np.allclose(side["c"], [100.0, 0.0]))
ok("3n 옆세움: 손끝이 높이 100이면 눕힘 모형은 60, 옆세움 모형은 5", near(m.surface_dist(np.array([100.0, 0.0, 100.0]), side), 5.0)
   and near(m.surface_dist(np.array([lying["c"][0], 0.0, 100.0]), lying), 60.0))
ok("3o 옆세움: 두께 쪽 옆 10 mm 밖 → 10", near(m.surface_dist(np.array([100.0, 30.0, 50.0]), side), 10.0))
ok("3p 닫는 폭: 텀블러 85, 마우스 79", m.shape_of("tumbler", DIMS)["close"] == 85.0 and m.shape_of("mouse", DIMS)["close"] == 79.0 and m.ready_open(79.0) == 99.0)

# 3-2-1 자세 가르기
ok("3q 입력표가 기준", m.box_pose("demo20_03_box", 21.3)[:2] == (m.LYING, "입력표") and m.box_pose("demo20_17_box", 100.7)[0] == m.SIDE and m.box_pose("test01_box/P01", 91.6)[0] == m.SIDE)
ok("3r 입력표와 높이가 다르면 경고", m.box_pose("demo20_03_box", 80.0)[0] == m.LYING and m.box_pose("demo20_03_box", 80.0)[2] is not None and m.box_pose("demo20_03_box", 21.3)[2] is None)
ok("3s 입력표에 없으면 60 mm로 가름", m.box_pose("new_box", 59.9)[0] == m.LYING and m.box_pose("new_box", 60.0)[0] == m.SIDE and m.box_pose("new_box", 60.0)[2] is None)
ok("3t 입력표: 눕힘 3, 옆세움 5", sorted(m.POSE_TABLE.values()).count(m.LYING) == 3 and sorted(m.POSE_TABLE.values()).count(m.SIDE) == 5)

# 4. 각도
ok("4 턱 각도 0~180 접기", near(m.jaw_deg([0, 0, 400], [10, 0, 410], PLANE), 0.0) and near(m.jaw_deg([10, 0, 400], [0, 0, 400], PLANE), 0.0))
ok("4b 차는 −90~90", near(m.ang_diff180(170.0, 10.0), -20.0) and near(m.ang_diff180(10.0, 170.0), 20.0) and near(m.ang_diff180(95.0, 0.0), -85.0))
am = m.axis_median_deg([178.0, 179.0, 1.0, 2.0, 0.0])
ok("4c 축 중앙값이 0/180 경계를 넘김", near(am, 0.0, 1e-6) or near(am, 180.0, 1e-6), am)
al, L = m.approach_alpha([0, 0, 400], [0, 0, 450], PLANE)               # 작업대 쪽(−n)으로 50
ok("4d 곧게 내려오면 α = +90", near(al, 90.0) and near(L, 50.0), al)
ok("4e 옆으로만 움직이면 α = 0", near(m.approach_alpha([0, 0, 400], [50, 0, 400], PLANE)[0], 0.0))
ok("4f 올라가면 음수", m.approach_alpha([0, 0, 400], [30, 0, 370], PLANE)[0] < 0)

# 5. 도착 문턱 = max(10, |부호 있는 거리| p95), 5 mm 올림
ok("5 p95 7 → 10", m.threshold_from([7.0] * 20)[0] == 10.0)
ok("5b p95 12 → 15", m.threshold_from([12.0] * 20)[0] == 15.0)
ok("5c p95 15 → 15", m.threshold_from([15.0] * 20)[0] == 15.0)
ok("5d 음수도 크기로 셈: −56.37 → 60", m.threshold_from([-56.37] * 20)[0] == 60.0 and near(m.threshold_from([-56.37] * 20)[1], 56.37))
ok("5e 값 없으면 10", m.threshold_from([])[0] == 10.0)
s = m.noise_stat([-10.0, 0.0, 20.0, 30.0])
ok("5f 치우침 = 부호 있는 중앙값, 안쪽 수", near(s["bias_median"], 10.0) and s["n_inside"] == 1 and s["n"] == 4, s)

# 6. 정답 시각 규칙 (score_demo20.py: 0.3초 안이면 평균, 넘으면 뺌)
head = "trial_id,scene_name,target_cls,labeler,fps,ref_ok_3s,gt_has_contact,gt_has_grasp,gt_has_lift,gt_has_release,gt_contact_cam_ts_ms\n"
with tempfile.TemporaryDirectory() as td:
    rows1 = ["T1,a,box,x,30,1,1,1,1,1,1000.0", "T2,b,box,x,30,1,1,1,1,1,1000.0", "T3,c,box,x,30,1,1,1,0,1,1000.0", "T4,d,box,x,30,1,0,0,0,0,"]
    rows2 = ["T1,a,box,y,30,1,1,1,1,1,1200.0", "T2,b,box,y,30,1,1,1,1,1,1300.2", "T3,c,box,y,30,1,1,0,0,1,", "T4,d,box,y,30,1,0,0,0,0,"]
    ps = []
    for k, rows in enumerate((rows1, rows2)):
        p_ = os.path.join(td, f"gt{k}.csv")
        with io.open(p_, "w", encoding="utf-8-sig") as f:
            f.write("# 설명 줄\n" + head + "\n".join(rows) + "\n")
        ps.append(p_)
    g = m.read_gt(ps)
ok("6 0.2초 차 → 평균", g["a"]["status"] == "씀" and near(g["a"]["contact_ms"], 1100.0))
ok("6b 0.3002초 차 → 표시 갈림", g["b"]["status"] == "표시 갈림" and g["b"]["contact_ms"] is None)
ok("6c 한쪽만 → 뺌", g["c"]["status"] == "한쪽만 표시" and g["c"]["contact_ms"] is None)
ok("6d 둘 다 없음 → 정답 없음", g["d"]["status"] == "정답 없음")
ok("6e 두 표시자의 잡기·들기 표시를 둘 다 읽음", g["c"]["has_grasp"] == [1, 0] and g["a"]["has_lift"] == [1, 1])
fake = [{"group": "demo20", "cls": "box", "trial": "T1", "gt_has_grasp": [1, 1], "gt_has_lift": [1, 1]},
        {"group": "demo20", "cls": "box", "trial": "T3", "gt_has_grasp": [1, 0], "gt_has_lift": [0, 0]},
        {"group": "demo20", "cls": "box", "trial": "D12", "gt_has_grasp": [1, 1], "gt_has_lift": [1, 0]},
        {"group": "demo20", "cls": "mouse", "trial": "T5", "gt_has_grasp": [1, 1], "gt_has_lift": [1, 1]},
        {"group": "practice1210", "cls": "box", "trial": None, "gt_has_grasp": None, "gt_has_lift": None}]
ok("6f 잡는 상자 = 두 표시자 모두 잡기, D12 뺌", [t["trial"] for t in m.pick_box_grasp(fake)] == ["T1"])
ok("6g 드는 판 = 두 표시자 모두 들기", [t["trial"] for t in m.pick_lift(fake)] == ["T1", "T5"])


# 7. 지어낸 한 판: 텀블러에 옆에서 다가가 잡고 듦
def hand(tcp_x, open_mm, wrist, tips=("보임", "보임"), d3=50.0, z=440.0):
    return {"hand_depth_mm": 430.0, "wrist_3d": wrist, "thumb_3d": [tcp_x, -open_mm / 2.0, z], "index_3d": [tcp_x, open_mm / 2.0, z],
            "d3_mm": d3, "index_d3_mm": d3, "tips": {"4": tips[0], "8": tips[1]}}


def line(i, t, h, lift=None, hold=False, state="없음", xyz=(100.0, 0.0, 450.0), cls="tumbler", grip=30.0):
    return {"frame": i, "cam_ts_ms": 1000.0 * t, "objects": [{"cls": cls, "conf": 0.9, "xyz": list(xyz), "grip_deg": grip}],
            "hand": h, "f5_state": state, "hidden_hold": hold, "obj_lift_mm": lift, "_fx": 600.0}


def rest(lines, t, sec, **kw):
    while sec > 1e-9:
        lines.append(line(len(lines), t, None, **kw)); t += 0.05; sec -= 0.05
    return t


def approach(lines, t, x0=-100.0, x1=100.0, step=10.0, stale=True, **kw):
    """TCP가 x로 다가감 (축 x = 142.5, 겉면 x = 100 → TCP 거리 = 100 − x). 짝수 걸음마다 묵은 줄을 하나 끼움."""
    x, k = x0, 0
    while x <= x1 + 1e-9:
        h = hand(x, 120.0, [x - 80.0, 0.0, 440.0], d3=max(0.0, 100.0 - x))
        lines.append(line(len(lines), t, h, state="접근", **kw)); t += 0.05
        if stale and k % 2 == 0:                        # 손 추적을 건너뛴 프레임: 같은 화소, 값도 같음 → 묵은 줄
            lines.append(line(len(lines), t, dict(h), state="접근", **kw)); t += 0.05
        x += step
        k += 1
    return t


lines = []
t = rest(lines, 0.0, 3.5)
t = approach(lines, t)
t_touch = t
for j in range(10):                                     # 쥔 채 가려짐
    tips = ("가려짐", "보임") if j < 4 else ("깊이없음", "가려짐") if j < 6 else ("보임", "보임")
    h = None if j in (8, 9) else hand(100.0 + j * 0.01, 80.0, [20.0 + j, 0.0, 440.0], tips=tips, d3=0.0)
    lines.append(line(len(lines), t, h, lift=5.0 * j, hold=(j >= 8), state="잡기")); t += 0.05
meta = {"scene": "syn", "f0_plane": PLANE, "f45_config": {"object_dims_mm": DIMS}, "f5_target_cls": None,
        "f5_transitions": [{"to": "접근", "cam_ts_ms": 3600.0}, {"to": "잡기", "cam_ts_ms": 1000.0 * t_touch}]}
m.mark_fresh(lines)
r = m.analyze_take("syn_thumbler", "practice1210", meta, lines, None, thr_mm=10.0)
e = r["episodes"][r["main"]]
ok("7 대상 = 최빈값, 파일 이름(thumbler)과 맞음", r["cls"] == "tumbler" and r["target_how"] != "f5_target_cls" and r["name_match"] is True)
ok("7b 묵은 줄을 뺌", r["n_hand"] > r["n_fresh"] and r["n_fresh"] == 21 + 8, (r["n_hand"], r["n_fresh"]))
fresh_valid = [l for l in lines if l["dist"] is not None]
ok("7c TCP 거리 = 100 − x", all(near(l["dist"], max(0.0, 100.0 - l["hand"]["thumb_3d"][0]), 1e-6) for l in fresh_valid))
cross = next(l for l in fresh_valid if l["dist"] <= 50.0)
ok("7d ② 50 mm 통과 줄", near(e["cross_s"], cross["t"]) and near(e["cross_dist_mm"], 50.0) and e["cross_from_far"] is True, e["cross_s"])
ok("7e 2번 값 미리 벌림 = 120 / 85", near(e["preshape"], 120.0 / 85.0) and r["ready_open_mm"] == 100.0)
arr = next(l for l in fresh_valid if l["dist"] <= 10.0)
ok("7f ④ 도착 = 처음 10 mm 안", near(e["arrive_s"], arr["t"]) and e["approach_n"] == 5, (e["arrive_s"], e["approach_n"]))
ok("7g 3번 값: 옆 (α 0°, 40 mm), 끝 줄 = 도착 문턱", e["approach_dir"] == "옆" and near(e["alpha_deg"], 0.0) and near(e["move_mm"], 40.0) and e["alpha_end"] == "도착 문턱", (e["alpha_deg"], e["move_mm"]))
ok("7h 기준 시각 = F5 잡기 진입만", e["ref_how"] == "F5 잡기 진입만" and near(e["ref_s"], t_touch))
ok("7i 4번 값: 턱 90° vs grip 30° → 60°", e["jaw_status"] == "있음" and near(abs(e["jaw_minus_f3_deg"]), 60.0), e["jaw_minus_f3_deg"])
ok("7j ⑥ 들림 = obj_lift_mm 30 넘는 첫 줄", near(e["lift_s"], t_touch + 0.05 * 6), e["lift_s"])
o = r["occ"]
ok("7k 5번 값 세 갈래", (o["a_none"], o["b_nodepth"], o["c_hidden"]) == (2, 2, 4) and o["n"] == o["a_none"] + o["b_nodepth"] + o["c_hidden"] + o["visible"], o)
ok("7l D: 깊이없음 + 가려짐이 겹친 줄은 ⓑ로 세고 수를 따로 적음", o["overlap_bc"] == 2 and o["b_nodepth"] == 2, o)
ok("7m 문턱 없이 돌리면 도착은 비움", m.analyze_take("syn_thumbler", "practice1210", meta, lines, None)["episodes"][0]["arrive_s"] is None)
hid = [l for l in lines if l["hand"] and l["fresh"] and l["hand"]["tips"]["4"] == "가려짐"]
ok("7n 가려진 줄은 TCP 거리 없음, 보이는 손끝만 손끝 거리", len(hid) == 4 and all(l["dist"] is None and l["sdist"] is None and list(l["tip_sd"]) == ["8"] for l in hid))
nod = [l for l in lines if l["hand"] and l["fresh"] and l["hand"]["tips"]["4"] == "깊이없음"]
ok("7o 깊이없음·가려짐 줄은 손끝 거리도 없음", len(nod) == 2 and all(l["dist"] is None and l["tip_sd"] == {} for l in nod))
r_nh = m.analyze_take("syn_thumbler", "practice1210", meta, lines, None, thr_mm=10.0, tumbler_h=None)
ok("7p 텀블러 높이를 안 주면 측정 불가: 도착 없음", r_nh["measurable"] is False and r_nh["episodes"][0]["arrive_s"] is None and r_nh["episodes"][0]["arrive_note"] != "")

# 3번 값: 도착 줄이 통과 줄과 같을 때 (문턱 60 mm)
r60 = m.analyze_take("syn_thumbler", "practice1210", meta, lines, None, thr_mm=60.0)
e60 = r60["episodes"][0]
last_before = [l for l in lines if l["fresh"] and cross["t"] < l["t"] < t_touch - 1e-6][-1]
ok("7q 도착 = 통과이면 끝 줄 = F5 잡기 진입 직전의 새 손 줄", near(e60["arrive_s"], e60["cross_s"]) and e60["alpha_end"] == "F5 잡기 진입 직전"
   and near(e60["move_mm"], last_before["hand"]["wrist_3d"][0] - cross["hand"]["wrist_3d"][0]) and e60["approach_dir"] == "옆", (e60["move_mm"], e60["alpha_end"]))
meta_ng = dict(meta, f5_transitions=[])
e60n = m.analyze_take("syn_thumbler", "practice1210", meta_ng, lines, None, thr_mm=60.0)["episodes"][0]
ok("7r 잡기 진입도 없으면 구간 없음 (위·옆으로 세지 않음)", e60n["approach_dir"] == "구간 없음" and e60n["alpha_deg"] is None)

# 8. 잡음 바닥 창: 정답 ±0.1초, 새 줄만, 손끝 각각 부호 있는 거리
gt_t = lines[next(i for i, l in enumerate(lines) if l["hand"] and near(l["hand"]["thumb_3d"][0], 60.0))]["t"]
gt = {"syn": {"contact_ms": 1000.0 * gt_t, "status": "씀", "gap_s": 0.0, "trial": "T1", "has_lift": [1, 1], "has_grasp": [1, 1]}}
rg = m.analyze_take("syn_thumbler", "demo20", meta, lines, gt, thr_mm=10.0)
win = [l for l in lines if l["hand"] and abs(l["t"] - gt_t) <= 0.1 + 1e-9]
win_fresh = [l for l in win if l["fresh"]]
ok("8 창 안에 묵은 줄이 있고 그것은 빠짐", len(win) > len(win_fresh) and len(rg["noise"]) == 2 * len(win_fresh), (len(win), len(win_fresh), len(rg["noise"])))
want = sorted(math.hypot(142.5 - l["hand"]["thumb_3d"][0], 60.0) - 42.5 for l in win_fresh for _ in (0, 1))
ok("8b 값 = 손끝 각각의 부호 있는 거리 (자르지 않음)", np.allclose(sorted(x["sd"] for x in rg["noise"]), want), want)
ok("8c 창 밖 줄은 안 들어감", all(abs(x["t"] - gt_t) <= 0.1 + 1e-9 for x in rg["noise"]))
ok("8d 정답 시각이 없으면 잡음 값 없음", m.analyze_take("syn_thumbler", "demo20", meta, lines, {"syn": dict(gt["syn"], contact_ms=None, status="표시 갈림")}, thr_mm=10.0)["noise"] == [])

# 9. 기준 시각 = min(F5 잡기 진입, 정답 닿음), 그 뒤 줄은 4번 값에 안 씀
eg = rg["episodes"][rg["main"]]
ok("9 둘 다 있으면 이른 쪽 (정답 닿음)", eg["ref_how"] == "둘 중 이른 쪽" and near(eg["ref_s"], gt_t) and gt_t < t_touch)
ok("9b 4번 값은 기준 시각보다 앞 줄 (30 mm 안이 없어 없음)", eg["jaw_status"] == "없음" and eg["jaw_last_s"] is None)
gt_late = {"syn": dict(gt["syn"], contact_ms=1000.0 * (t_touch + 0.2))}
el = m.analyze_take("syn_thumbler", "demo20", meta, lines, gt_late, thr_mm=10.0)["episodes"][0]
ok("9c 정답이 더 늦으면 잡기 진입이 기준, 4번 값 줄은 그 앞", near(el["ref_s"], t_touch) and el["jaw_last_s"] < t_touch and el["jaw_last_dist_mm"] <= 30.0, (el["ref_s"], el["jaw_last_s"]))
gt_only = m.analyze_take("syn_thumbler", "demo20", meta_ng, lines, gt, thr_mm=10.0)["episodes"][0]
ok("9d 잡기 진입이 없으면 정답 닿음만", gt_only["ref_how"] == "정답 닿음만" and near(gt_only["ref_s"], gt_t))

# 10. 쉬는 구간이 둘이면 모형을 다시 잡음
l2 = []
t2 = rest(l2, 0.0, 3.5)
t2 = approach(l2, t2, x0=-100.0, x1=60.0)
t2 = rest(l2, t2, 2.0, xyz=(300.0, 0.0, 450.0))         # 물체를 x로 200 옮겨 놓고 손이 떠남
t_ep2 = t2
t2 = approach(l2, t2, x0=150.0, x1=300.0, xyz=(300.0, 0.0, 450.0))
m.mark_fresh(l2)
r2 = m.analyze_take("two_thumbler", "practice1210", meta_ng, l2, None, thr_mm=10.0)
ok("10 모형 2번, 구간 2개", r2["n_models"] == 2 and r2["n_episodes"] == 2, (r2["n_models"], r2["n_episodes"]))
ok("10b 둘째 모형의 축이 200 옮겨짐", near(r2["model_refs"][1]["c"][0] - r2["model_refs"][0]["c"][0], 200.0, 0.11), r2["model_refs"])
d_ep2 = [l for l in l2 if l["dist"] is not None and l["t"] >= t_ep2]
ok("10c 둘째 구간 거리는 새 모형으로: 300 − x", all(near(l["dist"], max(0.0, 300.0 - l["hand"]["thumb_3d"][0]), 1e-6) for l in d_ep2) and len(d_ep2) > 5)
ok("10d 둘째 구간에도 50 mm 통과가 있음", r2["n_cross_episodes"] == 2)

# 11. 손이 멈춘 구간 (손목 0.5초 동안 5 mm 안)
l3 = []
t3 = rest(l3, 0.0, 3.5)
for k in range(14):                                     # 0.65초, 손목은 2 mm 안에서만 움직이고 TCP는 80~84 mm 사이
    l3.append(line(len(l3), t3, hand(20.0 - 2.0 * (k % 3), 120.0, [-60.0 + 2.0 * (k % 2), 0.0, 440.0]), state="접근")); t3 += 0.05
for k in range(6):                                      # 그 뒤 크게 움직임
    l3.append(line(len(l3), t3, hand(40.0 + 10.0 * k, 120.0, [-40.0 + 10.0 * k, 0.0, 440.0]), state="접근")); t3 += 0.05
m.mark_fresh(l3)
r3 = m.analyze_take("still_thumbler", "practice1210", meta_ng, l3, None, thr_mm=10.0)
ok("11 멈춘 구간 1개, 흔들림 폭 4 mm", len(r3["still"]) == 1 and near(r3["still"][0]["range"], 4.0) and r3["still"][0]["n"] == 14, r3["still"])
ok("11b 구간은 0.5초 넘고 움직이는 줄은 안 들어감", r3["still"][0]["t_to"] - r3["still"][0]["t_from"] >= 0.5 and near(r3["still"][0]["t_to"], l3[70 + 13]["t"]))

# 12. 상자 자세가 판 분석에 들어감 (옆세움)
l4 = []
t4 = rest(l4, 0.0, 3.5, xyz=(100.0, 0.0, 405.0), cls="box", grip=90.0)          # 앞면 점 높이 95
for k in range(8):                                      # 손끝이 높이 100에서 x로 다가옴 (모형 x: 42.5~157.5, y: ±20)
    x = -60.0 + 20.0 * k
    l4.append(line(len(l4), t4, hand(x, 60.0, [x - 80.0, 0.0, 400.0], z=400.0), state="접근", xyz=(100.0, 0.0, 405.0), cls="box", grip=90.0)); t4 += 0.05
m.mark_fresh(l4)
meta_b = dict(meta_ng, f5_target_cls="box")
r4 = m.analyze_take("new_box/P01", "practice1210", meta_b, l4, None, thr_mm=10.0)
ok("12 입력표에 없는 상자는 높이로 옆세움", r4["pose"] == m.SIDE and "높이" in r4["pose_how"] and r4["close_mm"] == 40.0 and r4["ready_open_mm"] == 60.0 and r4["model_h_mm"] == 95.0)
last = [l for l in l4 if l["dist"] is not None][-1]
ok("12b 윗면 위 5 mm에서 거리 5 (눕힘 모형이면 60)", near(last["dist"], 5.0) and near(last["hand"]["thumb_3d"][0], 80.0), last["dist"])
r4t = m.analyze_take("new_box/P01", "practice1210", meta_b, l4, None, thr_mm=10.0, pose_table={"new_box/P01": m.LYING})
ok("12c 입력표가 눕힘이면 입력표를 따르고 경고를 적음", r4t["pose"] == m.LYING and r4t["pose_how"] == "입력표" and len(r4t["warn"]) == 1 and r4t["close_mm"] == 95.0, r4t["warn"])

# 13. 빼는 판
empty = [line(k_, 0.05 * k_, None) for k_ in range(60)]
m.mark_fresh(empty)
ok("13 손 없는 연습 판 → 빈 녹화", m.analyze_take("x_box", "practice1210", meta_ng, empty, None)["exclude"] == "빈 녹화")
stl = [line(k_, 0.05 * k_, hand(-100.0 + 0.01 * k_, 100.0, [-180.0 + 0.01 * k_, 0.0, 440.0])) for k_ in range(60)]
m.mark_fresh(stl)
ok("13b 손이 안 움직인 연습 판 → 정지 녹화", m.analyze_take("x_box", "practice1210", meta_ng, stl, None)["exclude"] == "정지 녹화")
ok("13c 시연 판은 빼지 않음", m.analyze_take("x_box", "demo20", meta_ng, empty, None)["exclude"] is None)

# 14. 묵은 줄 판정 숫자
ok("14 화소 차를 줄마다 남김", all(l["px_diff"] is not None and l["px_diff"] <= m.STALE_PX for l in lines if l["fresh"] is False))
ok("14b 문턱 근처 줄 수와 짝·홀수 맞는 수를 셈", r["px_near_thr"] == 0 and r["px_pairs"] > 0 and 0 < r["parity_agree"] <= r["parity_n"])

# ===== 수정 2회차에 더한 시험 =====
# 15. 미는 방식
t_al = m.build_model("tumbler", [100.0, 0.0, 355.0], None, PLANE, DIMS, push_mode="always")     # 앞면 점 높이 145 (15 mm 규칙이면 안 밂)
t_nv = m.build_model("tumbler", [100.0, 0.0, 450.0], None, PLANE, DIMS, push_mode="never")      # 높이 50 (15 mm 규칙이면 밂)
ok("15 늘 밂: 윗면 점이어도 42.5 밂", t_al["pushed"] and near(t_al["push_mm"], 42.5) and np.allclose(t_al["c"], [142.5, 0.0]) and t_al["top_pt"])
ok("15b 늘 안 밂: 옆면 점이어도 0", (not t_nv["pushed"]) and t_nv["push_mm"] == 0.0 and np.allclose(t_nv["c"], [100.0, 0.0]) and not t_nv["top_pt"])
b_al = m.build_model("box", [100.0, 0.0, 475.0], 90.0, PLANE, DIMS, pose=m.LYING, push_mode="always")
b_nv = m.build_model("box", [100.0, 0.0, 480.0], 90.0, PLANE, DIMS, pose=m.LYING, push_mode="never")
ok("15c 상자도 같음 (늘 밂 57.5, 늘 안 밂 0)", near(b_al["push_mm"], 57.5) and b_nv["push_mm"] == 0.0 and b_al["pushed"] and not b_nv["pushed"])
ok("15d 기본값은 15 mm 규칙 (수정 1회차와 같은 값)", m.build_model("tumbler", [100.0, 0.0, 355.0], None, PLANE, DIMS)["pushed"] is False
   and m.build_model("tumbler", [100.0, 0.0, 356.0], None, PLANE, DIMS)["pushed"] is True)

# 16. 맞춤: |부호 있는 거리| 중앙값이 작은 쪽
ang = np.linspace(0.0, 2.0 * math.pi, 60, endpoint=False)


def ring(cx, r=42.5, hs=(20.0, 60.0, 100.0, 140.0)):
    return np.array([[cx + r * math.cos(a_), r * math.sin(a_), h_] for h_ in hs for a_ in ang])


mp_, mn_ = m.build_model("tumbler", [100.0, 0.0, 450.0], None, PLANE, DIMS, push_mode="always"), m.build_model("tumbler", [100.0, 0.0, 450.0], None, PLANE, DIMS, push_mode="never")
ok("16 맞춤 오차 = |부호 있는 거리| 중앙값 (겉면 위 점은 0)", near(m.fit_error(ring(142.5), mp_)[0], 0.0, 1e-9) and m.fit_error(ring(142.5), mn_)[0] > 10.0)
ok("16b 부호가 섞여도 크기로 셈: −10, −10, +30 → 오차 10, 부호 있는 중앙값 −10",
   m.fit_error(np.array([[142.5 + 32.5, 0.0, 30.0], [142.5 - 32.5, 0.0, 30.0], [142.5 + 72.5, 0.0, 30.0]]), mp_) == (10.0, -10.0))
ch, info = m.choose_push(mp_, mn_, ring(142.5))
ok("16c 민 자리에 점이 있으면 미는 모형", ch is mp_ and info["chosen"] == "밂" and info["err_push"] == 0.0 and info["err_nopush"] > 10.0 and info["n_pts"] == 240, info)
ch, info = m.choose_push(mp_, mn_, ring(100.0))
ok("16d 안 민 자리에 점이 있으면 안 미는 모형", ch is mn_ and info["chosen"] == "안 밂" and info["err_nopush"] == 0.0, info)
mid = np.array([[121.25, 0.0, 50.0]] * 10)             # 두 축의 한가운데 → 두 모형까지 거리가 같음
ok("16e 오차가 같으면 안 미는 쪽", m.choose_push(mp_, mn_, mid)[0] is mn_ and near(m.fit_error(mid, mp_)[0], m.fit_error(mid, mn_)[0]))
ok("16f 물체 점 반경 = 바닥 대각선 + 30", near(m.fit_radius(mp_), 115.0) and near(m.fit_radius(b_al), 2.0 * math.hypot(57.5, 47.5) + 30.0))


# 17. 판 분석에 맞춤이 들어감
class FakeDepth:
    def __init__(self, pts):
        self.pts, self.calls, self.last = pts, [], {"frames": 3}

    def points(self, ts0, ts1, xyz, radius):
        self.calls.append((ts0, ts1, tuple(xyz), radius))
        return self.pts


fd = FakeDepth(ring(100.0))                            # 깊이 점은 "안 민 자리"에 있다. 15 mm 규칙(앞면 점 높이 50)은 밂
rf = m.analyze_take("syn_thumbler", "practice1210", meta, lines, None, thr_mm=10.0, push_mode="fit", depth=fd)
ok("17 맞춤으로 안 밂을 고르고 15 mm 규칙과 갈림을 적음", rf["pushed"] is False and rf["push_mm"] == 0.0 and rf["fit"]["chosen"] == "안 밂" and rf["fit"]["rule15"] == "밂"
   and rf["fit"]["differs_rule15"] is True and rf["fit"]["err_nopush"] == 0.0 and rf["fit"]["frames"] == 3, rf["fit"])
ok("17b 깊이 점은 손 없는 쉬는 구간 창(처음 3초)에서만 달라고 함", len(fd.calls) == 1 and fd.calls[0][0] == 0.0 and fd.calls[0][1] <= 3000.0 + 1e-6 and near(fd.calls[0][3], 115.0), fd.calls)
fv = [l for l in lines if l["dist"] is not None]
ok("17c 거리는 고른 모형으로: 축 x = 100 → TCP 거리 = 57.5 − x", all(near(l["dist"], max(0.0, 57.5 - l["hand"]["thumb_3d"][0]), 1e-6) for l in fv))
rf2 = m.analyze_take("syn_thumbler", "practice1210", meta, lines, None, thr_mm=10.0, push_mode="fit", depth=FakeDepth(ring(142.5)))
ok("17d 민 자리에 점이 있으면 밂 (15 mm 규칙과 같음)", rf2["pushed"] is True and near(rf2["push_mm"], 42.5) and rf2["fit"]["differs_rule15"] is False)
rf3 = m.analyze_take("syn_thumbler", "practice1210", meta, lines, None, thr_mm=10.0, push_mode="fit", depth=None)
ok("17e 깊이가 없으면 15 mm 규칙으로 돌아가고 경고를 적음", rf3["pushed"] is True and "15 mm 규칙" in rf3["fit"]["how"] and len(rf3["warn"]) == 1, rf3["warn"])
rf4 = m.analyze_take("syn_thumbler", "practice1210", meta, lines, None, thr_mm=10.0, push_mode="fit", depth=FakeDepth(ring(100.0)[:m.FIT_MIN_PTS - 1]))
ok("17f 점이 200개 안 되면 맞추지 않음", rf4["pushed"] is True and rf4["fit"]["n_pts"] == m.FIT_MIN_PTS - 1 and len(rf4["warn"]) == 1)
ok("17g 기획 글자대로 objects[].xyz로 맞추면 미는 모형 오차가 0 (가르지 못함)", rf["fit"]["xyz_err_push"] == 0.0 and rf["fit"]["xyz_err_nopush"] > 0.0, rf["fit"])
ra, rn = (m.analyze_take("syn_thumbler", "practice1210", meta, lines, None, thr_mm=10.0, push_mode=k_) for k_ in ("always", "never"))
ok("17h 늘 밂 / 늘 안 밂으로 돌릴 수 있음", ra["pushed"] is True and rn["pushed"] is False and rn["fit"]["how"] == "늘 안 밂" and rn["fit"]["differs_rule15"] is True)
m.analyze_take("syn_thumbler", "practice1210", meta, lines, None, thr_mm=10.0)        # 뒤 시험을 위해 줄 값을 15 mm 규칙 모형으로 되돌림

# 18. .db3 깊이 읽기 (지어낸 작은 파일, 읽기 전용)
import hashlib
import sqlite3
import struct


def cdr_s(s_):
    b_ = s_.encode() + b"\x00"
    return b"\x00\x01\x00\x00" + struct.pack("<I", len(b_)) + b_


def make_db3(path, frames, rot="1,0,0,0,1,0,0,0,1", tr="0,0,0", w=64, h=48):
    c_ = sqlite3.connect(path)
    c_.execute("create table topics(id integer primary key, name text, type text)")
    c_.execute("create table messages(id integer primary key, topic_id integer, timestamp integer, data blob)")
    names = ["/device_0/sensor_0/Depth_0/camera_info", "/device_0/sensor_1/Color_0/tf/ref_0", "/device_0/sensor_0/option/Depth_Units/value",
             "/device_0/sensor_0/Depth_0/image/data", "/device_0/sensor_0/Depth_0/image/metadata"]
    for i_, n_ in enumerate(names):
        c_.execute("insert into topics values(?,?,?)", (i_ + 1, n_, "x"))
    c_.execute("insert into messages(topic_id,timestamp,data) values(1,0,?)", (cdr_s(f"width={w};height={h};fx=100.0;ppx=32.0;fy=100.0;ppy=24.0;model=x;coeffs=0,0,0,0,0"),))
    c_.execute("insert into messages(topic_id,timestamp,data) values(2,0,?)", (cdr_s(f"rotation={rot};translation={tr}"),))
    c_.execute("insert into messages(topic_id,timestamp,data) values(3,0,?)", (cdr_s("0.001000"),))
    for ts_, img in frames:
        c_.execute("insert into messages(topic_id,timestamp,data) values(4,0,?)", (b"\x00\x01\x00\x00" + b"hdr" * 7 + img.astype("<u2").tobytes(),))
        c_.execute("insert into messages(topic_id,timestamp,data) values(5,0,?)", (cdr_s(f"Frame number=1;timestamp={ts_:.3f};depth_units=0.001"),))
    c_.commit()
    c_.close()


def scene(z_obj=450, with_far=True, hand=False):
    img = np.full((48, 64), 500, dtype=np.uint16)          # 작업대 z = 500
    img[20:30, 30:40] = z_obj                              # 물체: 높이 50, 화소 10×10
    if with_far:
        img[5:9, 5:9] = 440                                # 떨어진 다른 덩어리 (이어지지 않음)
    if hand:
        img[20:30, 40:50] = 400                            # 물체에 붙은 손 (손 있는 프레임에만)
    img[0, 0] = 0                                          # 깊이 없는 화소
    return img


with tempfile.TemporaryDirectory() as td:
    p_db = os.path.join(td, "a.db3")
    make_db3(p_db, [(1000.0 + 100.0 * k_, scene(hand=(k_ >= 20))) for k_ in range(30)])
    sha0 = hashlib.sha1(open(p_db, "rb").read()).hexdigest()
    ds = m.DepthSource(p_db, PLANE)
    xyz_o = [(35 - 32.0) / 100.0 * 450.0, (25 - 24.0) / 100.0 * 450.0, 450.0]
    pts = ds.points(1000.0, 2500.0, xyz_o, 150.0)
    ok("18 물체 화소만: 5장 × 100화소, 높이 모두 50", pts is not None and pts.shape == (500, 3) and np.allclose(pts[:, 2], 50.0) and ds.last == {"frames": 5, "frames_in_window": 16}, (None if pts is None else pts.shape, ds.last))
    ok("18b 평면 좌표 x = 카메라 x (화소 30~39 → −9~31.5 mm)", near(pts[:, 0].min(), (30 - 32.0) * 4.5) and near(pts[:, 0].max(), (39 - 32.0) * 4.5))
    ok("18c 작업대 화소, 깊이 없는 화소, 떨어진 덩어리는 안 들어감", not np.any(np.isclose(pts[:, 2], 60.0)) and not np.any(pts[:, 2] < m.FIT_MIN_H_MM))
    ok("18d 창 밖 프레임(손이 든 뒤)은 안 읽음: 높이 100 점 없음", not np.any(np.isclose(pts[:, 2], 100.0)))
    hp = ds.points(3000.0, 3900.0, xyz_o, 150.0)
    ok("18e (대조) 손이 든 창을 주면 붙은 덩어리가 같이 들어옴 → 그래서 쉬는 구간 창만 씀", hp is not None and np.any(np.isclose(hp[:, 2], 100.0)))
    ok("18f 반경 밖 점은 뺌", ds.points(1000.0, 2500.0, xyz_o, 20.0).shape[0] < 500)
    ok("18g 창에 프레임이 없으면 None", ds.points(9000.0, 9500.0, xyz_o, 150.0) is None)
    ok("18h 같은 창은 다시 읽지 않고 같은 값", ds.points(1000.0, 2500.0, xyz_o, 150.0) is pts)
    ok("18i 파일을 바꾸지 않음 (읽기 전용)", hashlib.sha1(open(p_db, "rb").read()).hexdigest() == sha0)
    try:
        c_ro = ds._open()
        c_ro.execute("delete from messages")
        wrote = True
    except sqlite3.OperationalError:
        wrote = False
    finally:
        c_ro.close()
    ok("18j 읽기 전용 연결이라 쓰기가 막힘", wrote is False)
    # 회전은 열 우선: 참 회전 Rz(90°) = [[0,−1,0],[1,0,0],[0,0,1]] → 파일에는 "0,1,0,-1,0,0,0,0,1", 이동 10 mm
    p_rot = os.path.join(td, "r.db3")
    make_db3(p_rot, [(1000.0, scene(with_far=False))], rot="0,1,0,-1,0,0,0,0,1", tr="0.010,0,0")
    dr = m.DepthSource(p_rot, PLANE)
    X, Y = (35 - 32.0) * 4.5, (25 - 24.0) * 4.5
    pr = dr.points(900.0, 1100.0, [-Y + 10.0, X, 450.0], 150.0)
    want_x = sorted({round(-(v_ - 24.0) * 4.5 + 10.0, 6) for v_ in range(20, 30)})
    ok("18k 깊이 → 컬러: 회전을 열 우선으로 읽고 이동(m → mm)을 더함", pr is not None and len(pr) == 100 and sorted({round(float(x_), 6) for x_ in pr[:, 0]}) == want_x, None if pr is None else sorted(set(np.round(pr[:, 0], 2))))
    p_png = os.path.join(td, "p.db3")
    try:
        import cv2
        okp, buf = cv2.imencode(".png", scene())
        c_ = sqlite3.connect(p_png)
        c_.close()
        make_db3(p_png, [])
        c_ = sqlite3.connect(p_png)
        c_.execute("insert into messages(topic_id,timestamp,data) values(4,0,?)", (b"\x00\x01\x00\x00junkjunk" + buf.tobytes(),))
        c_.execute("insert into messages(topic_id,timestamp,data) values(5,0,?)", (cdr_s("Frame number=1;timestamp=1000.000"),))
        c_.commit()
        c_.close()
        pp_ = m.DepthSource(p_png, PLANE).points(900.0, 1100.0, xyz_o, 150.0)
        ok("18l PNG로 든 깊이(compressedDepth)도 같은 값", pp_ is not None and pp_.shape == (100, 3) and np.allclose(pp_[:, 2], 50.0))
    except ImportError as e_:
        print("SKIP 18l cv2 없음:", e_)

# 19. 잡음 바닥 = 0으로 자른 TCP 거리 (수정 2회차)
ok("19 창 안 새 줄마다 TCP 값 하나, 자른 값과 부호 있는 값을 같이", len(rg["noise_tcp"]) == len(win_fresh) and all(x["dist"] == max(0.0, x["sdist"]) for x in rg["noise_tcp"]))
ok("19b 값 = 100 − x (손끝별 값 √((142.5−x)²+60²)−42.5 보다 작음)", np.allclose(sorted(x["dist"] for x in rg["noise_tcp"]), sorted(100.0 - l["hand"]["thumb_3d"][0] for l in win_fresh))
   and max(x["dist"] for x in rg["noise_tcp"]) < min(x["sd"] for x in rg["noise"]))
ok("19c 가까운 손끝 = 줄마다 보이는 손끝 가운데 작은 쪽 하나", len(rg["noise_near"]) == len(win_fresh) and all(x["sd"] <= y["sd"] + 1e-9 for x, y in zip(rg["noise_near"], rg["noise"][::2])))
gt_in = {"syn": dict(gt["syn"], contact_ms=1000.0 * (t_touch + 0.05 * 7))}       # 쥔 뒤 두 손끝이 다시 보이는 줄: TCP x = 100.07 → 모형 안
r_in = m.analyze_take("syn_thumbler", "demo20", meta, lines, gt_in, thr_mm=10.0)
ok("19d TCP가 모형 안이면 자른 값 0, 부호 있는 값은 −", len(r_in["noise_tcp"]) >= 1 and all(x["dist"] == 0.0 and x["sdist"] < 0.0 for x in r_in["noise_tcp"]), r_in["noise_tcp"])
ts_ = m.tcp_stat([0.0, 0.0, 4.0, 6.0, 30.0])
ok("19e tcp_stat: n, 중앙값, p95, 0인 줄 수", ts_["n"] == 5 and ts_["median"] == 4.0 and ts_["n_zero"] == 2 and near(ts_["p95"], 25.2), ts_)
sc = m.scatter_stat([10.0, 20.0, 30.0, 40.0, 100.0])
ok("19f scatter_stat: 치우침 30, |x| p95 88, 흩어짐 p95 |x − 30| = 60", sc["bias_median"] == 30.0 and near(sc["abs_p95"], 88.0) and near(sc["scatter_p95"], 60.0), sc)
ok("19g 문턱 식은 그대로: 자른 TCP p95 15.79 → 20, 9 → 10", m.threshold_from([15.79] * 20)[0] == 20.0 and m.threshold_from([0.0] * 19 + [9.0])[0] == 10.0)
ok("19h 가설 버림은 이 p95가 50을 넘을 때만", m.drops_hypothesis(50.01) and not m.drops_hypothesis(50.0) and not m.drops_hypothesis(15.79) and not m.drops_hypothesis(None))
ok("19i 묵은 줄 문턱 근처는 한 범위 0.25~0.45", m.PX_NEAR == (0.25, 0.45) and m.PX_NEAR[0] < m.STALE_PX < m.PX_NEAR[1])

# 20. 로봇이 못 잡는 방향 (상자만), 평가 1·2
l5 = []
t5 = rest(l5, 0.0, 3.5, xyz=(100.0, 0.0, 480.0), cls="box", grip=0.0)             # 눕힘, 긴 변 방향 = −90° (ey 쪽), 앞면 점 높이 20
for k in range(9):                                      # 턱 선이 ey 쪽(긴 변과 나란) → grip 0°와 90° 차
    x = 20.0 + 10.0 * k
    l5.append(line(len(l5), t5, hand(x, 60.0, [x - 80.0, 0.0, 470.0], z=470.0), state="접근", xyz=(100.0, 0.0, 480.0), cls="box", grip=0.0)); t5 += 0.05
m.mark_fresh(l5)
t5 -= 0.05                                              # 마지막 손 줄의 시각을 닿음·잡기 진입으로 둠
meta5 = dict(meta_b, scene="s5", f5_transitions=[{"to": "잡기", "cam_ts_ms": 1000.0 * t5}])
gt5 = {"s5": {"contact_ms": 1000.0 * t5, "status": "씀", "gap_s": 0.0, "trial": "T5", "has_lift": [1, 1], "has_grasp": [1, 1]}}
r5 = m.analyze_take("cant_box", "demo20", meta5, l5, gt5, thr_mm=10.0, pose_table={"cant_box": m.LYING})
e5 = r5["episodes"][r5["main"]]
ok("20 턱이 긴 변과 나란(차 90°)이고 긴 변 115 > 100 → 못 잡는 방향", near(abs(e5["jaw_minus_f3_deg"]), 90.0) and e5["robot_note"] == "로봇이 못 잡는 방향(긴 변 양 끝)" and m.robot_cant(r5), e5["jaw_minus_f3_deg"])
l6 = [dict(l_, objects=[dict(l_["objects"][0], grip_deg=90.0)]) for l_ in l5]
m.mark_fresh(l6)
r6 = m.analyze_take("ok_box", "demo20", dict(meta5, scene="s6"), l6, {"s6": dict(gt5["s5"], trial="T6")}, thr_mm=10.0, pose_table={"ok_box": m.LYING})
ok("20b 턱이 grip_deg와 맞으면 표시 없음", near(r6["episodes"][r6["main"]]["jaw_minus_f3_deg"], 0.0) and not m.robot_cant(r6))
l7 = [dict(l_, objects=[dict(l_["objects"][0], cls="mouse")]) for l_ in l5]
m.mark_fresh(l7)
r7 = m.analyze_take("x_mouse", "demo20", dict(meta5, scene="s7", f5_target_cls="mouse"), l7, {"s7": dict(gt5["s5"], trial="T7")}, thr_mm=10.0)
ok("20c 마우스는 차가 90°여도 표시하지 않음", near(abs(r7["episodes"][r7["main"]]["jaw_minus_f3_deg"]), 90.0) and not m.robot_cant(r7))
e1_ = m.eval_box([r5, r6, r7])
ok("20d 평가 1: 넣은 값 n 2 중앙 45°, 못 잡는 방향 판을 빼면 n 1 중앙 0°", e1_["all"]["n"] == 2 and near(e1_["all"]["abs_median_deg"], 45.0) and e1_["without_cant"]["n"] == 1
   and near(e1_["without_cant"]["abs_median_deg"], 0.0), e1_)
e2a_, e2c_ = m.eval_lift([r5, r6, r7], "arrive_s"), m.eval_lift([r5, r6, r7], "cross_s")
ok("20e 평가 2: ④ 도착 − 닿음, ② 50 mm 통과 − 닿음을 따로 냄 (통과가 더 이름)", e2a_["with_tumbler"]["n"] == 3 and e2c_["with_tumbler"]["n"] == 3
   and e2c_["with_tumbler"]["median_s"] < e2a_["with_tumbler"]["median_s"] <= 0.0, (e2a_["with_tumbler"], e2c_["with_tumbler"]))
ok("20f 텀블러 판을 뺀 값도 같이", m.eval_lift([rg, r5], "cross_s")["with_tumbler"]["takes"] == 2 and m.eval_lift([rg, r5], "cross_s")["without_tumbler"]["takes"] == 1)

# 21. 한 번에 돌리기: 문턱이 50 mm 이상이면 ④ 정의 안 됨
loaded = [("cant_box", "demo20", "", meta5, l5, None), ("ok_box", "demo20", "", dict(meta5, scene="s6"), l6, None)]
gt_all = {"s5": gt5["s5"], "s6": dict(gt5["s5"], trial="T6")}
old_table = dict(m.POSE_TABLE)
m.POSE_TABLE.update({"cant_box": m.LYING, "ok_box": m.LYING})
res_, thr_, thr_rule_, p95_ = m.run_once(loaded, gt_all, "rule15")
b_ = m.brief(res_, thr_, thr_rule_, p95_)
tcp_ = [x["dist"] for t_ in res_ for x in t_["noise_tcp"]]
ok("21 문턱은 0으로 자른 TCP 거리의 p95로 냄", near(p95_, float(np.percentile(tcp_, 95))) and thr_ == thr_rule_ == m.threshold_from(tcp_)[0] and b_["tcp"]["n"] == len(tcp_) > 0, (p95_, thr_))
ok("21b 문턱 < 50이면 ④ 정의됨, 평가 2 값이 있음", b_["s4_defined"] is True and b_["eval2_arrive"] is not None and b_["n_arrive"] is not None)
b60 = m.brief(*m.run_once(loaded, gt_all, "rule15", thr_mm=60.0))
ok("21c 문턱 ≥ 50이면 ④ 정의 안 됨: 평가 2는 비우고 ② 50 mm 통과 − 닿음만 참고로 남김", b60["s4_defined"] is False and b60["eval2_arrive"] is None and b60["n_arrive"] is None
   and b60["ref_cross_minus_gt"]["with_tumbler"]["n"] == 2, b60["ref_cross_minus_gt"])
bn = m.brief(*m.run_once(loaded, gt_all, "never"))
ok("21d 미는 방식을 바꾸면 민 판 수가 바뀜 (민감도 표)", sum(1 for v_ in b_["pushed"].values() if v_) == 2 and sum(1 for v_ in bn["pushed"].values() if v_) == 0)
m.POSE_TABLE.clear()
m.POSE_TABLE.update(old_table)
ok("21e 기준 문서 sha", m.PLAN_SHA1 == "c8d352c1b3")

print(f"모두 통과 ({N}개)")

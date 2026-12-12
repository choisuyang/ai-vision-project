#!/usr/bin/env python3
"""f45.py 감싸 쥐기 규칙 시험 (만든 깊이·손 점, 카메라·녹화 없음).

쓰기: python3 test_f45_wrap.py <f45.py가 있는 폴더>
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "."))
import f45  # noqa: E402

K = (600.0, 600.0, 320.0, 240.0)
BOX = [280.0, 180.0, 360.0, 300.0]   # 물체 박스 (폭 80px → 64 mm, 깊이 480 mm)
OBJ_Z = 480.0
DT = 1.0 / 30.0
PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS {name}")
    else:
        FAIL += 1
        print(f"FAIL {name} {detail}")


def depth_img():
    d = np.full((480, 640), 600.0, dtype=np.float32)   # 작업대
    d[160:320, 270:460] = OBJ_Z                        # 물체와 손이 있는 곳
    return d


def hand(tips_in, thumb_xy):
    """21점. tips_in = 박스 안에 둘 손끝 번호들. 나머지 손끝은 박스 오른쪽 밖(같은 깊이)."""
    pts = [(430.0, 240.0)] * 21
    slots_in = {8: (300.0, 200.0), 12: (300.0, 225.0), 16: (300.0, 250.0), 20: (300.0, 275.0)}
    slots_out = {8: (400.0, 200.0), 12: (400.0, 225.0), 16: (400.0, 250.0), 20: (400.0, 275.0)}
    for i in (8, 12, 16, 20):
        pts[i] = slots_in[i] if i in tips_in else slots_out[i]
    pts[4] = thumb_xy
    return pts


def run(script, seconds=4.0, plane=None, depth_fn=None):
    """script(t_hand, k) → (손 21점 또는 None). 손은 1초부터 나온다. 돌려주는 것: 상태 기계."""
    sm = f45.F5StateMachine(mode="E2", target_cls="tumbler")
    d0 = depth_img()
    obj = {"cls": "tumbler", "conf": 0.9, "box": list(BOX), "z_mm": OBJ_Z, "xyz": [0.0, 0.0, OBJ_Z]}
    lms, k = None, 0
    for n in range(int(seconds / DT)):
        t = n * DT
        new = (n % 2 == 0)
        if new:
            if t >= 1.0:
                lms = script(t - 1.0, k)
                k += 1
            else:
                lms = None
        d = depth_fn(d0, t - 1.0) if depth_fn else d0
        sm.step([dict(obj)], lms, d, K, plane, t * 1000.0, is_new_hand=bool(new and lms is not None), frame_idx=n)
    return sm


def grasp_t(sm):
    return [(tr["t_s"], tr["why"]) for tr in sm.transitions if tr["to"] == "잡기"]


def jitter_in(k):      # 엄지가 박스 안에서 튐: 엄지-검지 32 ↔ 72 mm
    return (340.0, 200.0) if k % 2 == 0 else (300.0, 290.0)


def jitter_out(k):     # 엄지가 박스 밖에서 튐
    return (400.0, 170.0) if k % 2 == 0 else (440.0, 300.0)


has_wrap = hasattr(f45, "WRAP_TIPS")
print(f"f45.py {f45.__file__} 감싸 쥐기 규칙 {'있음' if has_wrap else '없음 (고치기 전)'}")

# 1. 손끝 다섯이 닿고 엄지가 튐 → 감싸 쥠으로 잡기
sm = run(lambda t, k: hand((8, 12, 16, 20), jitter_in(k)))
g = grasp_t(sm)
check("기준(쉴 때)이 잡힘", sm.ref is not None)
if has_wrap:
    check("1 손끝 5개 닿음 + 엄지 튐 → 잡기", len(g) == 1 and "감싸" in g[0][1], str(g))
    check("1 잡기 시각이 닿은 뒤 0.5~0.9초", len(g) == 1 and 1.5 - 1e-6 <= g[0][0] <= 1.9, str(g))
else:
    check("1 (고치기 전) 손끝 5개 닿음 + 엄지 튐 → 잡기 없음", len(g) == 0, str(g))

# 2. 손끝 넷(엄지는 박스 밖에서 튐) → 잡기
sm = run(lambda t, k: hand((8, 12, 16, 20), jitter_out(k)))
g = grasp_t(sm)
if has_wrap:
    check("2 손끝 4개 닿음 → 잡기", len(g) == 1 and "감싸" in g[0][1], str(g))

# 3. 손끝 셋만 닿음 → 접촉에 머묾
sm = run(lambda t, k: hand((8, 12, 16), jitter_out(k)))
check("3 손끝 3개만 닿음 → 잡기 없음", len(grasp_t(sm)) == 0 and sm.state == "접촉", f"{grasp_t(sm)} {sm.state}")

# 4. 넷이 닿다가 0.4초마다 셋으로 떨어짐 → 0.5초를 못 채워 잡기 없음
sm = run(lambda t, k: hand((8, 12, 16, 20) if (k % 6) != 5 else (8, 12, 16), jitter_out(k)))
check("4 0.4초마다 끊김 → 잡기 없음", len(grasp_t(sm)) == 0, str(grasp_t(sm)))

# 5. 넷이 0.3초만 닿고 손이 빠짐 → 잡기 없음
sm = run(lambda t, k: hand((8, 12, 16, 20) if t < 0.3 else (), jitter_out(k)))
check("5 0.3초만 닿음 → 잡기 없음", len(grasp_t(sm)) == 0, str(grasp_t(sm)))

# 6. 손이 0.3초 닿았다가 안 잡히고(손 결과 없음) 다시 0.3초 닿음 → 이어 세지 않음
sm = run(lambda t, k: (hand((8, 12, 16, 20), jitter_out(k)) if (t < 0.3 or 0.7 <= t < 1.0) else (None if t < 0.7 else hand((), jitter_out(k)))))
check("6 손이 끊긴 뒤 다시 → 시간을 이어 세지 않음", len(grasp_t(sm)) == 0, str(grasp_t(sm)))

# 7. 옛 규칙 그대로: 검지 하나만 닿고 엄지-검지가 멈춤(48 mm) → 엄지-검지 까닭으로 잡기
sm = run(lambda t, k: hand((8,), (300.0, 260.0)))
g = grasp_t(sm)
check("7 엄지-검지 멈춤 → 잡기 (옛 규칙)", len(g) == 1 and "감싸" not in g[0][1], str(g))

# 8. 손끝 다섯이 박스 안이지만 깊이가 닿음 범위 밖(물체보다 20 cm 앞) → 잡기 없음
def far_run():
    sm = f45.F5StateMachine(mode="E2", target_cls="tumbler")
    d = depth_img()
    obj = {"cls": "tumbler", "conf": 0.9, "box": list(BOX), "z_mm": OBJ_Z, "xyz": [0.0, 0.0, OBJ_Z]}
    lms, k = None, 0
    for n in range(int(4.0 / DT)):
        t = n * DT
        new = (n % 2 == 0)
        dd = d
        if t >= 1.0:
            dd = d.copy()
            dd[160:320, 270:460] = OBJ_Z - 200.0
            if new:
                lms = hand((8, 12, 16, 20), jitter_in(k))
                k += 1
        sm.step([dict(obj)], lms, dd, K, None, t * 1000.0, is_new_hand=bool(new and lms is not None), frame_idx=n)
    return sm


sm = far_run()
check("8 박스 안이지만 깊이가 20 cm 앞 → 잡기 없음", len(grasp_t(sm)) == 0, f"{grasp_t(sm)} {sm.state}")

# 9. 감싸 쥠으로 잡기가 설 때 손목 높이 기준은 접촉 때 값 그대로 (쥐는 동안 손목이 20 mm 내려가도 새로 잡지 않음)
PLANE = {"n": [0.0, 0.0, -1.0], "d": 600.0, "inlier_ratio": 0.9}   # 높이 = 600 − z


def wrist_down(d0, t):
    if t < 0.25:
        return d0
    d = d0.copy()
    d[230:251, 420:441] = OBJ_Z + 20.0   # 손목만 20 mm 내려감 (높이 120 → 100)
    return d


if has_wrap:
    sm = run(lambda t, k: hand((8, 12, 16, 20), jitter_out(k)), plane=PLANE, depth_fn=wrist_down)
    g = grasp_t(sm)
    check("9 감싸 쥠 잡기 뒤 손목 기준 = 접촉 때 높이(120 mm)", len(g) == 1 and abs(sm.grasp_wrist_h - 120.0) < 1.0,
          f"{g} 기준 {sm.grasp_wrist_h}")
    check("9 손목이 20 mm 내려갔을 뿐이라 들기 없음", not any(tr["to"] == "들기" for tr in sm.transitions))

# 10. 손목 기준 잡는 곳이 하나: 감싸 쥠만이면 있는 기준을 두고, 엄지-검지면 새로 잡고, 기준이 없으면 잡는다
if hasattr(f45.F5StateMachine, "_set_grasp_wrist"):
    sm = f45.F5StateMachine(mode="E2")
    sm.grasp_wrist_h = 120.0
    sm._set_grasp_wrist(100.0, False)
    check("10 감싸 쥠만: 있는 기준(120) 유지", sm.grasp_wrist_h == 120.0, str(sm.grasp_wrist_h))
    sm._set_grasp_wrist(100.0, True)
    check("10 엄지-검지: 새로 잡음(100)", sm.grasp_wrist_h == 100.0, str(sm.grasp_wrist_h))
    sm.grasp_wrist_h = float("nan")
    sm._set_grasp_wrist(90.0, False)
    check("10 기준이 없으면 감싸 쥠이어도 잡음(90)", sm.grasp_wrist_h == 90.0, str(sm.grasp_wrist_h))
    sm._set_grasp_wrist(float("nan"), True)
    check("10 손목 높이를 못 재면 그대로", sm.grasp_wrist_h == 90.0, str(sm.grasp_wrist_h))

    # 11. 상태가 바뀌면 감싸 쥠 시간을 지운다. 잡기 → 접촉(손 벌어짐)으로 내려간 뒤 곧바로 잡기로 되돌아가지 않는다
    sm = run(lambda t, k: hand((8, 12, 16, 20), (440.0, 300.0)), seconds=5.0)   # 엄지가 멀리(137 mm > 폭 × 1.5)
    g = [x[0] for x in grasp_t(sm)]
    back = [tr["t_s"] for tr in sm.transitions if tr["from"] == "잡기" and tr["to"] == "접촉"]
    gaps = [round(b - a, 2) for a, b in zip(g, g[1:])]
    check("11 잡기 → 접촉(손 벌어짐)이 생김", len(back) >= 1, f"{g} {back}")
    check("11 다시 잡기까지 0.5초를 새로 채움 (접촉에서 0.45초 이상 머묾)",
          len(g) >= 2 and all(g2 - b0 >= 0.45 for b0, g2 in zip(back, g[1:])), f"잡기 {g} 접촉 {back} 간격 {gaps}")
    sm2 = f45.F5StateMachine(mode="E2")
    sm2.wrap_since = 1.0
    sm2._enter("접촉", 2.0, 2000.0, 1, "시험")
    check("11 없음 → 접촉(첫 접촉)에서는 이어 셈", sm2.wrap_since == 1.0)
    sm2._enter("잡기", 3.0, 3000.0, 2, "시험")
    check("11 잡기로 바뀌면 지움", sm2.wrap_since is None)
    sm2.wrap_since = 3.5
    sm2._enter("접촉", 4.0, 4000.0, 3, "시험")
    check("11 잡기 → 접촉에서도 지움", sm2.wrap_since is None)

print(f"{PASS} PASS, {FAIL} FAIL")
sys.exit(1 if FAIL else 0)

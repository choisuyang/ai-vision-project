# -*- coding: utf-8 -*-
"""pregrasp_targets.py · pregrasp_mujoco.py 시험 (PC, 녹화 없이 돈다. 만든 값만 쓴다).

실행: python -X utf8 test_pregrasp_mujoco.py [--targets <폴더>/targets.json]
      --targets를 주면 실제 목표점 파일의 모양도 확인한다 (판 15, 문턱 20 등).
"""
import argparse
import io
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pregrasp_mvp1 as mvp  # noqa: E402
import pregrasp_targets as pt  # noqa: E402
import pregrasp_mujoco as pm  # noqa: E402

N = {"pass": 0, "fail": 0}


def check(name, ok, detail=""):
    N["pass" if ok else "fail"] += 1
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or not detail else f"  [{detail}]"))


def near(a, b, tol):
    return abs(a - b) <= tol


# ---------- 만든 모형과 목표점 ----------
def box_model(c=(100.0, 50.0), grip=90.0, ha=57.5, hb=20.0, h=95.0):
    ax = math.radians(grip - 90.0)
    u = np.array([math.cos(ax), math.sin(ax)])
    return {"kind": "box", "cls": "box", "c": np.asarray(c, dtype=np.float64), "foot": np.asarray(c, dtype=np.float64) - 30.0 * np.array([0.0, 1.0]),
            "u": u, "w": np.array([-u[1], u[0]]), "ha": ha, "hb": hb, "h": h, "push_mm": 30.0, "pushed": True, "grip_deg": grip}


def cyl_model(c=(0.0, 0.0), r=42.5, h=160.0, push=42.5):
    return {"kind": "cyl", "cls": "tumbler", "c": np.asarray(c, dtype=np.float64), "foot": np.asarray(c, dtype=np.float64) - push * np.array([0.0, 1.0]),
            "r": r, "h": h, "push_mm": push, "pushed": True, "grip_deg": None}


def cyl_front_points(c, r, h, n=4000, seed=0):
    """원기둥 앞쪽 옆면(−y 쪽 반)과 윗면 점."""
    g = np.random.default_rng(seed)
    th = g.uniform(math.pi, 2.0 * math.pi, n)
    side = np.column_stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th), g.uniform(12.0, h, n)])
    rr, t2 = r * np.sqrt(g.uniform(0, 1, n // 2)), g.uniform(0, 2 * math.pi, n // 2)
    top = np.column_stack([c[0] + rr * np.cos(t2), c[1] + rr * np.sin(t2), np.full(n // 2, h)])
    return np.vstack([side, top])


SHAPES = {"상자 옆세움": ("box", "옆세움", 57.5, 20.0, 95.0, 40.0), "상자 눕힘": ("box", "눕힘", 57.5, 47.5, 40.0, 95.0), "마우스": ("mouse", None, 60.0, 39.5, 78.5, 79.0)}


def tg_of(kind="상자 옆세움", ap_cls="옆", az_deg=10.0, grip=90.0, c=(100.0, 50.0)):
    """만든 목표점 한 판. 손 3점 자세는 +x로 뻗은 손가락, 턱은 y."""
    if kind == "텀블러":
        m = {"kind": "cyl", "c": list(c), "h": 160.0, "r": 42.5, "close": 85.0, "ready_open": 100.0, "grip_deg": None}
        cls, pose, ext = "tumbler", None, 42.5
    else:
        cls, pose, ha, hb, h, close = SHAPES[kind]
        ax = math.radians(grip - 90.0)
        m = {"kind": "box", "c": list(c), "h": h, "ha": ha, "hb": hb, "close": close, "ready_open": min(close + 20.0, 100.0), "grip_deg": grip,
             "yaw_deg": grip - 90.0, "u": [math.cos(ax), math.sin(ax)], "w": [-math.sin(ax), math.cos(ax)]}
        ext = ha
    z = m["h"] / 2.0
    az = math.radians(az_deg)
    vec = [0.0, 0.0, -1.0] if ap_cls == "위" else [math.cos(az), math.sin(az), 0.0]
    return {"take": "syn", "trial": "S", "cls": cls, "pose": pose, "thr_mm": 20.0, "status": "목표점 있음", "robot_cant_mvp1": False, "model": m,
            "p2": {"tcp": [c[0] - ext - 50.0, c[1], z]}, "p4": {"tcp": [c[0] - ext - 20.0, c[1], z]},
            "frame": {"x": [0.0, 0.0, -1.0], "y": [0.0, 1.0, 0.0], "a": [1.0, 0.0, 0.0]},
            "approach": {"vec": vec, "cls": ap_cls, "src": "만든 값", "alpha_deg": 90.0 if ap_cls == "위" else 0.0}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets")
    a = ap.parse_args()
    g = np.random.default_rng(1)

    # ===== pregrasp_targets =====
    for name, m in (("상자", box_model(grip=70.0)), ("원기둥", cyl_model())):
        P = np.column_stack([g.uniform(-150, 250, 400), g.uniform(-150, 250, 400), g.uniform(-20, 220, 400)])
        ref = np.array([mvp.signed_dist(p, m) for p in P])
        check(f"01 signed_dist_vec가 mvp.signed_dist와 같다 ({name}, 점 400개)", np.allclose(pt.signed_dist_vec(P, m), ref, atol=1e-9), f"{np.abs(pt.signed_dist_vec(P, m) - ref).max()}")
        check(f"02 signed_dist_vec에 중심을 따로 주면 그 중심으로 잰다 ({name})",
              np.allclose(pt.signed_dist_vec(P, m, m["c"] + 7.0), np.array([mvp.signed_dist(p, {**m, "c": m["c"] + 7.0}) for p in P]), atol=1e-9))
    pts = np.array([[0, 0, 100.0], [0, 0, 135.0], [0, 0, 135.1], [0, 0, 300.0]])
    kept, cut = pt.cap_points(pts, 95.0)
    check("03 높이 상한: 모형 높이 + 40 mm까지 남긴다 (경계 포함)", len(kept) == 2 and cut == 2 and kept[:, 2].max() == 135.0)
    check("04 높이 상한 값은 40 mm", pt.CAP_ADD_MM == 40.0)
    pts = np.column_stack([np.zeros(10000), np.zeros(10000), np.linspace(11, 160, 10000)])
    sp = pt.side_points(pts, 160.0)
    check("05 옆면 점: 높이 ≤ 모형 높이 − 15 mm만", sp[:, 2].max() <= 145.0 + 1e-9)
    check("06 옆면 점은 3000개까지 고르게 솎는다", len(sp) == 3000 and near(sp[:, 2].min(), 11.0, 0.1) and near(sp[:, 2].max(), 145.0, 0.1))
    # 풀기: 참 중심이 앞면 점 + t·시선에 있을 때 t를 되찾는다
    for t_true in (0.0, 18.0, 42.5):
        m = cyl_model()
        c_true = m["foot"] + t_true * pt.ray_dir(m)
        sp = pt.side_points(cyl_front_points(c_true, 42.5, 160.0), 160.0)
        t, e, e_push, e_no = pt.solve_on_ray(m, sp)
        check(f"07 원기둥 옆면 점으로 중심을 되찾는다 (참 t {t_true})", near(t, t_true, 0.5) and e < 0.5, f"t {t} err {e}")
    m = box_model(grip=90.0)                                   # 긴 변 = x, 시선 = +y, 앞면은 y = c − hb
    c_true = m["foot"] + 12.0 * pt.ray_dir(m)
    xs, zs = g.uniform(-57.5, 57.5, 3000), g.uniform(12, 80, 3000)
    sp = np.column_stack([c_true[0] + xs, np.full(3000, c_true[1] - 20.0), zs])
    t, e, _, _ = pt.solve_on_ray(m, sp)
    check("08 상자 앞 옆면 점으로 중심을 되찾는다 (참 t 12)", near(t, 12.0, 0.5) and e < 0.5, f"t {t} err {e}")
    check("09 푸는 범위는 −20 ~ 다 민 양 + 20 mm", pt.SIDE_PAD_MM == 20.0 and pt.solve_on_ray(m, sp + np.array([0, 500.0, 0]))[0] == m["push_mm"] + 20.0)
    # choose 끼우기
    mp = cyl_model()
    mn = {**mp, "c": mp["foot"].copy(), "push_mm": 0.0, "pushed": False}
    c_true = mp["foot"] + 20.0 * pt.ray_dir(mp)
    cloud = cyl_front_points(c_true, 42.5, 160.0)
    junk = np.column_stack([np.full(300, c_true[0]), np.full(300, c_true[1]), np.full(300, 230.0)])        # 모형 위 70 mm (손 같은 것)
    m0, i0 = pt._ORIG_CHOOSE(mp, mn, np.vstack([cloud, junk]))
    m1, i1 = pt.make_choose(True, False)(mp, mn, np.vstack([cloud, junk]))
    check("10 높이 상한만: 뺀 점 수를 적고 민다/안 민다는 원래 함수로 고른다", i1["n_cut_cap"] == 300 and i1["n_in"] == len(cloud) + 300 and i1["chosen"] in ("밂", "안 밂") and "side_t_mm" not in i1)
    m2, i2 = pt.make_choose(True, True)(mp, mn, np.vstack([cloud, junk]))
    check("11 높이 상한 + 옆면 점: 중심이 시선 선 위 참 자리로 간다", near(i2["side_t_mm"], 20.0, 0.5) and np.allclose(m2["c"], c_true, atol=0.6), f"{i2}")
    check("12 옆면 점으로 푼 모형은 다른 값을 바꾸지 않는다 (반지름, 높이, 앞면 점)", m2["r"] == mp["r"] and m2["h"] == mp["h"] and np.allclose(m2["foot"], mp["foot"]))
    check("13 원래 모형(dict)은 건드리지 않는다", np.allclose(mp["c"], cyl_model()["c"]) and mp["push_mm"] == 42.5)
    top_only = np.column_stack([g.uniform(-30, 30, 500), g.uniform(-30, 30, 500), np.full(500, 160.0)])
    m3, i3 = pt.make_choose(True, True)(mp, mn, top_only)
    check("14 옆면 점이 200개 안 되면 풀지 않고 민다/안 민다 자리를 쓴다 (적어 둠)", "side_t_mm" not in i3 and "side_note" in i3 and i3["n_side"] == 0 and (m3 is mp or m3 is mn))
    hi = np.column_stack([np.zeros(400), np.zeros(400), np.full(400, 260.0)])
    m4, i4 = pt.make_choose(True, False)(mp, mn, np.vstack([hi, cloud[:100]]))
    check("15 상한을 걸어 점이 200개 아래로 줄면 상한을 걸지 않는다 (적어 둠)", "cap_note" in i4 and i4["n_cut_cap"] == 400)
    try:
        pt.run_variant([("x", "demo20", None, None, None, None)], None, True, True)
    except Exception:
        pass
    check("16 run_variant는 끝나면(오류가 나도) mvp.choose_push를 되돌린다", mvp.choose_push is pt._ORIG_CHOOSE)
    check("17 세 방식의 차례: r2 그대로 → 높이 상한만 → 높이 상한 + 옆면 점", [(k, c, s) for k, _, c, s in pt.VARIANTS] == [("r2", False, False), ("cap", True, False), ("side", True, True)])
    # 손 3점 자세
    y, av, x = pt.hand_frame([0, -40, 100], [0, 40, 110], [-150, 10, 60])
    R = np.column_stack([x, y, av])
    check("18 손 3점 자세: 서로 직각인 단위 벡터, 오른손 좌표", np.allclose(R.T @ R, np.eye(3), atol=1e-9) and near(np.linalg.det(R), 1.0, 1e-9))
    check("19 손 3점 자세: 닫는 축 = 엄지→검지, 손가락 축 = 손목→TCP 쪽", y[1] > 0.9 and av[0] > 0.9)
    check("20 손 3점 자세: 엄지와 검지가 같은 점이면 None", pt.hand_frame([0, 0, 0], [0, 0, 0], [1, 1, 1]) is None)
    check("21 손 3점 자세: 손목이 엄지–검지 선 위에 있으면 None", pt.hand_frame([0, -40, 0], [0, 40, 0], [0, 100, 0]) is None)
    # 다가오는 방향
    r_ = pt.approach_of("도착 문턱", [0, 0, 100], [30, 0, 100], [0, 0, 0], [0, 50, 0], [30, 0, 100], [200, 0, 50])
    check("22 다가오는 방향: 손목 이동이 20 mm 넘으면 그것을 쓴다 (옆)", r_["src"].startswith("손목 이동") and r_["cls"] == "옆" and near(r_["azimuth_deg"], 0.0, 0.1))
    r_ = pt.approach_of("도착 문턱", [0, 0, 100], [5, 0, 100], [0, 0, 80], [0, 0, 40], [5, 0, 100], [200, 0, 50])
    check("23 다가오는 방향: 손목 이동이 작으면 TCP 이동 (위, α 90°)", r_["src"].startswith("TCP 이동") and r_["cls"] == "위" and near(r_["alpha_deg"], 90.0, 0.1))
    r_ = pt.approach_of("F5 잡기 진입 직전", [0, 0, 100], [80, 0, 100], [0, 0, 80], [0, 0, 75], [80, 0, 100], [200, 0, 100])
    check("24 다가오는 방향: 도착 줄 기준이 아니고 TCP도 안 움직였으면 손목 → 물체 가운데", r_["src"].startswith("도착 줄 손목") and near(r_["azimuth_deg"], 0.0, 0.1))
    check("25 다가오는 방향: 아무것도 없으면 None", pt.approach_of(None, None, None, [0, 0, 0], [0, 0, 1], None, [0, 0, 0]) is None)
    hi_ = pt.approach_of("도착 문턱", [0, 0, 100], [30, 0, 68], [0, 0, 0], [0, 0, 0], None, [0, 0, 0])
    lo_ = pt.approach_of("도착 문턱", [0, 0, 100], [30, 0, 72], [0, 0, 0], [0, 0, 0], None, [0, 0, 0])
    check("26 위/옆 경계는 α 45° (46.8°는 위, 43.0°는 옆)", hi_["cls"] == "위" and lo_["cls"] == "옆" and near(hi_["alpha_deg"], 46.8, 0.1) and near(lo_["alpha_deg"], 43.0, 0.1))
    bm = box_model(grip=90.0)
    check("27 턱 방향 물체 폭: 긴 변 쪽 115, 짧은 변 쪽 40, 원기둥 85", near(pt.span_on_axis(bm, [1, 0, 0]), 115.0, 1e-9) and near(pt.span_on_axis(bm, [0, 1, 0]), 40.0, 1e-9)
          and near(pt.span_on_axis(cyl_model(), [0.6, 0.8, 0]), 85.0, 1e-9))
    check("28 재생 문턱 20 mm, 바탕 코드 sha 표기", pt.REPLAY_THR_MM == 20.0 and pt.BASE_SHA1 == "6bc87ac2ad" and pt.PLAN_SHA1 == "551b2bbb50")

    # ===== pregrasp_mujoco =====
    R = pm.frame_matrix({"x": [0, 0, -1.02], "y": [0.05, 1, 0], "a": [1, 0, 0]})
    check("29 frame_matrix: 조금 틀어진 입력도 직각·오른손으로 맞춘다", np.allclose(R.T @ R, np.eye(3), atol=1e-9) and near(np.linalg.det(R), 1.0, 1e-9))
    check("30 quat_of: 단위 행렬 → (1, 0, 0, 0)", np.allclose(pm.quat_of(np.eye(3)), [1, 0, 0, 0]))
    Rj = np.column_stack([[0, 0, -1.0], [0, 1.0, 0], [1.0, 0, 0]])           # 턱 방위 90°
    check("31 jaw_turn_deg: 턱 90°, grip_deg 60° → −30° (작은 쪽)", near(pm.jaw_turn_deg(Rj, 60.0), -30.0, 1e-9) and near(abs(pm.jaw_turn_deg(Rj, 0.0)), 90.0, 1e-9))
    tg = tg_of("상자 옆세움", grip=60.0)
    p = pm.plan_of(tg, "grip_deg")
    az = math.degrees(math.atan2(p["R"][1, 1], p["R"][0, 1]))
    check("32 grip_deg 방식: 돌린 뒤 턱 방위가 grip_deg (180° 접어서)", near(pm.ang_diff180(az, 60.0), 0.0, 1e-6), f"{az}")
    p0 = pm.plan_of(tg, "hand")
    c3 = p0["c3"]
    check("33 grip_deg 방식: 목표점과 물체 가운데의 거리·높이는 그대로", near(np.linalg.norm(p["p4"] - c3), np.linalg.norm(p0["p4"] - c3), 1e-9) and near(p["p4"][2], p0["p4"][2], 1e-9))
    check("34 grip_deg 방식: 텀블러는 돌리지 않는다", pm.plan_of(tg_of("텀블러"), "grip_deg")["turn_deg"] == 0.0)
    check("35 hand 방식: 넣는 깊이 = 도착 자리에서 물체 가운데까지 (손가락 축)", near(p0["insert_mm"], 77.5, 1e-6))
    tg_far = tg_of("상자 옆세움")
    tg_far["p4"]["tcp"][0] += 300.0
    check("36 넣는 깊이는 0~100 mm로 자른다", pm.plan_of(tg_far, "hand")["insert_mm"] == 0.0 and pm.plan_of({**tg, "p4": {"tcp": [-200.0, 50.0, 47.5]}}, "hand")["insert_mm"] == 100.0)
    check("37 준비 벌림 = min(닫는 폭 + 20, 100)", pm.plan_of(tg_of("상자 옆세움"), "rule")["open_mm"] == 60.0 and pm.plan_of(tg_of("상자 눕힘"), "rule")["open_mm"] == 100.0
          and pm.plan_of(tg_of("마우스"), "rule")["open_mm"] == 99.0 and pm.plan_of(tg_of("텀블러"), "rule")["open_mm"] == 100.0)
    p = pm.plan_of(tg_of("상자 눕힘", "위", grip=30.0), "rule")
    check("38 rule 위: 손가락 축이 곧게 아래, 턱 = grip_deg", np.allclose(p["R"][:, 2], [0, 0, -1]) and np.allclose(p["R"][:, 1], [math.cos(math.radians(30)), math.sin(math.radians(30)), 0]))
    check("39 rule 위: ② 윗면 위 50 mm, ④ 윗면 위 20 mm, 넣기는 높이 반(최소 13 mm)까지", near(p["p2"][2], 90.0, 1e-9) and near(p["p4"][2], 60.0, 1e-9) and near(p["p5"][2], 20.0, 1e-9))
    p = pm.plan_of(tg_of("상자 옆세움", "옆", az_deg=160.0, grip=90.0), "rule")
    check("40 rule 옆 상자: 긴 변 방향(±) 가운데 사람이 온 쪽, 턱은 그에 직각 = grip_deg", np.allclose(p["R"][:, 2], [-1, 0, 0]) and near(abs(p["R"][1, 1]), 1.0, 1e-9) and near(p["turn_deg"], 20.0, 1e-6))
    check("41 rule 옆 상자: ④는 겉면에서 20 mm, ②는 50 mm, TCP 높이 = 모형 높이의 반", near(p["p4"][0] - 100.0, 77.5, 1e-9) and near(p["p2"][0] - 100.0, 107.5, 1e-9) and near(p["p4"][2], 47.5, 1e-9))
    p = pm.plan_of(tg_of("텀블러", "옆", az_deg=35.0), "rule")
    check("42 rule 옆 텀블러: 사람이 온 방위 그대로", np.allclose(p["R"][:, 2], [math.cos(math.radians(35)), math.sin(math.radians(35)), 0]) and near(p["insert_mm"], 62.5, 1e-9))
    for mode in pm.MODES:
        Rm = pm.plan_of(tg_of("마우스", "옆", az_deg=200.0, grip=45.0), mode)["R"]
        check(f"43 계획의 자세 행렬은 직각·오른손 ({mode})", np.allclose(Rm.T @ Rm, np.eye(3), atol=1e-9) and near(np.linalg.det(Rm), 1.0, 1e-9))
    no_ap = tg_of("텀블러")
    no_ap["approach"] = None
    check("44 다가오는 방향이 없으면 rule은 재생하지 않고 이유를 적는다", pm.replay(no_ap, "rule")["ran"] is False and "방향" in pm.replay(no_ap, "rule")["reason"])
    check("45 목표점이 없는 판은 재생하지 않고 상태를 이유로 적는다", pm.replay({"take": "x", "trial": "X", "cls": "box", "status": "도착 없음"}, "hand")["reason"] == "도착 없음")
    check("46 턱 방향 물체 폭 (재생 쪽 함수도 같은 값)", near(pm.span_on_jaw(tg_of("상자 옆세움")["model"], [1, 0, 0]), 115.0, 1e-9))
    # 장면
    tg = tg_of("상자 옆세움")
    plan = pm.plan_of(tg, "rule")
    sim = pm.Sim("box", tg["model"], plan)
    check("47 장면: 시작 벌림 = 준비 벌림, 최대 벌림 100 mm", near(sim.open_now_mm(), 60.0, 1e-6) and near(2000.0 * sim.model.joint("jl").range[1], 100.0, 1e-6))
    check("48 장면: 물체가 작업대 위 모형 자리에 선다", np.allclose(sim.obj0 * 1000.0, [100.0, 50.0, 47.5], atol=1e-6))
    check("49 장면: TCP(밑판 원점)가 시작 자리 = ② 자리에서 손가락 축 뒤로 100 mm", np.allclose(sim.data.xpos[sim.base_body] * 1000.0, plan["p2"] - 100.0 * plan["R"][:, 2], atol=1e-6))
    f = sim.forces()
    check("50 장면: 시작할 때 그리퍼가 물체·작업대와 겹치지 않는다", f["obj"] == 0.0 and f["table"] == 0.0)
    for _ in range(300):
        sim.step()
    check("51 장면: 0.3초 뒤에도 물체가 제자리 (0.5 mm 안)", sim.obj_state()["shift_mm"] < 0.5 and abs(sim.obj_state()["rise_mm"]) < 0.5)
    check("52 장면: 가만히 둔 밑판이 처지지 않는다 (0.5 mm 안, 중력 보상)", np.allclose(sim.data.xpos[sim.base_body], sim.data.mocap_pos[0], atol=5e-4))
    # 재생: 로봇 규칙으로 가운데를 겨누면 잡힌다 (양성 대조)
    for kind, cls_ap in (("상자 옆세움", "옆"), ("상자 눕힘", "옆"), ("마우스", "옆"), ("텀블러", "옆"), ("마우스", "위"), ("텀블러", "위"), ("상자 옆세움", "위")):
        r_ = pm.replay(tg_of(kind, cls_ap), "rule")
        check(f"53 rule, 어긋남 0: {kind} {cls_ap} → 닿음·잡음·들림", r_["touch"] and r_["grasp"] and r_["lift"] and r_["reason"] == "", f"{r_.get('reason')} rise {r_.get('rise_mm')}")
    r_ = pm.replay(tg_of("상자 옆세움", "옆"), "rule")
    check("54 힘 한계: 누르는 힘이 한쪽 15 N을 넘지 않는다", r_["pad_l_n"] <= 15.5 and r_["pad_r_n"] <= 15.5 and r_["pad_l_n"] > 2.0)
    check("55 들림: 물체가 25 mm 넘게, 든 만큼(30 mm) 안으로 오른다", 25.0 < r_["rise_mm"] <= 30.5)
    check("56 닫힌 벌림이 물체 두께(40 mm) 근처", 34.0 <= r_["closed_open_mm"] <= 40.5, f"{r_['closed_open_mm']}")
    r2 = pm.replay(tg_of("상자 옆세움", "옆"), "rule")
    check("57 같은 입력이면 결과가 같다", all(r_[k] == r2[k] for k in ("touch", "grasp", "lift", "rise_mm", "pad_l_n", "closed_open_mm")))
    r_ = pm.replay(tg_of("상자 옆세움", "옆"), "rule", offset_mm=5.0)
    check("58 여유(한쪽 10 mm) 안에서 5 mm 어긋나면 잡힌다", r_["lift"], r_["reason"])
    r_ = pm.replay(tg_of("상자 옆세움", "옆"), "rule", offset_mm=25.0)
    check("59 25 mm 어긋나면 못 잡고 이유를 적는다", r_["lift"] is False and r_["reason"] != "" and r_["touch"], r_["reason"])
    r_ = pm.replay(tg_of("상자 눕힘", "옆"), "rule", offset_mm=8.0)
    check("60 눕힌 상자(여유 한쪽 2.5 mm)는 8 mm 어긋나면 못 잡는다", r_["lift"] is False, r_["reason"])
    # 재생: 손 자세 그대로, TCP가 물체 위로 지나가면 빈손
    tg = tg_of("상자 눕힘")
    for k in ("p2", "p4"):
        tg[k]["tcp"][2] = 110.0
    r_ = pm.replay(tg, "hand")
    check("61 hand: 물체 위 70 mm로 지나가면 닿음·잡음·들림 모두 아님, 이유 = 손가락 사이에 물체가 없음", r_["touch"] is False and r_["grasp"] is False and r_["lift"] is False and "물체가 없음" in r_["reason"])
    check("62 hand: 빈손이면 손가락이 끝까지 닫힌다", r_["closed_open_mm"] < 1.0)
    tg = tg_of("상자 옆세움")
    r_ = pm.replay(tg, "hand")
    check("63 hand: 손 자세가 가운데를 겨누면(만든 값) 잡힌다", r_["lift"], r_["reason"])
    tg = tg_of("상자 옆세움")
    tg["frame"] = {"x": [0, 1, 0], "y": [0, 0, 1], "a": [1, 0, 0]}          # 턱이 세로: 높이 95를 물어야 함 (벌림 60)
    r_ = pm.replay(tg, "hand")
    check("64 hand: 턱 방향 물체 폭이 벌림보다 크면 못 잡고 부딪힘을 적는다", r_["lift"] is False and any(e["what"] == "부딪힘" for e in r_["events"]), r_["reason"])
    tg = tg_of("상자 옆세움")
    tg["frame"] = {"x": [0, -1, 0], "y": [1, 0, 0], "a": [0, 0, -1]}         # 턱이 긴 변 115 쪽, 위에서
    for k, z in (("p2", 145.0), ("p4", 115.0)):
        tg[k]["tcp"] = [100.0, 50.0, z]
    r_ = pm.replay(tg, "hand")
    check("65 hand: 턱이 긴 변 115 mm를 가로지르면 못 잡는다 (D19 같은 방향), 이유에 폭이 적힌다", r_["lift"] is False and "턱 방향 물체 폭 115" in r_["reason"], r_["reason"])
    tg = tg_of("상자 옆세움")
    tg["frame"] = {"x": [0, -1, 0], "y": [1, 0, 0], "a": [0, 0, -1]}
    tg["p2"]["tcp"], tg["p4"]["tcp"] = [300.0, 50.0, 60.0], [300.0, 50.0, -30.0]   # 물체 옆에서 작업대 속으로
    r_ = pm.replay(tg, "hand")
    ev = [e for e in r_["events"] if e["what"] == "부딪힘"]
    check("66 작업대로 내려가면 5 N에서 멈추고 '작업대에 부딪힘'으로 적는다", bool(ev) and ev[0]["with"] == "작업대" and "작업대" in r_["reason"], r_["reason"])
    check("67 작업대에 부딪혀도 물체는 건드리지 않았다 (닿음 아님)", r_["touch"] is False)
    # 이유와 모음
    base = {"events": [], "grasp": False, "lift": False, "pad_l_n": 0.0, "pad_r_n": 0.0, "span_on_jaw_mm": 80.0, "open_max_mm": 100.0, "tilt_deg": 0.0, "max_shift_mm": 0.0}
    check("68 이유: 들리면 빈 글", pm.reason_of({**base, "lift": True, "grasp": True}) == "")
    check("69 이유: 잡았다가 놓치면 '들다가 놓침'", pm.reason_of({**base, "grasp": True}) == "들다가 놓침")
    check("70 이유: 한쪽만 누르면 '한쪽만'", "한쪽만" in pm.reason_of({**base, "pad_l_n": 5.0}))
    check("71 이유: 넘어짐이 밀림보다 먼저", "넘어짐" in pm.reason_of({**base, "tilt_deg": 40.0, "max_shift_mm": 30.0}) and "밀림" not in pm.reason_of({**base, "tilt_deg": 40.0, "max_shift_mm": 30.0}))
    check("72 이유: 10 mm 넘게 밀리면 밀린 양을 적는다", "12 mm 밀림" in pm.reason_of({**base, "max_shift_mm": 12.0}))
    rows = [{"ran": True, "touch": True, "grasp": True, "lift": False}, {"ran": True, "touch": False, "grasp": False, "lift": False}, {"ran": False, "touch": None, "grasp": None, "lift": None}]
    check("73 모음: 재생한 판만 센다", pm.tally(rows) == {"takes": 3, "ran": 2, "touch": 1, "grasp": 1, "lift": 0})
    check("74 정한 값: 최대 벌림 100, 부딪힘 5 N, 잡음 2 N, 들기 30 mm, 들림 25 mm, 어긋남 0·5·10·15·20",
          pm.DEFAULT["open_max"] == 100.0 and pm.DEFAULT["f_bump"] == 5.0 and pm.DEFAULT["f_grip"] == 2.0 and pm.DEFAULT["lift_mm"] == 30.0
          and pm.DEFAULT["lift_ok_mm"] == 25.0 and pm.OFFSETS_MM == (0.0, 5.0, 10.0, 15.0, 20.0))
    check("75 방식 차례: hand → grip_deg → rule", pm.MODES == ("hand", "grip_deg", "rule"))

    # ----- 1차 검수 뒤 덧붙인 것 -----
    tg = tg_of("상자 옆세움")
    tg["p2"]["tcp"], tg["p4"]["tcp"] = [-7.5, 62.0, 130.0], [22.5, 62.0, 130.0]      # 턱 쪽으로 12, 위로 82.5 어긋난 손 목표점
    p0, pj, ph, pb = (pm.plan_of(tg, "hand", fix=f) for f in ((), ("jaw_pos",), ("height",), ("height", "jaw_pos")))
    check("82 fix jaw_pos: TCP가 턱 방향으로만 옮겨져 턱 쪽 어긋남이 0", near(pj["off_jaw_mm"], 0.0, 1e-9) and near(pj["off_x_mm"], p0["off_x_mm"], 1e-9) and near(p0["off_jaw_mm"], -12.0, 1e-9))
    check("83 fix height: TCP가 그리퍼 x 방향으로만 옮겨져 x 쪽 어긋남이 0", near(ph["off_x_mm"], 0.0, 1e-9) and near(ph["off_jaw_mm"], p0["off_jaw_mm"], 1e-9) and near(ph["p4"][2], 47.5, 1e-9))
    check("84 fix 둘 다: 두 어긋남이 모두 0이고 ②·④가 같은 만큼 옮겨진다", near(pb["off_jaw_mm"], 0.0, 1e-9) and near(pb["off_x_mm"], 0.0, 1e-9) and np.allclose(pb["p4"] - pb["p2"], p0["p4"] - p0["p2"]))
    check("85 fix는 rule 방식의 계획을 바꾸지 않는다", np.allclose(pm.plan_of(tg, "rule", fix=("height", "jaw_pos"))["p4"], pm.plan_of(tg, "rule")["p4"]))
    r0, rb = pm.replay(tg, "hand"), pm.replay(tg, "hand", fix=("height", "jaw_pos"))
    check("86 어긋난 손 목표점: 고침 없이는 못 들고, 높이와 턱 쪽 위치를 고치면 든다", r0["lift"] is False and rb["lift"] is True and rb["fix"] == "height+jaw_pos", f"{r0['reason']} / {rb['reason']}")
    t0 = tg_of("상자 옆세움", "옆")
    ra, rxy = pm.replay(t0, "rule", offset_mm=5.0), pm.replay(t0, "rule", offset_xy=[0.0, 5.0])
    check("87 offset_xy: 턱 방향(여기서는 ey)으로 5 mm는 offset_mm 5와 같은 결과", all(ra[k] == rxy[k] for k in ("lift", "rise_mm", "pad_l_n", "closed_open_mm")) and rxy["offset_xy"] == [0.0, 5.0])
    check("88 offset_xy: 턱 방향으로 25 mm 어긋나면 못 든다", pm.replay(t0, "rule", offset_xy=[0.0, 25.0])["lift"] is False)
    check("89 offset_xy: 손가락 축 방향 10 mm는 넣는 깊이로 흡수되어 든다", pm.replay(t0, "rule", offset_xy=[10.0, 0.0])["lift"] is True)
    tc = tg_of("상자 옆세움")
    check("90 with_contact_line: 닿음 직전 줄이 없으면 None", pm.with_contact_line(tc) is None)
    tc["p_contact"] = {"tcp": [30.0, 50.0, 47.5], "frame": {"x": [0, 0, -1], "y": [0, 1, 0], "a": [1, 0, 0]}}
    t2 = pm.with_contact_line(tc)
    check("91 with_contact_line: ④ 자리와 자세만 바꾸고 원본은 그대로", t2["p4"]["tcp"] == [30.0, 50.0, 47.5] and tc["p4"]["tcp"][0] == 100.0 - 57.5 - 20.0 and t2["p2"] is tc["p2"])
    tm = tg_of("상자 옆세움", "옆")
    check("92 center_diff: r2 중심이 없으면 None", pm.center_diff(tm) is None)
    tm["model"]["c_r2"] = [103.0, 46.0]
    d, jw, axc, mg = pm.center_diff(tm)
    check("93 center_diff: 차 (3, −4)를 턱 방향(ey)과 손가락 축(ex) 성분으로 나누고 한쪽 여유 10 mm", np.allclose(d, [3.0, -4.0]) and near(jw, -4.0, 1e-9) and near(axc, 3.0, 1e-9) and mg == 10.0)
    check("94 palm_table: 손바닥이 작업대에 부딪힌 기록만 센다", pm.palm_table({"events": [{"what": "부딪힘", "part": "손바닥", "with": "작업대"}]})
          and not pm.palm_table({"events": [{"what": "부딪힘", "part": "손가락 끝·바깥", "with": "작업대"}]}) and not pm.palm_table({"events": []}))
    ra_, rb_ = [{"take": "a", "trial": "A", "exclude": None, "main": 0, "episodes": [{"approach_dir": "옆"}]}, {"take": "b", "exclude": None, "main": 0, "episodes": [{"approach_dir": "위"}]}], \
               [{"take": "a", "trial": "A", "exclude": None, "main": 0, "episodes": [{"approach_dir": "위"}]}, {"take": "b", "exclude": None, "main": 0, "episodes": [{"approach_dir": "위"}]}]
    check("95 dir_changes: 3번 값이 바뀐 판만 (판, 앞, 뒤)로 낸다", pt.dir_changes(ra_, rb_) == [("A", "옆", "위")])
    check("96 가정을 바꿔도(손가락 힘 8 N) 가운데를 겨누면 든다, 누르는 힘은 8 N 한계", (lambda r: r["lift"] and r["pad_l_n"] <= 8.5)(pm.replay(t0, "rule", par={**pm.DEFAULT, "finger_force": 8.0})))

    if a.targets:
        with io.open(a.targets, encoding="utf-8") as f:
            T = json.load(f)
        tk = T["takes"]
        check("76 목표점 파일: 판 15, 문턱 20 mm, 모두 demo20", len(tk) == 15 and T["thr_mm"] == 20.0 and all(x["take"].startswith("demo20_") for x in tk))
        check("77 목표점 파일: 못 잡는 방향 표시는 D19 하나", [x["trial"] for x in tk if x["robot_cant_mvp1"]] == ["D19"])
        ok = [x for x in tk if "frame" in x]
        check("78 목표점 파일: ④ 도착 줄의 TCP–겉면 거리 ≤ 20 mm, ② 통과 줄 ≤ 50 mm", all(x["p4"]["dist_mm"] <= 20.0 and x["p2"]["dist_mm"] <= 50.0 for x in ok))
        check("79 목표점 파일: 준비 벌림 ≤ 100 mm, 텀블러 r 42.5 높이 160", all(x["model"]["ready_open"] <= 100.0 for x in ok)
              and all(x["model"]["r"] == 42.5 and x["model"]["h"] == 160.0 for x in ok if x["cls"] == "tumbler"))
        check("80 목표점 파일: 상자 자세는 입력표와 같다 (D03·D05 눕힘, D11·D17·D19 옆세움)",
              {x["trial"]: x["pose"] for x in tk if x["cls"] == "box"} == {"D03": "눕힘", "D05": "눕힘", "D11": "옆세움", "D17": "옆세움", "D19": "옆세움"})
        check("97 목표점 파일: 판마다 r2 중심(c_r2)과 정답 닿음 직전 줄(p_contact, 닿음 0.3초 안)이 있다", all("c_r2" in x["model"] and "p_contact" in x and 0.0 <= x["p_contact"]["before_gt_s"] <= 0.3 for x in tk))
        cds = [pm.center_diff(x) for x in tk]
        check("98 목표점 파일: 두 중심 차이의 턱 방향 성분 중앙 5.6, 최대 15.6 mm, 한쪽 여유를 넘는 판 5", near(float(np.median([abs(c[1]) for c in cds])), 5.6, 0.05) and near(max(abs(c[1]) for c in cds), 15.6, 0.05)
              and sum(1 for c in cds if abs(c[1]) > c[3]) == 5)
        check("81 목표점 파일: 손이나 그림 경로가 들어 있지 않다 (숫자와 글자만)", ".png" not in json.dumps(T) and ".db3" not in json.dumps(T) and ".jpg" not in json.dumps(T))
    print(f"\n합계: PASS {N['pass']}, FAIL {N['fail']}, SKIP 0")
    return 1 if N["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())

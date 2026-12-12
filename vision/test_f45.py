"""Unit tests + real 12-07 grasp_tumbler & grasp_tumbler_2 offline test for f45.py."""
import csv
import json
import os
import sys
import numpy as np

# F45_DIR을 주면 그 폴더의 f45.py로 시험한다 (고치기 전후 비교용). 안 주면 이 파일이 있는 폴더.
sys.path.insert(0, os.environ.get("F45_DIR") or os.path.dirname(os.path.abspath(__file__)))
import f45

K = (617.85, 618.31, 333.37, 242.72)
# Flat horizontal plane at Z=600mm (looking straight down: n=(0,0,-1), d=600)
# Wait: height = n@p + d = -z + 600 -> z=600 -> h=0; z=500 (closer to camera, lifted) -> h=+100mm!
PLANE_FLAT = {"n": [0.0, 0.0, -1.0], "d": 600.0, "inlier_ratio": 0.9}


def make_depth(obj_box, obj_z, hand_pts=None, hand_z=520.0, bg_z=600.0):
    d = np.full((480, 640), bg_z, dtype=np.float32)
    if obj_box is not None:
        x1, y1, x2, y2 = [int(v) for v in obj_box]
        d[y1:y2, x1:x2] = obj_z
    if hand_pts is not None:
        for (u, v), z in hand_pts:
            ui, vi = int(round(u)), int(round(v))
            if 0 <= vi < 480 and 0 <= ui < 640:
                d[max(0, vi - 3):vi + 4, max(0, ui - 3):ui + 4] = z
    return d


def make_hand_lms(cx, cy, pinch_px=60.0):
    lms = [(cx, cy + 40.0)]  # 0: wrist
    for i in range(1, 21):
        lms.append((cx + (i % 5 - 2) * 8.0, cy + 20.0 - (i // 4) * 5.0))
    lms[4] = (cx - pinch_px / 2.0, cy)  # thumb tip
    lms[8] = (cx + pinch_px / 2.0, cy)  # index tip
    lms[12] = (cx + 10.0, cy - 10.0)
    lms[16] = (cx + 20.0, cy - 5.0)
    lms[20] = (cx + 28.0, cy + 5.0)
    return lms


def make_obj(box, z_mm, cls="box", conf=0.9):
    u, v = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    xyz = f45.deproject_pt(u, v, z_mm, K).tolist()
    return {"cls": cls, "conf": conf, "box": list(box), "z_mm": z_mm, "xyz": xyz}


def test_full_7_state_cycle():
    sm = f45.F5StateMachine(mode="E2", target_cls="box")
    box = [280.0, 200.0, 380.0, 300.0]  # 100px wide -> ~89mm wide at z=550
    fps = 30.0
    dt_ms = 1000.0 / fps
    t_ms = 0.0
    fr = 0

    def run_step(objs, lms, depth, is_new=True):
        nonlocal t_ms, fr
        r = sm.step(objs, lms, depth, K, PLANE_FLAT, t_ms, is_new_hand=is_new, frame_idx=fr)
        t_ms += dt_ms
        fr += 1
        return r

    # 1. Rest 0.7s (21 frames): box at z=550 (h=50mm), no hand
    for _ in range(21):
        d = make_depth(box, 550.0)
        r = run_step([make_obj(box, 550.0)], None, d)
    assert r["ref_ready"], "rest baseline should lock after 0.5s"
    assert r["state"] == "없음"

    # 2. Approach 0.6s: hand moving from right (u=530 -> u=410) at z=550
    for k in range(18):
        hx = 530.0 - k * 7.0
        lms = make_hand_lms(hx, 250.0, pinch_px=120.0)
        d = make_depth(box, 550.0, [(p, 550.0) for p in lms])
        r = run_step([make_obj(box, 550.0)], lms, d, is_new=(k % 2 == 0))
    assert "접근" in [tr["to"] for tr in sm.transitions], f"expected 접근, got {sm.transitions}"

    # 3. Contact 0.4s: fingertips inside box, wide pinch (140px > 1.2 * width)
    for k in range(12):
        lms = make_hand_lms(330.0, 250.0, pinch_px=140.0)
        # place index tip inside box
        lms[8] = (350.0, 250.0)
        lms[4] = (210.0, 250.0)
        d = make_depth(box, 550.0, [(p, 550.0) for p in lms])
        r = run_step([make_obj(box, 550.0)], lms, d, is_new=(k % 2 == 0))
    assert r["state"] == "접촉", f"expected 접촉, got {r['state']} ({sm.transitions})"

    # 4. Pinch -> Grasp (0.7s: narrow pinch from 120 -> 80px then hold at 80px ~ 71mm in [0.5, 1.2]*89mm)
    for k in range(21):
        px = 120.0 - min(k, 4) * 10.0
        lms = make_hand_lms(330.0, 250.0, pinch_px=px)
        d = make_depth(box, 550.0, [(p, 550.0) for p in lms])
        r = run_step([make_obj(box, 550.0)], lms, d, is_new=(k % 2 == 0))
    assert r["state"] == "잡기", f"expected 잡기, got {r['state']} ({sm.transitions})"

    # 5. Lift (0.4s: both wrist and object lifted by 60mm -> z=490mm)
    for k in range(12):
        lms = make_hand_lms(330.0, 250.0, pinch_px=80.0)
        d = make_depth(box, 490.0, [(p, 490.0) for p in lms])
        r = run_step([make_obj(box, 490.0)], lms, d, is_new=(k % 2 == 0))
    assert r["state"] == "들기", f"expected 들기, got {r['state']} ({sm.transitions})"

    # 6. Place down (0.4s: lowered back to z=550mm, hand still on box)
    for k in range(12):
        lms = make_hand_lms(330.0, 250.0, pinch_px=80.0)
        d = make_depth(box, 550.0, [(p, 550.0) for p in lms])
        r = run_step([make_obj(box, 550.0)], lms, d, is_new=(k % 2 == 0))
    assert r["state"] == "내려놓음", f"expected 내려놓음, got {r['state']} ({sm.transitions})"

    # 7. Release (0.4s: hand moves >8cm away: thumb at u=500 -> 120px = 107mm > 80mm)
    for k in range(12):
        lms = make_hand_lms(560.0, 250.0, pinch_px=120.0)
        d = make_depth(box, 550.0, [(p, 550.0) for p in lms])
        r = run_step([make_obj(box, 550.0)], lms, d, is_new=(k % 2 == 0))
    assert r["state"] == "놓기", f"expected 놓기, got {r['state']} ({sm.transitions})"

    # 8. Back to 없음 (0.6s after release)
    for k in range(18):
        d = make_depth(box, 550.0)
        r = run_step([make_obj(box, 550.0)], None, d, is_new=(k % 2 == 0))
    assert r["state"] == "없음", f"expected 없음, got {r['state']}"
    states_seq = [tr["to"] for tr in sm.transitions]
    print("Test 1 (Full 7-state cycle) PASSED:", states_seq)
    assert states_seq == ["접근", "접촉", "잡기", "들기", "내려놓음", "놓기", "없음"]
    assert len(sm.events) == 1 and sm.events[0]["lifted"]


def test_hidden_hold_and_high_stop():
    sm = f45.F5StateMachine(mode="E2", target_cls="tumbler")
    box = [280.0, 200.0, 360.0, 340.0]
    t_ms, fr = 0.0, 0
    dt_ms = 1000.0 / 30.0

    # Rest 0.7s
    for _ in range(21):
        d = make_depth(box, 550.0)
        sm.step([make_obj(box, 550.0, "tumbler")], None, d, K, PLANE_FLAT, t_ms, True, fr)
        t_ms += dt_ms; fr += 1
    # Contact directly (0.3s)
    for k in range(9):
        lms = make_hand_lms(320.0, 260.0, pinch_px=75.0)
        d = make_depth(box, 550.0, [(p, 550.0) for p in lms])
        sm.step([make_obj(box, 550.0, "tumbler")], lms, d, K, PLANE_FLAT, t_ms, k % 2 == 0, fr)
        t_ms += dt_ms; fr += 1
    assert sm.state in ("접촉", "잡기")
    # Hand disappears behind tumbler, tumbler lifted to z=480 (+70mm) and held still for 2.5s!
    # Rule: held high (+70mm > +15mm) & still -> MUST STAY in 들기 (NOT drop to 놓기!)
    for k in range(75):
        d = make_depth(box, 480.0)
        sm.step([make_obj(box, 480.0, "tumbler")], None, d, K, PLANE_FLAT, t_ms, k % 2 == 0, fr)
        t_ms += dt_ms; fr += 1
    assert sm.state == "들기", f"Held high must stay 들기, got {sm.state}"
    # Now put tumbler down to z=550 (lift=0 <= 15mm), full box, still for 1.2s -> 내려놓음 then 놓기!
    for k in range(36):
        d = make_depth(box, 550.0)
        sm.step([make_obj(box, 550.0, "tumbler")], None, d, K, PLANE_FLAT, t_ms, k % 2 == 0, fr)
        t_ms += dt_ms; fr += 1
    assert sm.state in ("놓기", "없음"), f"Put down still 1s must release, got {sm.state}"
    print("Test 2 (Hidden-hand hold + held-high stays 들기 + 1s put-down release) PASSED:", [tr["to"] for tr in sm.transitions])


def test_reappear_2_results_far():
    sm = f45.F5StateMachine(mode="E2", target_cls="tumbler")
    box = [280.0, 200.0, 360.0, 340.0]
    t_ms, fr = 0.0, 0
    dt_ms = 1000.0 / 30.0
    for _ in range(21):
        sm.step([make_obj(box, 550.0, "tumbler")], None, make_depth(box, 550.0), K, PLANE_FLAT, t_ms, True, fr)
        t_ms += dt_ms; fr += 1
    for k in range(10):
        lms = make_hand_lms(320.0, 260.0, pinch_px=75.0)
        sm.step([make_obj(box, 550.0, "tumbler")], lms, make_depth(box, 550.0, [(p, 550.0) for p in lms]), K, PLANE_FLAT, t_ms, k % 2 == 0, fr)
        t_ms += dt_ms; fr += 1
    # Hide 5 frames
    for _ in range(5):
        sm.step([make_obj(box, 550.0, "tumbler")], None, make_depth(box, 550.0), K, PLANE_FLAT, t_ms, False, fr)
        t_ms += dt_ms; fr += 1
    # Reappear far (>8cm behind tumbler, z=800mm!) for 2 hand results -> should release with 1st far timestamp!
    first_far_ts = t_ms
    lms_far = make_hand_lms(320.0, 260.0, pinch_px=75.0)
    sm.step([make_obj(box, 550.0, "tumbler")], lms_far, make_depth(box, 550.0, [(p, 800.0) for p in lms_far]), K, PLANE_FLAT, t_ms, True, fr)
    t_ms += dt_ms; fr += 1
    assert sm.state != "놓기", "1 far result alone should wait for 2nd result"
    sm.step([make_obj(box, 550.0, "tumbler")], lms_far, make_depth(box, 550.0, [(p, 800.0) for p in lms_far]), K, PLANE_FLAT, t_ms, True, fr)
    assert sm.state == "놓기", f"2 far results after reappear should release, got {sm.state}"
    assert abs(sm.transitions[-1]["cam_ts_ms"] - first_far_ts) < 1e-3, "Transition ts must be 1st far result"
    print("Test 3 (4-1 reappear 2 far 3D results & 1st timestamp) PASSED!")


def test_distractor_ignored():
    """grasp_mouse_3 scenario: stationary corner box ignored when target_cls='mouse', and IoU <= 0.3 distractor ignored."""
    sm = f45.F5StateMachine(mode="E2", target_cls="mouse")
    mouse_box = [280.0, 220.0, 350.0, 300.0]
    corner_box = [10.0, 10.0, 90.0, 80.0]
    t_ms = 0.0
    for fr in range(25):
        objs = [make_obj(corner_box, 700.0, "box", 0.99), make_obj(mouse_box, 550.0, "mouse", 0.80)]
        r = sm.step(objs, None, make_depth(mouse_box, 550.0), K, PLANE_FLAT, t_ms, True, fr)
        t_ms += 33.33
    assert r["ref_ready"] and r["target_cls"] == "mouse"
    # Distractor mouse jumps far away for 5 frames (< 1.0s) -> must NOT switch to it
    far_mouse = [500.0, 50.0, 560.0, 120.0]
    for fr in range(25, 30):
        objs = [make_obj(corner_box, 700.0, "box", 0.99), make_obj(far_mouse, 800.0, "mouse", 0.95)]
        sm.step(objs, None, make_depth(mouse_box, 550.0), K, PLANE_FLAT, t_ms, True, fr)
        t_ms += 33.33
    assert sm.selector.last_box == mouse_box, "Must not jump to IoU=0 distractor within 1.0s"
    print("Test 4 (4-2 target class + IoU distractor rejection) PASSED!")


def test_real_1207_grasp_tumbler():
    """Run full f45.py E2 on real 12-07 grasp_tumbler & grasp_tumbler_2 (PC data, zero Jetson usage)."""
    import cv2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import f5_holds as fh

    eye_path = os.environ.get("F45_EYE_CSV") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "eye_grasp45_f5.csv")
    cases = [
        ("grasp_tumbler", r"D:\AI 비전 프로젝트\runs\grasp\20261207_175031_grasp_tumbler_process_all",
         r"D:\AI 비전 프로젝트\runs\grasp_dump_20261207\grasp_tumbler"),
        ("grasp_tumbler_2", r"D:\AI 비전 프로젝트\runs\grasp\20261207_175136_grasp_tumbler_2_process_all",
         r"D:\AI 비전 프로젝트\runs\grasp_dump_20261207\grasp_tumbler_2"),
    ]
    for scene, run_dir, dump_dir in cases:
        if not os.path.isdir(run_dir) or not os.path.isdir(dump_dir):
            print(f"SKIP real {scene}: dir not found")
            continue
        rows, intr, k = fh.load(run_dir, dump_dir)
        K_real = (intr["fx"], intr["fy"], intr["cx"], intr["cy"])
        # Build plane from first frame (same as f5_holds)
        z0 = fh.depth_of(dump_dir, int(rows[0]["frame"]), k)
        keep = z0 > 0
        if rows[0]["x1"] != "":
            x1, y1, x2, y2 = (int(float(rows[0][c])) for c in ("x1", "y1", "x2", "y2"))
            keep[max(0, y1 - 15):y2 + 15, max(0, x1 - 15):x2 + 15] = False
        vs, us = np.nonzero(keep[::4, ::4])
        vs, us = vs * 4, us * 4
        zz = z0[vs, us]
        P = np.stack([(us - K_real[2]) * zz / K_real[0], (vs - K_real[3]) * zz / K_real[1], zz], axis=-1)
        pn, pd, pinl = fh.fit_plane(P, np.random.default_rng(0))
        plane = {"n": pn.tolist(), "d": float(pd), "inlier_ratio": float(pinl)}

        sm = f45.F5StateMachine(mode="E2", target_cls="tumbler")
        for r in rows:
            fr = int(r["frame"])
            cam_ts = float(r["cam_ts_ms"])
            depth_mm = fh.depth_of(dump_dir, fr, k)
            objs = []
            if r["x1"] != "" and r.get("det_cls", "") in ("cup", "bottle"):
                b = [float(r[c]) for c in ("x1", "y1", "x2", "y2")]
                mx, my = (b[2] - b[0]) * 0.35, (b[3] - b[1]) * 0.35
                sub = depth_mm[max(0, int(b[1] + my)):int(b[3] - my) + 1, max(0, int(b[0] + mx)):int(b[2] - mx) + 1]
                ok = sub[sub > 0]
                if ok.size >= 5:
                    z_mm = float(np.median(ok))
                    u, v = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                    objs.append({"cls": "tumbler", "conf": float(r["det_conf"]), "box": b, "z_mm": z_mm,
                                 "xyz": f45.deproject_pt(u, v, z_mm, K_real).tolist()})
            lms_uv = None
            if r["hand"] == "1" and r.get("lms"):
                lms_uv = [tuple(float(v) for v in p.split(",")) for p in r["lms"].split(";")]
            sm.step(objs, lms_uv, depth_mm, K_real, plane, cam_ts, is_new_hand=True, frame_idx=fr)
        sm.finish(int(rows[-1]["frame"]), float(rows[-1]["cam_ts_ms"]))
        eye = [(int(r["start"]), int(r["end"])) for r in csv.DictReader(open(eye_path, encoding="utf-8-sig"))
               if r["scene"] == scene and r["kind"] == "hold"]
        evs = [{"start": e["start_frame"], "end": e["end_frame"]} for e in sm.events]
        pe, pv = fh.match(evs, eye)
        one = sum(len(x) == 1 and len(pv[x[0]]) == 1 for x in pe)
        print(f"REAL {scene}: events={len(sm.events)} vs eye={len(eye)} (1:1={one}), no_ref={sm.no_ref_frames}, reacq={len(sm.selector.reacquire_logs)}")
        for i, e in enumerate(sm.events):
            print(f"   ev{i+1}: fr {e['start_frame']}~{e['end_frame']} states={e['states']} lift={e['max_lift_mm']:.0f}mm end={e['why_end']}")


def test_mouse_dims_and_gt_comment_skip():
    # 주인 실측 마우스 치수 (MX Vertical: 79 x 120 x 78.5 mm, 촬영 전 고정값)
    assert f45.OBJECT_THICK_MM["mouse"] == 120.0, f45.OBJECT_THICK_MM
    assert f45.OBJECT_DIMS_MM["mouse"]["width_mm"] == 79.0
    assert f45.OBJECT_DIMS_MM["mouse"]["length_mm"] == 120.0
    assert f45.OBJECT_DIMS_MM["mouse"]["height_mm"] == 78.5

    # demo20_gt_template.csv의 # 머리줄 건너뛰기 확인
    gt_path = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "data", "2026-12-11 시연20회 대본", "demo20_gt_template.csv",
    ))
    if os.path.isfile(gt_path):
        rows = f45.read_csv_skip_comments(gt_path)
        assert len(rows) == 20, f"expected 20 rows, got {len(rows)}"
        assert rows[0]["scene_name"] == "demo20_01_tumbler", rows[0]
        assert rows[-1]["scene_name"] == "demo20_20_tumbler", rows[-1]
        assert "gt_contact_frame" in rows[0] and "ref_ok_3s" in rows[0]
        print(f"PASS test_mouse_dims_and_gt_comment_skip: mouse=120mm, gt_rows={len(rows)} (# skipped)")
    else:
        print("PASS test_mouse_dims_and_gt_comment_skip (mouse=120mm; gt file path not present)")


# ---------- 12-09 리허설 수정 시험 (들기는 물체 높이 우선, 들기↔내려놓음 왕복 없음, 빨리 사라진 손 → 놓기) ----------
class _Sim:
    """상자(또는 텀블러) 하나와 손을 한 프레임씩 넣는 작은 도구. 평면은 PLANE_FLAT (z=600이 바닥, 가까울수록 높음)."""

    def __init__(self, cls="tumbler", box=(280.0, 200.0, 360.0, 340.0), plane=PLANE_FLAT):
        self.sm = f45.F5StateMachine(mode="E2", target_cls=cls)
        self.cls, self.box, self.plane = cls, list(box), plane
        self.t_ms, self.fr = 0.0, 0

    def step(self, obj_z=550.0, hand=None, wrist_z=None, tips_z=550.0, see_obj=True, n=1):
        """hand = (cx, cy, pinch_px) 또는 None. wrist_z를 주면 손목 깊이만 따로 둔다 (손목만 올라가는 경우)."""
        r = None
        for k in range(n):
            lms, pts = None, None
            if hand is not None:
                lms = make_hand_lms(hand[0], hand[1], pinch_px=hand[2])
                pts = [(p, tips_z) for p in lms]
                if wrist_z is not None:
                    pts[0] = (lms[0], wrist_z)
            d = make_depth(self.box, obj_z, pts)
            objs = [make_obj(self.box, obj_z, self.cls)] if see_obj else []
            r = self.sm.step(objs, lms, d, K, self.plane, self.t_ms, is_new_hand=(k % 2 == 0), frame_idx=self.fr)
            self.t_ms += 1000.0 / 30.0
            self.fr += 1
        return r

    def to(self):
        return [tr["to"] for tr in self.sm.transitions]

    def grasp(self):
        self.step(n=21)                                     # 쉴 때 기준 0.7초
        self.step(hand=(320.0, 260.0, 140.0), n=9)          # 접촉 (손 벌림)
        for k in range(21):                                 # 오므려 0.2초 유지 → 잡기
            self.step(hand=(320.0, 260.0, 120.0 - min(k, 4) * 10.0))
        assert self.sm.state == "잡기", (self.sm.state, self.sm.transitions)


def test_wrist_only_rise_is_not_lift():
    """쥔 채 손목만 6cm 올라가고 물체는 그대로 → 들기가 나오면 안 된다 (리허설 4단계에서 틀린 들기가 나온 경우)."""
    s = _Sim()
    s.grasp()
    s.step(hand=(320.0, 260.0, 80.0), wrist_z=490.0, n=45)  # 1.5초: 손목 높이 +60mm, 물체 높이 변화 0
    assert "들기" not in s.to() and "내려놓음" not in s.to(), s.sm.transitions
    assert s.sm.state == "잡기", s.sm.state
    print("PASS test_wrist_only_rise_is_not_lift:", s.to())


def test_no_lift_putdown_ping_pong():
    """실제로 한 번 들었다 놓는 동안, 손목이 계속 높아도 들기·내려놓음은 한 번씩만 나온다."""
    s = _Sim()
    s.grasp()
    s.step(hand=(320.0, 260.0, 80.0), wrist_z=490.0, n=20)                              # 들기 전: 손목만 높음
    s.step(obj_z=480.0, hand=(320.0, 260.0, 80.0), wrist_z=420.0, tips_z=480.0, n=20)   # 물체 +70mm → 들기
    assert s.sm.state == "들기", (s.sm.state, s.sm.transitions)
    s.step(obj_z=550.0, hand=(320.0, 260.0, 80.0), wrist_z=490.0, n=45)                 # 내려놓음, 손목은 여전히 +60mm
    seq = s.to()
    assert seq.count("들기") == 1 and seq.count("내려놓음") == 1, s.sm.transitions
    assert s.sm.state == "내려놓음", s.sm.state
    lift_tr = [tr for tr in s.sm.transitions if tr["to"] == "들기"][0]
    assert lift_tr["why"].startswith("물체"), lift_tr
    print("PASS test_no_lift_putdown_ping_pong:", seq)


def test_fast_hand_vanish_after_grasp_is_release():
    """내려놓은 뒤 손을 빨리 빼서 손이 물체 밖에서 사라지면 없음으로 바로 가지 않고 놓기를 찍는다. 시각은 손이 사라진 프레임."""
    s = _Sim()
    s.grasp()
    s.step(obj_z=480.0, hand=(320.0, 260.0, 80.0), tips_z=480.0, n=20)   # 들기
    s.step(obj_z=550.0, hand=(320.0, 260.0, 80.0), n=20)                 # 내려놓음
    assert s.sm.state == "내려놓음", (s.sm.state, s.sm.transitions)
    s.step(hand=(560.0, 260.0, 120.0), tips_z=450.0, n=2)                # 손이 물체 밖(옆 20cm, 위 10cm)으로 2프레임(0.07초)만 보이고
    t_vanish = s.t_ms
    s.step(n=17)                                                         # 사라짐 0.57초
    seq = s.to()
    assert seq[-1] == "놓기", s.sm.transitions
    assert abs(s.sm.transitions[-1]["cam_ts_ms"] - t_vanish) < 1e-3, (s.sm.transitions[-1], t_vanish)
    s.step(n=18)
    assert s.sm.state == "없음" and s.to()[-2:] == ["놓기", "없음"], s.sm.transitions
    assert s.sm.events[-1]["end_state"] == "놓기", s.sm.events[-1]

    # 접촉만 하고(쥔 적 없음) 손이 사라지면 놓기가 아니라 그대로 없음
    c = _Sim()
    c.step(n=21)
    c.step(hand=(320.0, 260.0, 140.0), n=9)
    assert c.sm.state == "접촉", (c.sm.state, c.sm.transitions)
    c.step(hand=(560.0, 260.0, 140.0), tips_z=450.0, n=2)
    c.step(n=20)
    assert "놓기" not in c.to() and c.sm.state == "없음", c.sm.transitions
    print("PASS test_fast_hand_vanish_after_grasp_is_release:", seq, "| 접촉만:", c.to())


def test_wrist_fallback_when_object_height_unseen():
    """물체 높이를 0.3초 넘게 못 재면(검출이 끊김) 그때만 손목 높이로 들기를 본다."""
    s = _Sim()
    s.grasp()
    s.step(hand=(320.0, 260.0, 80.0), wrist_z=480.0, tips_z=480.0, see_obj=False, n=8)   # 0.27초: 아직 손목 안 믿음
    assert "들기" not in s.to(), s.sm.transitions
    s.step(hand=(320.0, 260.0, 80.0), wrist_z=480.0, tips_z=480.0, see_obj=False, n=12)  # 0.3초 넘김 → 손목 +70mm로 들기
    assert s.sm.state == "들기", (s.sm.state, s.sm.transitions)
    assert s.sm.transitions[-1]["why"].startswith("손목"), s.sm.transitions[-1]
    print("PASS test_wrist_fallback_when_object_height_unseen:", s.to())


def test_object_height_gaps_do_not_block_lift_or_putdown():
    """검수 P2-1: 손이 보이는 동안 물체 높이가 N프레임마다 한 번씩 끊겨도(N=2~6) 들기와 내려놓음이 확정된다."""
    for n_gap in (2, 3, 4, 5, 6):
        s = _Sim()
        s.grasp()
        for k in range(24):                                   # 0.8초 동안 들기 (+70mm), N프레임마다 물체 검출 끊김
            s.step(obj_z=480.0, hand=(320.0, 260.0, 80.0), tips_z=480.0, see_obj=(k % n_gap != n_gap - 1))
        assert s.sm.state == "들기", (n_gap, s.sm.state, s.sm.transitions)
        lift = [tr for tr in s.sm.transitions if tr["to"] == "들기"]
        assert len(lift) == 1 and lift[0]["why"].startswith("물체"), (n_gap, lift)
        assert (lift[0]["confirm_cam_ts_ms"] - lift[0]["cam_ts_ms"]) <= 300.0, (n_gap, lift[0])
        for k in range(24):                                   # 내려놓음, 같은 끊김
            s.step(obj_z=550.0, hand=(320.0, 260.0, 80.0), see_obj=(k % n_gap != n_gap - 1))
        assert s.sm.state == "내려놓음", (n_gap, s.sm.state, s.sm.transitions)
        seq = s.to()
        assert seq.count("들기") == 1 and seq.count("내려놓음") == 1, (n_gap, s.sm.transitions)
    # 끊긴 프레임에서 손목이 높아도, 쥐고만 있으면(물체 그대로) 들기가 나오지 않는다
    s = _Sim()
    s.grasp()
    for k in range(45):
        s.step(hand=(320.0, 260.0, 80.0), wrist_z=490.0, see_obj=(k % 3 != 2))
    assert "들기" not in s.to() and s.sm.state == "잡기", s.sm.transitions
    print("PASS test_object_height_gaps_do_not_block_lift_or_putdown: N=2~6 들기·내려놓음 확정, 끊김+손목 높음은 들기 아님")


if __name__ == "__main__":
    test_full_7_state_cycle()
    test_hidden_hold_and_high_stop()
    test_reappear_2_results_far()
    test_distractor_ignored()
    test_mouse_dims_and_gt_comment_skip()
    test_wrist_only_rise_is_not_lift()
    test_no_lift_putdown_ping_pong()
    test_fast_hand_vanish_after_grasp_is_release()
    test_wrist_fallback_when_object_height_unseen()
    test_object_height_gaps_do_not_block_lift_or_putdown()
    test_real_1207_grasp_tumbler()
    print("ALL TESTS FINISHED!")

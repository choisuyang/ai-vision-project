# -*- coding: utf-8 -*-
"""MuJoCo 가상 그리퍼 재생 (PC) — AI 비전 프로젝트. 기획 6절 "2단계".

기준 문서: 01 기획/2026-12-10 로봇팔 관점 잡기 전 단계 기획.md (sha1 551b2bbb50).
입력: pregrasp_targets.py가 낸 targets.json (숫자만. 그림·녹화는 읽지 않는다).
출력: --out 폴더에 replay_by_take.csv, replay_summary.json, replay_log.txt, (되면) 가상 장면 그림 png.
실행: python -X utf8 pregrasp_mujoco.py --targets <폴더>/targets.json --out <폴더>

좌표: 작업대 평면 좌표 (ex, ey, n). 작업대 윗면이 z = 0. 길이는 파일에서 mm, MuJoCo 안에서 m.
물체: MVP-1 모형 그대로. 텀블러 = 세운 원기둥 r 42.5 높이 160, 상자·마우스 = 직육면체 (자세별 치수는 targets.json).
그리퍼: 팔 없이 떠 있는 2지 평행 그리퍼. 안쪽 면 사이 벌림 0~100 mm. 손가락 길이 80, 두께 8, 폭 16 mm.
        TCP = 두 손가락 안쪽 면 가운데, 손가락 끝에서 10 mm 안쪽. 밑판(손바닥) 앞면은 TCP에서 70 mm 뒤.
        밑판은 목표 자세(mocap)에 용접 구속으로 끌려 간다. 손가락은 위치 구동기 + 힘 한계(한쪽 15 N).

재생 순서 (기획 2절 ②~⑥)
  ② 준비: 벌림 = min(닫는 폭 + 20, 100). 손가락 축 뒤로 100 mm 물러난 자리에서 시작해 ② 통과 줄의 TCP 자리로 (100 mm/s).
  ④ 다가가기: ② 자리 → ④ 도착 줄의 TCP 자리로 곧게 (50 mm/s). 그리퍼 자세는 도착 줄의 손목·엄지·검지 3점으로 정하고 내내 그대로다.
  ⑤ 닫기 (카메라 없이): 손가락 축 쪽으로 모형 가운데 깊이까지 느리게 넣고 (20 mm/s), 손가락을 닫는다 (한쪽 10 mm/s). 힘 한계에서 멈춘다.
  ⑥ 들기: 30 mm 들고 1초 기다린다.
  ②④⑤ 이동 중에 그리퍼가 물체나 작업대에서 받는 수직힘 합이 5 N을 넘으면 그 이동을 멈추고 다음 단계로 넘어간다 ("부딪힘").

판정
  닿음 = 그리퍼가 물체에 한 번이라도 닿음 (수직힘 0.1 N 넘음).
  잡음 = 닫고 0.3초 뒤, 두 손가락 안쪽 면이 모두 물체를 2 N 넘게 누름.
  들림 = 들고 1초 뒤, 잡음이 그대로이고 물체 가운데가 25 mm 넘게 올라감 (기획: 3 cm 들어 떨어뜨리지 않음).

세 방식 (기본형 → 한 가지씩 바꿈)
  hand     기본형. 목표점 = 사람 손의 ②·④ TCP 자리, 그리퍼 자세 = 사람 손 3점 그대로 (기획 6절).
  grip_deg 턱 방향만 바꿈. 목표점과 자세를 물체 가운데를 지나는 세로축 둘레로 함께 돌려 턱 방위가 grip_deg가 되게 한다 (기획 2절 ③).
           텀블러는 둥글어 돌려도 같으므로 hand 결과를 그대로 쓴다.
  rule     로봇 규칙 (기획 2절 ②~④의 "로봇이 하는 일"). 녹화에서는 ③ 다가오는 방향(위/옆과 방위)만 가져온다.
           위: 손가락이 곧게 아래로. 턱 = grip_deg (텀블러는 사람 손 턱 방위). 물체 가운데 위 50 mm → 20 mm → 넣기.
           옆: 손가락이 수평. 텀블러는 사람이 온 방위 그대로, 상자·마우스는 턱이 grip_deg가 되도록 긴 변 방향(±) 가운데 사람이 온 쪽에 가까운 쪽.
               TCP 높이 = 모형 높이의 반 (최소 13 mm). 겉면에서 50 mm → 20 mm → 넣기.
           이 방식은 그리퍼가 모형 가운데를 겨누므로 물체가 모형 자리에 있으면 어긋남이 0이다.
           그래서 물체를 턱 방향으로 0, 5, 10, 15, 20 mm 옮겨 놓고 다시 재생해 "얼마나 어긋나도 잡히나"를 같이 낸다.

덧붙인 재생 (1차 검수 뒤. 본 표의 값은 바꾸지 않는다)
  원인 가르기   hand 방식에서 한 가지씩 고쳐 본다 (fix): "jaw_pos" = TCP를 턱 방향으로 옮겨 물체 가운데에 맞춤,
                "height" = TCP를 그리퍼 x 방향(손가락 축과 턱에 직각)으로 옮겨 물체 가운데에 맞춤. grip_deg 방식과 겹쳐 쓸 수 있다.
  2D 어긋남     로봇은 옆면 점으로 푼 중심을 겨누고 물체는 r2(민다/안 민다) 중심에 둔다 (offset_xy = 두 중심의 차). 반대 방향도 돌린다.
  가정 민감도   물체–작업대 마찰 0.3·0.8, 질량 ×3, 손가락 마찰 0.5, 손가락 힘 8 N, 어긋남 반대쪽(−).
  닿음 직전 줄  ④ 도착 줄 대신 정답 닿음 직전 줄의 손 3점으로 hand·grip_deg 방식을 다시 돌린다.

이 스크립트가 정한 것 (기획에 없음. 재지 않은 값은 "가정")
  N. 그리퍼 치수(손가락 80·8·16 mm, 밑판 120·24·20 mm), 힘 한계 15 N, 속도. 실물 그리퍼가 정해지면 바꾼다.
  O. 물체 질량 가정: 텀블러 0.35 kg, 상자 0.10 kg, 마우스 0.10 kg. 마찰 계수 가정: 손가락–물체 1.0, 물체–작업대 0.5.
  P. 넣는 깊이 = 도착 자리에서 손가락 축으로 물체 가운데(중심, 높이 반)에 가장 가까워지는 자리까지. 0~100 mm로 자른다.
  Q. 부딪힘 5 N, 닿음 0.1 N, 잡음 2 N, 들림 25 mm.
"""
import argparse
import csv
import io
import json
import math
import os

import numpy as np

import mujoco

PLAN_SHA1 = "551b2bbb50"
MODES = ("hand", "grip_deg", "rule")
OFFSETS_MM = (0.0, 5.0, 10.0, 15.0, 20.0)
MODE_KO = {"hand": "손 자세 그대로", "grip_deg": "턱만 grip_deg로", "rule": "로봇 규칙"}
KO = {"tumbler": "텀블러", "box": "상자", "mouse": "마우스"}
DEFAULT = {
    "open_max": 100.0, "finger_len": 80.0, "finger_thick": 8.0, "finger_wide": 16.0, "tip": 10.0,
    "palm": (24.0, 120.0, 20.0), "finger_force": 15.0, "kp": 2000.0,
    "mass": {"tumbler": 0.35, "box": 0.10, "mouse": 0.10}, "mu_pad": 1.0, "mu_obj": 0.5,
    "back_mm": 100.0, "v_ready": 100.0, "v_approach": 50.0, "v_insert": 20.0, "v_close": 10.0, "v_lift": 20.0,
    "insert_max": 100.0, "lift_mm": 30.0, "hold_s": 1.0, "settle_s": 0.3,
    "f_bump": 5.0, "f_touch": 0.1, "f_grip": 2.0, "lift_ok_mm": 25.0, "dt": 0.001,
}


# ---------- 기하 ----------
def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def ang_diff180(a, b):
    d = (a - b) % 180.0
    return d - 180.0 if d > 90.0 else d


def frame_matrix(fr):
    """targets.json의 frame → 3×3 (열 = 그리퍼 x, y(닫는 축), a(손가락 축))."""
    R = np.column_stack([fr["x"], fr["y"], fr["a"]]).astype(np.float64)
    R[:, 2] /= np.linalg.norm(R[:, 2])
    R[:, 1] -= (R[:, 1] @ R[:, 2]) * R[:, 2]
    R[:, 1] /= np.linalg.norm(R[:, 1])
    R[:, 0] = np.cross(R[:, 1], R[:, 2])
    return R


def quat_of(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return q


def jaw_turn_deg(R, grip_deg):
    """턱(닫는 축)의 방위를 grip_deg에 맞추려면 세로축 둘레로 돌릴 각 (도). 작은 쪽으로 돈다."""
    az = math.degrees(math.atan2(R[1, 1], R[0, 1]))
    return -ang_diff180(az, grip_deg)


def with_contact_line(tg):
    """④ 도착 줄 대신 정답 닿음 직전 줄(p_contact)을 목표로 쓰는 사본. 그 줄이나 자세가 없으면 None."""
    pc = tg.get("p_contact")
    if not pc or "frame" not in pc or "frame" not in tg:
        return None
    out = dict(tg)
    out["p4"] = {"tcp": pc["tcp"]}
    out["frame"] = pc["frame"]
    return out


def plan_of(tg, mode="hand", par=DEFAULT, fix=()):
    """한 판의 목표점 → 재생 계획 (mm). 못 만들면 {"skip": 이유}. fix = 원인 가르기용 고침 ("jaw_pos", "height")."""
    if "frame" not in tg:
        return {"skip": tg.get("status", "목표점 없음")}
    m = tg["model"]
    if mode == "rule":
        return rule_plan(tg, par)
    R = frame_matrix(tg["frame"])
    p2, p4 = np.asarray(tg["p2"]["tcp"], dtype=np.float64), np.asarray(tg["p4"]["tcp"], dtype=np.float64)
    c3 = np.array([m["c"][0], m["c"][1], m["h"] / 2.0])
    turn = 0.0
    if mode == "grip_deg" and m["kind"] == "box":
        turn = jaw_turn_deg(R, m["grip_deg"])
        Rz = rot_z(turn)
        R = Rz @ R
        p2, p4 = c3 + Rz @ (p2 - c3), c3 + Rz @ (p4 - c3)
    a, y = R[:, 2], R[:, 1]
    for name, axis in (("jaw_pos", y), ("height", R[:, 0])):
        if name in fix:
            d = float((c3 - p4) @ axis) * axis
            p2, p4 = p2 + d, p4 + d
    insert = float(np.clip((c3 - p4) @ a, 0.0, par["insert_max"]))
    return {"R": R, "p_pre": p2 - par["back_mm"] * a, "p2": p2, "p4": p4, "p5": p4 + insert * a, "insert_mm": insert, "turn_deg": turn,
            "open_mm": min(float(m["ready_open"]), par["open_max"]), "c3": c3,
            "off_jaw_mm": float((c3 - p4) @ y), "off_x_mm": float((c3 - p4) @ R[:, 0])}


def rule_plan(tg, par=DEFAULT):
    """로봇 규칙 방식의 계획. 녹화에서 가져오는 것은 다가오는 방향(위/옆, 방위)뿐이다."""
    ap, m = tg.get("approach"), tg["model"]
    if not ap:
        return {"skip": "다가오는 방향 없음"}
    c, h, thr = np.asarray(m["c"], dtype=np.float64), float(m["h"]), float(tg["thr_mm"])
    c3 = np.array([c[0], c[1], h / 2.0])
    zt = max(h / 2.0, par["tip"] + 3.0)                         # 손가락 끝이 작업대에서 3 mm 뜨게
    snap = 0.0
    if ap["cls"] == "위":
        a = np.array([0.0, 0.0, -1.0])
        if m["kind"] == "box":
            g = math.radians(m["grip_deg"])
            y = np.array([math.cos(g), math.sin(g), 0.0])
        else:
            yh = np.asarray(tg["frame"]["y"][:2], dtype=np.float64)
            y = np.array([yh[0], yh[1], 0.0]) / np.linalg.norm(yh)
        top = np.array([c[0], c[1], h])
        p2, p4, p5 = top - 50.0 * a, top - thr * a, np.array([c[0], c[1], zt])
    else:
        v = np.asarray(ap["vec"][:2], dtype=np.float64)
        v = v / np.linalg.norm(v)
        if m["kind"] == "box":
            u = np.asarray(m["u"], dtype=np.float64)
            a2 = u if float(v @ u) >= 0.0 else -u
            ext = float(m["ha"])
            snap = math.degrees(math.acos(max(-1.0, min(1.0, float(v @ a2)))))
        else:
            a2, ext = v, float(m["r"])
        a = np.array([a2[0], a2[1], 0.0])
        y = np.array([-a2[1], a2[0], 0.0])
        mid = np.array([c[0], c[1], zt])
        p2, p4, p5 = mid - (ext + 50.0) * a, mid - (ext + thr) * a, mid
    ins = float(np.linalg.norm(p5 - p4))
    if ins > par["insert_max"]:
        p5, ins = p4 + par["insert_max"] * a, par["insert_max"]
    R = np.column_stack([np.cross(y, a), y, a])
    return {"R": R, "p_pre": p2 - par["back_mm"] * a, "p2": p2, "p4": p4, "p5": p5, "insert_mm": ins, "turn_deg": snap,
            "open_mm": min(float(m["ready_open"]), par["open_max"]), "c3": c3, "off_jaw_mm": float((c3 - p4) @ y), "off_x_mm": float((c3 - p4) @ R[:, 0])}


def span_on_jaw(m, y):
    """물체를 닫는 축 y에 눌러 본 길이 (mm). 100을 넘으면 그 방향으로는 턱이 물체를 못 낀다."""
    y = np.asarray(y, dtype=np.float64)
    if m["kind"] == "cyl":
        return float(2.0 * m["r"] * math.hypot(y[0], y[1]) + m["h"] * abs(y[2]))
    u, w = np.asarray(m["u"]), np.asarray(m["w"])
    return float(2.0 * m["ha"] * abs(y[:2] @ u) + 2.0 * m["hb"] * abs(y[:2] @ w) + m["h"] * abs(y[2]))


# ---------- 장면 ----------
def build_xml(cls, m, plan, par=DEFAULT):
    """한 판의 MJCF. 길이 m."""
    s = 0.001
    L, th, wd, tip = par["finger_len"] * s, par["finger_thick"] * s, par["finger_wide"] * s, par["tip"] * s
    px, py, pz = (v * s for v in par["palm"])
    q0 = par["open_max"] * s / 2.0
    c, h = m["c"], m["h"] * s
    if m["kind"] == "cyl":
        og = f'<geom name="obj" type="cylinder" size="{m["r"] * s:.5f} {h / 2:.5f}" mass="{par["mass"][cls]}" rgba="0.15 0.49 0.88 1"/>'
        oq = "1 0 0 0"
    else:
        og = f'<geom name="obj" type="box" size="{m["ha"] * s:.5f} {m["hb"] * s:.5f} {h / 2:.5f}" mass="{par["mass"][cls]}" rgba="0.96 0.45 0.19 1"/>'
        yaw = math.radians(m["yaw_deg"])
        oq = f"{math.cos(yaw / 2):.7f} 0 0 {math.sin(yaw / 2):.7f}"
    bp = " ".join(f"{v * s:.6f}" for v in plan["p_pre"])
    bq = " ".join(f"{v:.7f}" for v in quat_of(plan["R"]))
    zf = tip - L / 2.0                                         # 손가락 상자 가운데 (TCP 기준, 손가락 축)
    fr = f'friction="{par["mu_pad"]} 0.005 0.0001"'
    return f"""<mujoco model="pregrasp">
  <option timestep="{par["dt"]}" cone="elliptic" impratio="10" integrator="implicitfast"/>
  <visual><global offwidth="960" offheight="720"/><headlight ambient="0.5 0.5 0.5" diffuse="0.6 0.6 0.6"/></visual>
  <default><geom condim="4" friction="{par["mu_obj"]} 0.005 0.0001"/></default>
  <worldbody>
    <geom name="table" type="plane" size="0.6 0.6 0.01" rgba="0.92 0.92 0.9 1"/>
    <body name="obj" pos="{c[0] * s:.6f} {c[1] * s:.6f} {h / 2:.6f}" quat="{oq}"><freejoint name="obj"/>{og}</body>
    <body name="mocap" mocap="true" pos="{bp}" quat="{bq}"/>
    <body name="base" pos="{bp}" quat="{bq}" gravcomp="1">
      <freejoint name="base"/>
      <geom name="palm" type="box" pos="0 0 {tip - L - pz / 2:.5f}" size="{px / 2:.5f} {py / 2:.5f} {pz / 2:.5f}" mass="0.3" rgba="0.3 0.3 0.33 1" {fr}/>
      <body name="fl" gravcomp="1">
        <joint name="jl" type="slide" axis="0 1 0" range="0 {q0:.5f}" damping="20"/>
        <geom name="fl" type="box" pos="0 {th / 2:.5f} {zf:.5f}" size="{wd / 2:.5f} {th / 2:.5f} {L / 2:.5f}" mass="0.05" rgba="0.2 0.2 0.22 1" {fr}/>
      </body>
      <body name="fr" gravcomp="1">
        <joint name="jr" type="slide" axis="0 -1 0" range="0 {q0:.5f}" damping="20"/>
        <geom name="fr" type="box" pos="0 {-th / 2:.5f} {zf:.5f}" size="{wd / 2:.5f} {th / 2:.5f} {L / 2:.5f}" mass="0.05" rgba="0.2 0.2 0.22 1" {fr}/>
      </body>
    </body>
  </worldbody>
  <contact><exclude body1="base" body2="fl"/><exclude body1="base" body2="fr"/><exclude body1="fl" body2="fr"/></contact>
  <equality><weld body1="mocap" body2="base" solref="0.01 1"/></equality>
  <actuator>
    <position name="al" joint="jl" kp="{par["kp"]}" ctrlrange="0 {q0:.5f}" forcerange="-{par["finger_force"]} {par["finger_force"]}"/>
    <position name="ar" joint="jr" kp="{par["kp"]}" ctrlrange="0 {q0:.5f}" forcerange="-{par["finger_force"]} {par["finger_force"]}"/>
  </actuator>
</mujoco>"""


class Sim:
    def __init__(self, cls, m, plan, par=DEFAULT):
        self.par, self.plan, self.cls = par, plan, cls
        self.xml = build_xml(cls, m, plan, par)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        gid = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.g = {n: gid(n) for n in ("table", "obj", "palm", "fl", "fr")}
        self.grip_ids = {self.g["palm"]: "손바닥", self.g["fl"]: "손가락", self.g["fr"]: "손가락"}
        self.obj_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obj")
        self.base_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        q = plan["open_mm"] / 2000.0
        for j in ("jl", "jr"):
            self.data.qpos[self.model.joint(j).qposadr[0]] = q
        self.data.ctrl[:] = q
        self.q_cmd = q
        mujoco.mj_forward(self.model, self.data)
        self.obj0 = self.data.xpos[self.obj_body].copy()
        self.events, self.first_touch, self.t = [], None, 0.0
        self.max_shift = 0.0
        self.phase = "시작"

    # 접촉 읽기: 그리퍼–물체, 그리퍼–작업대 수직힘과 손가락 안쪽 면이 누르는 힘
    def forces(self):
        d, f6 = self.data, np.zeros(6)
        out = {"obj": 0.0, "table": 0.0, "pad_l": 0.0, "pad_r": 0.0, "parts": {}}
        ybase = d.xmat[self.base_body].reshape(3, 3)[:, 1]
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            gg = g1 if g1 in self.grip_ids else (g2 if g2 in self.grip_ids else None)
            other = g2 if gg == g1 else g1
            if gg is None or other not in (self.g["obj"], self.g["table"]):
                continue
            mujoco.mj_contactForce(self.model, d, i, f6)
            fn = float(f6[0])
            if fn <= 0.0:
                continue
            key = "obj" if other == self.g["obj"] else "table"
            out[key] += fn
            nrm = np.asarray(con.frame[:3])
            part = self.grip_ids[gg]
            if gg in (self.g["fl"], self.g["fr"]):
                inner = abs(float(nrm @ ybase)) > 0.8 and abs(float((np.asarray(con.pos) - d.xpos[self.base_body]) @ ybase)) <= self.q_now() + 0.0015
                part = "손가락 안쪽 면" if inner else "손가락 끝·바깥"
                if inner and key == "obj":
                    out["pad_l" if gg == self.g["fl"] else "pad_r"] += fn
            out["parts"][(part, key)] = out["parts"].get((part, key), 0.0) + fn
        return out

    def q_now(self):
        return float(max(self.data.qpos[self.model.joint("jl").qposadr[0]], self.data.qpos[self.model.joint("jr").qposadr[0]]))

    def open_now_mm(self):
        return 1000.0 * float(self.data.qpos[self.model.joint("jl").qposadr[0]] + self.data.qpos[self.model.joint("jr").qposadr[0]])

    def step(self):
        mujoco.mj_step(self.model, self.data)
        self.t += self.par["dt"]
        f = self.forces()
        if self.first_touch is None and f["obj"] > self.par["f_touch"]:
            part = max((k for k in f["parts"] if k[1] == "obj"), key=lambda k: f["parts"][k])[0]
            self.first_touch = {"phase": self.phase, "part": part, "t": round(self.t, 3)}
        sh = float(np.linalg.norm(self.data.xpos[self.obj_body][:2] - self.obj0[:2])) * 1000.0
        if self.phase in ("② 준비", "④ 다가가기", "⑤ 넣기"):
            self.max_shift = max(self.max_shift, sh)
        return f

    def move(self, phase, target_mm, speed):
        """mocap을 곧게 옮긴다. 부딪히면 멈춘다. 반환: 끝까지 갔나."""
        self.phase = phase
        start = self.data.mocap_pos[0].copy()
        goal = np.asarray(target_mm, dtype=np.float64) / 1000.0
        dist = float(np.linalg.norm(goal - start))
        n = max(1, int(math.ceil(dist / (speed / 1000.0) / self.par["dt"])))
        for k in range(1, n + 1):
            self.data.mocap_pos[0] = start + (goal - start) * k / n
            f = self.step()
            if f["obj"] + f["table"] > self.par["f_bump"]:
                key = max(f["parts"], key=lambda kk: f["parts"][kk])
                self.events.append({"phase": phase, "what": "부딪힘", "part": key[0], "with": "물체" if key[1] == "obj" else "작업대",
                                    "force_n": round(f["obj"] + f["table"], 1), "done_mm": round(dist * 1000.0 * k / n, 1), "of_mm": round(dist * 1000.0, 1)})
                self.data.mocap_pos[0] = self.data.xpos[self.base_body].copy()        # 힘을 풀고 그 자리에 섬
                return False
        for _ in range(int(0.1 / self.par["dt"])):
            self.step()
        return True

    def close(self):
        self.phase = "⑤ 닫기"
        dq = self.par["v_close"] / 1000.0 * self.par["dt"]
        ok_steps = 0
        while self.q_cmd > 0.0:
            self.q_cmd = max(0.0, self.q_cmd - dq)
            self.data.ctrl[:] = self.q_cmd
            f = self.step()
            ok_steps = ok_steps + 1 if (f["pad_l"] > self.par["f_grip"] and f["pad_r"] > self.par["f_grip"]) else 0
            if ok_steps * self.par["dt"] >= 0.1:
                break
        self.data.ctrl[:] = 0.0                                # 힘 한계까지 계속 조인다 (힘으로 멈춤)
        for _ in range(int(self.par["settle_s"] / self.par["dt"])):
            f = self.step()
        return f

    def obj_state(self):
        p = self.data.xpos[self.obj_body]
        zax = self.data.xmat[self.obj_body].reshape(3, 3)[:, 2]
        return {"rise_mm": float(p[2] - self.obj0[2]) * 1000.0, "shift_mm": float(np.linalg.norm(p[:2] - self.obj0[:2])) * 1000.0,
                "tilt_deg": math.degrees(math.acos(max(-1.0, min(1.0, float(zax[2])))))}

    def render(self, path, look=None):
        try:
            r = mujoco.Renderer(self.model, 720, 960)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = self.data.xpos[self.obj_body] if look is None else look
            cam.distance, cam.azimuth, cam.elevation = 0.55, 135.0, -25.0
            r.update_scene(self.data, cam)
            img = r.render()
            r.close()
            import cv2
            cv2.imencode(".png", img[:, :, ::-1])[1].tofile(path)
            return True
        except Exception as e:                                 # 그림은 덤이다. 안 되면 표만 낸다
            self.render_err = repr(e)
            return False


def reason_of(res):
    """실패 이유 한 줄 (성공이면 "")."""
    if res["lift"]:
        return ""
    bumps = [e for e in res["events"] if e["what"] == "부딪힘"]
    why = []
    b = next((e for e in bumps if e["phase"] in ("② 준비", "④ 다가가기")), None)
    if b:
        why.append(f"다가가다 {b['with']}에 부딪힘 ({b['part']}, {b['done_mm']:.0f}/{b['of_mm']:.0f} mm에서)")
    b = next((e for e in bumps if e["phase"] == "⑤ 넣기"), None)
    if b:
        why.append(f"넣다가 {b['with']}에 걸림 ({b['part']}, {b['done_mm']:.0f}/{b['of_mm']:.0f} mm에서)")
    if res["grasp"]:
        why.append("들다가 놓침")
    elif res["pad_l_n"] > 0.1 or res["pad_r_n"] > 0.1:
        why.append("닫았는데 한쪽만 물체를 누름")
    else:
        why.append("닫았는데 손가락 사이에 물체가 없음")
    if res["span_on_jaw_mm"] > res["open_max_mm"]:
        why.append(f"턱 방향 물체 폭 {res['span_on_jaw_mm']:.0f} mm > {res['open_max_mm']:.0f}")
    if res["tilt_deg"] > 20.0:
        why.append("물체 넘어짐")
    elif res["max_shift_mm"] > 10.0:
        why.append(f"닫기 전에 물체가 {res['max_shift_mm']:.0f} mm 밀림")
    return " · ".join(why)


def replay(tg, mode="hand", par=DEFAULT, shot=None, offset_mm=0.0, offset_xy=None, fix=()):
    """한 판을 한 방식으로 재생. offset_mm = 물체를 (로봇이 아는 자리에서) 턱 방향으로 옮겨 놓는 양.
    offset_xy = 물체를 평면 좌표 (ex, ey)로 옮겨 놓는 2D 벡터 (mm). fix = 원인 가르기용 고침. 결과 dict."""
    base = {"take": tg["take"], "trial": tg["trial"], "cls": tg["cls"], "pose": tg.get("pose"), "mode": mode, "robot_cant_mvp1": tg.get("robot_cant_mvp1", False),
            "open_max_mm": par["open_max"], "offset_mm": offset_mm, "approach_cls": (tg.get("approach") or {}).get("cls"), "approach_src": (tg.get("approach") or {}).get("src")}
    base["fix"] = "+".join(fix)
    plan = plan_of(tg, mode, par, fix)
    if "skip" in plan:
        return {**base, "ran": False, "touch": None, "grasp": None, "lift": None, "reason": plan["skip"]}
    m = tg["model"]
    m_true = dict(m)
    if offset_mm:
        yh = plan["R"][:2, 1] / max(float(np.linalg.norm(plan["R"][:2, 1])), 1e-9)
        m_true["c"] = [m["c"][0] + offset_mm * yh[0], m["c"][1] + offset_mm * yh[1]]
    if offset_xy is not None:
        m_true["c"] = [m_true["c"][0] + float(offset_xy[0]), m_true["c"][1] + float(offset_xy[1])]
        base["offset_xy"] = [round(float(offset_xy[0]), 1), round(float(offset_xy[1]), 1)]
    sim = Sim(tg["cls"], m_true, plan, par)
    res = {**base, "ran": True, "turn_deg": round(plan["turn_deg"], 1), "open_mm": plan["open_mm"], "insert_mm": round(plan["insert_mm"], 1),
           "off_jaw_mm": round(plan["off_jaw_mm"], 1), "off_x_mm": round(plan["off_x_mm"], 1),
           "span_on_jaw_mm": round(span_on_jaw(m, plan["R"][:, 1]), 1), "finger_down_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, -plan["R"][2, 2])))), 1)}
    f0 = sim.forces()
    res["start_overlap"] = bool(f0["obj"] + f0["table"] > 0.0 or any(sim.data.contact[i].dist < -0.002 for i in range(sim.data.ncon)))
    sim.phase = "시작"
    for _ in range(int(0.2 / par["dt"])):
        sim.step()
    ok = sim.move("② 준비", plan["p2"], par["v_ready"])
    ok = ok and sim.move("④ 다가가기", plan["p4"], par["v_approach"])
    res["reached_p4"] = bool(ok)
    ok = ok and sim.move("⑤ 넣기", plan["p5"], par["v_insert"])
    res["reached_p5"] = bool(ok)
    before = sim.obj_state()
    f = sim.close()
    res.update({"pad_l_n": round(f["pad_l"], 1), "pad_r_n": round(f["pad_r"], 1), "closed_open_mm": round(sim.open_now_mm(), 1),
                "grasp": bool(f["pad_l"] > par["f_grip"] and f["pad_r"] > par["f_grip"])})
    if shot:
        res["shot_close"] = sim.render(shot + "_close.png")
    sim.phase = "⑥ 들기"
    start = sim.data.mocap_pos[0].copy()
    n = int(par["lift_mm"] / par["v_lift"] / par["dt"])
    for k in range(1, n + 1):
        sim.data.mocap_pos[0] = start + np.array([0.0, 0.0, par["lift_mm"] / 1000.0]) * k / n
        sim.step()
    for _ in range(int(par["hold_s"] / par["dt"])):
        f = sim.step()
    st = sim.obj_state()
    res.update({"rise_mm": round(st["rise_mm"], 1), "tilt_deg": round(max(st["tilt_deg"], before["tilt_deg"]), 1), "max_shift_mm": round(sim.max_shift, 1),
                "lift": bool(f["pad_l"] > par["f_grip"] and f["pad_r"] > par["f_grip"] and st["rise_mm"] > par["lift_ok_mm"]),
                "touch": sim.first_touch is not None, "first_touch": sim.first_touch, "events": sim.events})
    if shot:
        res["shot_lift"] = sim.render(shot + "_lift.png")
        if not res["shot_lift"]:
            res["render_err"] = getattr(sim, "render_err", "")
    res["reason"] = reason_of(res)
    return res


def palm_table(r):
    return any(e["what"] == "부딪힘" and e["part"] == "손바닥" and e["with"] == "작업대" for e in (r.get("events") or []))


def center_diff(tg):
    """두 중심 추정의 차 (r2 − 옆면 점)를 ③ 로봇 규칙의 턱 방향·손가락 축 방향으로 나눈다. (2D 벡터, 턱 성분, 손가락 축 성분, 한쪽 여유)"""
    m = tg["model"]
    if "c_r2" not in m:
        return None
    plan = plan_of(tg, "rule")
    if "skip" in plan:
        return None
    d = np.array([m["c_r2"][0] - m["c"][0], m["c_r2"][1] - m["c"][1], 0.0])
    return d[:2], float(d @ plan["R"][:, 1]), float(d @ plan["R"][:, 2]), (plan["open_mm"] - m["close"]) / 2.0


def extra_runs(T, say):
    """1차 검수 뒤 덧붙인 재생. (줄 목록, 모음 dict)"""
    takes, rows, summ = T["takes"], [], {}
    lifts = lambda rs: [r["trial"] for r in rs if r["lift"]]

    def run(set_, label, fn):
        rs = []
        for tg in takes:
            r = fn(tg)
            if r is not None:
                r["set"], r["label"] = set_, label
                rs.append(r)
        rows.extend(rs)
        return rs

    # 1) 원인 가르기 (hand에서 한 가지씩)
    say("[원인 가르기] ① 손 자세 그대로에서 한 가지씩 고침 · 들림 / 손바닥이 작업대에 부딪힌 판 / 턱 방향 물체 폭 > 100인 판")
    summ["cause"] = {}
    for label, mode, fix in (("고침 없음 (①)", "hand", ()), ("턱 쪽 위치만", "hand", ("jaw_pos",)), ("높이만", "hand", ("height",)), ("높이 + 턱 쪽 위치", "hand", ("height", "jaw_pos")),
                             ("높이 + 턱 쪽 위치 + 턱 grip_deg", "grip_deg", ("height", "jaw_pos"))):
        rs = run("cause", label, lambda tg: replay(tg, mode, fix=fix))
        nc = [r for r in rs if not r["robot_cant_mvp1"]]
        summ["cause"][label] = {"lift": len(lifts(rs)), "lift_trials": lifts(rs), "lift_wo_cant": len(lifts(nc)), "palm_table": sum(1 for r in rs if palm_table(r)),
                                "span_over": sum(1 for r in rs if r["ran"] and r["span_on_jaw_mm"] > r["open_max_mm"]), "touch": sum(1 for r in rs if r["touch"]), "grasp": sum(1 for r in rs if r["grasp"])}
        c = summ["cause"][label]
        say(f"    {label}: 들림 {c['lift']}/15 ({', '.join(c['lift_trials']) or '없음'}), D19 빼면 {c['lift_wo_cant']}/14 · 닿음 {c['touch']} 잡음 {c['grasp']} · 손바닥–작업대 {c['palm_table']}판 · 폭 > 100 {c['span_over']}판")
    # 2) 두 중심 추정의 차이를 2D로 넣음 (로봇 규칙)
    cd = {tg["trial"]: center_diff(tg) for tg in takes}
    jaw = [abs(v[1]) for v in cd.values() if v]
    over = [k for k, v in cd.items() if v and abs(v[1]) > v[3]]
    say(f"[두 중심 추정의 차이 (r2 − 옆면 점)] 크기 {min(np.linalg.norm(v[0]) for v in cd.values() if v):.1f}~{max(np.linalg.norm(v[0]) for v in cd.values() if v):.1f} mm"
        f" · ③ 턱 방향 성분 |값| 중앙 {np.median(jaw):.1f}, 최대 {max(jaw):.1f} mm · 손가락 축 성분 |값| 최대 {max(abs(v[2]) for v in cd.values() if v):.1f} mm · 턱 성분이 한쪽 여유를 넘는 판 {len(over)}/15: {', '.join(over)}")
    for k, v in cd.items():
        if v:
            say(f"    {k}: 차 ({v[0][0]:+.1f}, {v[0][1]:+.1f}) 턱 {v[1]:+.1f} 손가락 축 {v[2]:+.1f} 여유 {v[3]:.1f}" + (" ← 넘음" if abs(v[1]) > v[3] else ""))
    summ["center_diff"] = {"jaw_abs_median": round(float(np.median(jaw)), 1), "jaw_abs_max": round(max(jaw), 1), "over_margin": over,
                           "by_trial": {k: {"dxy": [round(float(x), 1) for x in v[0]], "jaw": round(v[1], 1), "axis": round(v[2], 1), "margin": v[3]} for k, v in cd.items() if v}}
    summ["offset2d"] = {}
    for label, sgn in (("물체를 r2 중심에 둠", 1.0), ("반대 방향", -1.0)):
        rs = run("offset2d", label, lambda tg: None if not cd[tg["trial"]] else replay(tg, "rule", offset_xy=sgn * cd[tg["trial"]][0]))
        nc = [r for r in rs if not r["robot_cant_mvp1"]]
        summ["offset2d"][label] = {"lift": len(lifts(rs)), "lift_wo_cant": len(lifts(nc)), "fail_trials": [r["trial"] for r in rs if not r["lift"]]}
        say(f"[로봇 규칙 · 2D 어긋남 · {label}] 들림 {len(lifts(rs))}/{len(rs)}, D19 빼면 {len(lifts(nc))}/{len(nc)} · 못 든 판: " + ", ".join(f"{r['trial']}({r['reason'][:40]})" for r in rs if not r["lift"]))
    # 3) 가정 민감도 (로봇 규칙, 턱 방향 어긋남)
    say("[가정 민감도 · 로봇 규칙] 어긋남 0 / 5 / 10 / 15 mm에서 들림")
    summ["assume"] = {}
    variants = (("노트 값", DEFAULT, 1.0), ("물체–작업대 마찰 0.3", {**DEFAULT, "mu_obj": 0.3}, 1.0), ("물체–작업대 마찰 0.8", {**DEFAULT, "mu_obj": 0.8}, 1.0),
                ("물체 질량 ×3", {**DEFAULT, "mass": {k: 3.0 * v for k, v in DEFAULT["mass"].items()}}, 1.0), ("손가락 마찰 0.5", {**DEFAULT, "mu_pad": 0.5}, 1.0),
                ("손가락 힘 8 N", {**DEFAULT, "finger_force": 8.0}, 1.0), ("반대쪽(−)으로 옮김", DEFAULT, -1.0))
    for label, par, sgn in variants:
        cnt = []
        for off in (0.0, 5.0, 10.0, 15.0):
            rs = run("assume", f"{label} · {sgn * off:+.0f} mm", lambda tg: replay(tg, "rule", par=par, offset_mm=sgn * off))
            cnt.append(len(lifts(rs)))
        summ["assume"][label] = cnt
        say(f"    {label}: " + " / ".join(str(c) for c in cnt))
    # 4) 정답 닿음 직전 줄로 ①·② 다시
    summ["contact_line"] = {}
    ct = [tg for tg in takes if with_contact_line(tg)]
    above = [tg["p_contact"]["tcp"][2] - tg["model"]["h"] for tg in ct]
    fd = [tg["p_contact"]["frame"]["finger_down_deg"] for tg in ct]
    bg = [tg["p_contact"]["before_gt_s"] for tg in ct]
    say(f"[정답 닿음 직전 줄] 판 {len(ct)} · 닿음 {min(bg):.2f}~{max(bg):.2f}초 전 · TCP가 모형 윗면보다 위인 판 {sum(1 for v in above if v > 0)}/{len(ct)}"
        f" ({min(v for v in above if v > 0):+.1f}~{max(above):+.1f} mm) · 손가락 축 아래로 {min(fd)}°~{max(fd)}°")
    for label, mode in (("① 손 자세 그대로", "hand"), ("② 턱만 grip_deg", "grip_deg")):
        rs = run("contact_line", label, lambda tg: None if (not with_contact_line(tg) or (mode == "grip_deg" and tg["cls"] == "tumbler")) else replay(with_contact_line(tg), mode))
        summ["contact_line"][label] = {"n": len(rs), "lift": len(lifts(rs)), "lift_trials": lifts(rs), "touch": sum(1 for r in rs if r["touch"]), "grasp": sum(1 for r in rs if r["grasp"])}
        say(f"    {label}: 들림 {len(lifts(rs))}/{len(rs)} ({', '.join(lifts(rs)) or '없음'}) · 닿음 {sum(1 for r in rs if r['touch'])} 잡음 {sum(1 for r in rs if r['grasp'])}")
    return rows, summ


def tally(rows):
    ran = [r for r in rows if r["ran"]]
    return {"takes": len(rows), "ran": len(ran), "touch": sum(1 for r in ran if r["touch"]), "grasp": sum(1 for r in ran if r["grasp"]),
            "lift": sum(1 for r in ran if r["lift"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-shots", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with io.open(a.targets, encoding="utf-8") as f:
        T = json.load(f)
    log = io.StringIO()

    def say(*s):
        line = " ".join(str(x) for x in s)
        print(line)
        log.write(line + "\n")

    say(f"기준 기획 {PLAN_SHA1} · mujoco {mujoco.__version__} · 목표점 {os.path.basename(a.targets)} ({T['variant']}, 문턱 {T['thr_mm']:.0f} mm) · 판 {len(T['takes'])}")
    rows = []
    shots = None if a.no_shots else os.path.join(a.out, "shots")
    if shots:
        os.makedirs(shots, exist_ok=True)
    for mode in MODES:
        for tg in T["takes"]:
            if mode == "grip_deg" and tg["cls"] == "tumbler":
                r = dict(next(x for x in rows if x["mode"] == "hand" and x["take"] == tg["take"]))
                r["mode"], r["same_as_hand"] = mode, True
            else:
                r = replay(tg, mode, shot=None if not shots else os.path.join(shots, f"{tg['trial']}_{mode}"))
            rows.append(r)
            mark = lambda v: "-" if v is None else ("O" if v else "X")
            say(f"[{MODE_KO[mode]}] {r['trial']} {KO[r['cls']]}{'' if not r.get('pose') else ' ' + r['pose']}: 닿음 {mark(r['touch'])} 잡음 {mark(r['grasp'])} 들림 {mark(r['lift'])}"
                + ("" if not r["ran"] else f" · 벌림 {r['open_mm']:.0f} 넣기 {r['insert_mm']} 턱 쪽 어긋남 {r['off_jaw_mm']:+.1f} 턱 방향 폭 {r['span_on_jaw_mm']} 돌림 {r['turn_deg']}°"
                   f" · 닫힌 벌림 {r['closed_open_mm']} 누름 {r['pad_l_n']}/{r['pad_r_n']} N 오름 {r['rise_mm']} 밀림 {r['max_shift_mm']}")
                + ("" if mode != "rule" else f" · 방향 {r['approach_cls']} [{r['approach_src']}]")
                + ("" if not r["ran"] or r["reached_p5"] or not r["reached_p4"] else " · 넣기 중 멈춤")
                + (" · [못 잡는 방향 표시 판]" if r["robot_cant_mvp1"] else "") + ("" if not r["reason"] else f" · {r['reason']}"))
    # 로봇 규칙 방식: 물체를 턱 방향으로 옮겨 놓고 다시 (얼마나 어긋나도 잡히나)
    srows = [dict(r) for r in rows if r["mode"] == "rule"]
    for off in OFFSETS_MM[1:]:
        srows += [replay(tg, "rule", offset_mm=off) for tg in T["takes"]]
    say("[로봇 규칙 · 물체를 턱 방향으로 옮김] 판마다 들림 (O/X), 어긋남 " + " / ".join(f"{o:.0f}" for o in OFFSETS_MM) + " mm")
    for tg in T["takes"]:
        rs = [next(r for r in srows if r["take"] == tg["take"] and r["offset_mm"] == o) for o in OFFSETS_MM]
        say(f"    {tg['trial']} {KO[tg['cls']]}{'' if not tg.get('pose') else ' ' + tg['pose']} ({rs[0].get('approach_cls')}, 벌림 {rs[0].get('open_mm')}, 여유 한쪽 {(rs[0].get('open_mm', 0) - tg['model']['close']) / 2:.1f}): "
            + " ".join("-" if r["lift"] is None else ("O" if r["lift"] else "X") for r in rs)
            + " · " + " | ".join(f"{r['offset_mm']:.0f}: {r['reason']}" for r in rs if r["reason"]))
    for o in OFFSETS_MM:
        rs = [r for r in srows if r["offset_mm"] == o]
        t, t2 = tally(rs), tally([r for r in rs if not r["robot_cant_mvp1"]])
        say(f"    어긋남 {o:.0f} mm: 들림 {t['lift']}/{t['takes']} (잡음 {t['grasp']}, 닿음 {t['touch']}) · D19 뺀 {t2['takes']}판: 들림 {t2['lift']}")
    extra, xsum = extra_runs(T, say)
    cols = ["mode", "offset_mm", "approach_cls", "approach_src", "trial", "take", "cls", "pose", "robot_cant_mvp1", "ran", "touch", "grasp", "lift", "reason", "turn_deg", "open_mm", "insert_mm", "off_jaw_mm", "off_x_mm",
            "span_on_jaw_mm", "finger_down_deg", "reached_p4", "reached_p5", "closed_open_mm", "pad_l_n", "pad_r_n", "rise_mm", "tilt_deg", "max_shift_mm", "start_overlap",
            "first_touch", "events", "same_as_hand"]
    with io.open(os.path.join(a.out, "replay_by_take.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows + [x for x in srows if x["offset_mm"]]:
            w.writerow(["" if r.get(c) is None else (json.dumps(r[c], ensure_ascii=False) if isinstance(r[c], (dict, list)) else (int(r[c]) if isinstance(r[c], bool) else r[c])) for c in cols])
    xcols = ["set", "label"] + cols + ["fix", "offset_xy"]
    with io.open(os.path.join(a.out, "replay_extra.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(xcols)
        for r in extra:
            w.writerow(["" if r.get(c) is None else (json.dumps(r[c], ensure_ascii=False) if isinstance(r[c], (dict, list)) else (int(r[c]) if isinstance(r[c], bool) else r[c])) for c in xcols])
    summ = {"extra": xsum, "plan_sha1": PLAN_SHA1, "mujoco": mujoco.__version__, "params": {k: v for k, v in DEFAULT.items()}, "by_mode": {},
            "rule_by_offset": {f"{o:.0f}": {"all": tally([r for r in srows if r["offset_mm"] == o]),
                                            "without_cant": tally([r for r in srows if r["offset_mm"] == o and not r["robot_cant_mvp1"]]),
                                            "lift_trials": [r["trial"] for r in srows if r["offset_mm"] == o and r["lift"]]} for o in OFFSETS_MM}}
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode]
        summ["by_mode"][mode] = {"all": tally(rs), "without_cant": tally([r for r in rs if not r["robot_cant_mvp1"]]),
                                 "by_cls": {k: tally([r for r in rs if (r["cls"] + ("" if not r.get("pose") else " " + r["pose"])) == k])
                                            for k in sorted({r["cls"] + ("" if not r.get("pose") else " " + r["pose"]) for r in rs})}}
        t, t2 = summ["by_mode"][mode]["all"], summ["by_mode"][mode]["without_cant"]
        say(f"[모음 · {MODE_KO[mode]}] 판 {t['takes']} (재생 {t['ran']}): 닿음 {t['touch']}, 잡음 {t['grasp']}, 들림 {t['lift']} · D19(못 잡는 방향 표시) 뺀 {t2['takes']}판: 닿음 {t2['touch']}, 잡음 {t2['grasp']}, 들림 {t2['lift']}")
        for k, v in summ["by_mode"][mode]["by_cls"].items():
            say(f"    {k}: 판 {v['takes']} 닿음 {v['touch']} 잡음 {v['grasp']} 들림 {v['lift']}")
    with io.open(os.path.join(a.out, "replay_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    with io.open(os.path.join(a.out, "replay_log.txt"), "w", encoding="utf-8") as f:
        f.write(log.getvalue())


if __name__ == "__main__":
    main()

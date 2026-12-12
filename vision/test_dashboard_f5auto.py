"""F5 대상·기준 자동 다시 잡기 시험. flask·카메라 없이 dashboard.py와 실제 f45.F5StateMachine으로 본다.
쓰기: python test_dashboard_f5auto.py   (DASH_DIR=dashboard.py가 있는 폴더, 없으면 이 파일 옆)"""
import os, sys, types, threading, time
import numpy as np
fl = types.ModuleType("flask")
for n in ("Flask", "Response", "abort", "jsonify", "request", "send_from_directory"):
    setattr(fl, n, object)
sys.modules["flask"] = fl


class _Fake:
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self

    def __call__(self, *a, **k):
        return self


try:
    if os.environ.get("FAKE_RS"):
        raise ImportError("FAKE_RS")
    import pyrealsense2  # noqa: F401
except ImportError:
    fake = types.ModuleType("pyrealsense2")
    fake.__getattr__ = lambda name: _Fake()
    sys.modules["pyrealsense2"] = fake
sys.path.insert(0, os.environ.get("DASH_DIR") or os.path.dirname(os.path.abspath(__file__)))
import dashboard as d
import f45

K = (600.0, 600.0, 320.0, 240.0)
DT = 1.0 / 15.0
W, H = 640, 480


def obj(cls, cx=320, cy=240, w=80, h=120, z=700.0, conf=0.8):
    box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    return {"cls": cls, "conf": conf, "box": box, "u": cx, "v": cy, "z_mm": z, "zero": False,
            "xyz": [(cx - K[2]) * z / K[0], (cy - K[3]) * z / K[1], z]}


def hand(u, v):
    """손 21점을 (u, v) 둘레 작은 원에 둔다."""
    return [(u + 12 * np.cos(i), v + 12 * np.sin(i)) for i in range(21)]


def scene(objs, hand_uv, hand_z, blobs=()):
    """blobs: [(box, z_mm)] 검출에는 안 잡히지만 깊이 그림에는 있는 것 (추적이 끊긴 손, 검출이 빠진 물체)."""
    depth = np.full((H, W), 900.0, dtype=np.float32)          # 작업대
    for o in objs:
        b = [int(x) for x in o["box"]]
        depth[b[1]:b[3], b[0]:b[2]] = o["z_mm"]
    for bb, z in blobs:
        b = [int(x) for x in bb]
        depth[b[1]:b[3], b[0]:b[2]] = z
    lms = None
    if hand_uv is not None:
        u, v = hand_uv
        depth[max(int(v) - 20, 0):int(v) + 20, max(int(u) - 20, 0):int(u) + 20] = hand_z
        lms = hand(u, v)
    return depth, lms


class Rig:
    """실제 F5StateMachine + Engine.f5_auto_step (카메라·모델 없음)."""

    def __init__(self, auto=True, rec=None):
        e = d.Engine.__new__(d.Engine)
        e.lock = threading.Lock(); e.rec = rec; e.message = ""; e.notice = None; e.last_change = {"by": "시작", "what": ""}
        e.f5 = f45.F5StateMachine(mode="E2"); e.f5_auto = auto; e.f5_autotarget = d.F5AutoTarget()
        self.e = e; self.t = 100.0; self.n = 0; self.msgs = []; self.passed = []

    def run(self, secs, objs, hand_uv=None, hand_z=700.0, sel_cls=None, blobs=(), no_depth=False):
        """secs초 동안 같은 장면을 넣는다. hand_uv가 있으면 그 자리에 깊이 hand_z(mm)인 손."""
        res = None
        for _ in range(int(round(secs / DT))):
            depth, lms = scene(objs, hand_uv, hand_z, blobs)
            sel = next((i for i, o in enumerate(objs) if o["cls"] == sel_cls), None) if sel_cls else None
            self.e.message = ""
            f5_sel = self.e.f5_auto_step(objs, lms is not None, self.t, K[0], sel, None if no_depth else depth)
            if self.e.message and (not self.msgs or self.msgs[-1] != self.e.message):
                self.msgs.append(self.e.message)
            self.passed.append(f5_sel)
            res = self.e.f5.step(objs, lms, depth, K, None, self.t * 1000.0, is_new_hand=True, frame_idx=self.n, preferred_idx=f5_sel)
            self.t += DT; self.n += 1
        return res

    @property
    def f5(self):
        return self.e.f5


def ref_cls(r):
    return r.f5.ref["cls"] if r.f5.ref else None


def ref_cx(r):
    return (r.f5.ref["box"][0] + r.f5.ref["box"][2]) / 2


BOX = dict(cx=420, w=140, h=90)

# 0. 지금 문제 다시 내기: 자동이 꺼져 있으면 텀블러를 치우고 상자를 놓아도 대상·기준이 텀블러에 머문다
r = Rig(auto=False)
r.run(2.0, [obj("tumbler")]); assert ref_cls(r) == "tumbler"
r.run(5.0, [obj("box", **BOX)])
assert r.f5.selector.locked_cls == "tumbler" and ref_cls(r) == "tumbler" and not r.msgs
print("PASS 0 자동 끔: 텀블러를 치우고 상자를 5초 놓아도 대상·기준이 텀블러 그대로 (지금 문제 그대로)")

# 1. 자동 켬: 잠긴 물체가 1초 안 보이고 다른 물체가 1초 보이면 대상을 바꾸고 기준을 새로 잡는다
r = Rig()
r.run(2.0, [obj("tumbler")]); assert ref_cls(r) == "tumbler"
r.run(0.8, [obj("box", **BOX)])
assert r.f5.selector.locked_cls == "tumbler" and not r.msgs, "1초가 안 됐는데 바꿈"
r.run(0.4, [obj("box", **BOX)])
assert r.f5.selector.locked_cls == "box" and r.msgs == ["대상 자동 변경: 텀블러 → 상자"], (r.f5.selector.locked_cls, r.msgs)
assert r.e.last_change["by"] == "자동" and r.e.last_change["what"] == r.msgs[0] and r.e.notice["text"] == r.msgs[0]
r.run(0.8, [obj("box", **BOX)])
assert ref_cls(r) == "box" and r.f5.state == "없음" and abs(r.f5.ref["z"] - 700.0) < 1, r.f5.ref
assert len(r.msgs) == 1, r.msgs
print("PASS 1 자동 켬: 0.8초에는 그대로, 1.2초 안에 '대상 자동 변경: 텀블러 → 상자', 그 뒤 0.8초 안에 상자로 새 기준. 알림·마지막 설정 변경에 남음")

# 1b. 잠깐 빠진 것(0.5초)이나 대상이 그대로 보이는 동안에는 바꾸지 않는다
r = Rig()
r.run(2.0, [obj("tumbler")])
r.run(0.5, [obj("box", cx=480)]); r.run(3.0, [obj("tumbler"), obj("box", cx=480, conf=0.95)])
assert r.f5.selector.locked_cls == "tumbler" and ref_cls(r) == "tumbler" and not r.msgs, r.msgs
print("PASS 1b 대상이 0.5초만 빠졌다 돌아오거나, 대상이 보이는 채 점수 높은 다른 물체가 옆에 있어도 바꾸지 않음")

# 1c. 손이 화면에 있으면 바꾸지 않는다. 손이 나가고 1초 뒤에 바꾼다
r = Rig()
r.run(2.0, [obj("tumbler")])
r.run(3.0, [obj("box", **BOX)], hand_uv=(80, 400), hand_z=650.0)
assert r.f5.seen_hand, "시험용 손이 F4에 잡히지 않음"
assert r.f5.selector.locked_cls == "tumbler" and not r.msgs, r.msgs
r.run(0.8, [obj("box", **BOX)]); assert r.f5.selector.locked_cls == "tumbler"
r.run(0.4, [obj("box", **BOX)]); assert r.f5.selector.locked_cls == "box", r.msgs
print("PASS 1c 손이 화면에 있는 3초 동안은 그대로, 손이 나가고 1초 뒤에 바꿈")

# 2. 잡고 있는 중(접촉·잡기·들기·내려놓음)과 접근·놓기에는 절대 바꾸지 않는다 (상태를 직접 넣어 본다)
for st in ("접근", "접촉", "잡기", "들기", "내려놓음", "놓기"):
    r = Rig()
    r.run(2.0, [obj("tumbler")])
    ref0 = dict(r.f5.ref)
    r.f5.state = st
    a = r.e.f5_autotarget
    for k in range(60):   # 4초 동안 상자(와 마우스)만 보임, 손 없음
        assert not a.update(r.f5, [obj("box", **BOX)], False, r.t + k * DT, K[0], None), st
        assert not a.update(r.f5, [obj("box", **BOX), obj("mouse", cx=100)], False, r.t + k * DT, K[0], "mouse"), st
    assert r.f5.state == st and r.f5.selector.locked_cls == "tumbler" and r.f5.ref == ref0, st
    assert r.e.f5_auto_step([obj("box", **BOX), obj("mouse", cx=100)], False, r.t + 5, K[0], 1) is None   # 고른 물체도 넘기지 않는다
    assert r.f5.state == st and r.f5.selector.locked_cls == "tumbler" and r.f5.ref == ref0, st
for extra in ("hide", "cur_event", "pend"):
    r = Rig(); r.run(2.0, [obj("tumbler")]); ref0 = dict(r.f5.ref); setattr(r.f5, extra, {"x": 1})
    a = r.e.f5_autotarget
    assert all(not a.update(r.f5, [obj("box", **BOX)], False, r.t + k * DT, K[0], None) for k in range(60)), extra
    assert r.f5.selector.locked_cls == "tumbler" and r.f5.ref == ref0
print("PASS 2 접근·접촉·잡기·들기·내려놓음·놓기 6상태와 손 숨음·잡기 사건·대기 전이 중에는 4초 동안 대상·기준·상태가 그대로, 고른 물체도 넘기지 않음")


# 3. 손이 물체 가까이에서 사라진 뒤 물체가 옮겨짐: 자동 끔이면 기준이 옛 자리에 머물고, 켬이면 새로 잡고 알린다
def near_then_move(auto):
    r = Rig(auto=auto)
    r.run(2.0, [obj("tumbler")])
    r.f5.state_before = r.f5.state
    r.run(0.14, [obj("tumbler")], hand_uv=(215, 240), hand_z=700.0)      # 손이 15cm 안에 2프레임 보였다가 사라짐
    assert r.f5.seen_hand and r.f5.last_hand_far_15 is False, (r.f5.seen_hand, r.f5.last_hand_far_15)
    r.run(4.0, [obj("tumbler", cx=450)])                                 # 물체는 15cm 옆으로 옮겨져 있음
    return r


r = near_then_move(False)
assert r.f5.state == "없음" and abs(ref_cx(r) - 320) < 1 and not r.msgs, (r.f5.state, ref_cx(r), r.msgs)
r = near_then_move(True)
assert r.f5.state == "없음" and abs(ref_cx(r) - 450) < 1, (r.f5.state, r.f5.ref)
assert len(r.msgs) == 1 and r.msgs[0].startswith("기준 다시 잡음: 텀블러 (15.") and r.msgs[0].endswith("cm 옮겨짐)"), r.msgs
assert not r.f5.dist_hist and not r.f5.pinch_hist, "풀어 줄 때 옛 거리·손가락 기록을 비워야 함"
print("PASS 3 손이 가까이에서 사라지고 물체가 15cm 옮겨짐: 자동 끔이면 기준이 옛 자리, 켬이면 새 자리로 잡고 '" + r.msgs[0] + "' 한 번. 옛 거리 기록 비움")

# 3b. 가만히 있는 물체의 작은 흔들림(7mm)과 그대로인 기준은 알리지 않는다. 높이·크기 변화는 알린다
r = Rig(); r.run(2.0, [obj("tumbler")]); r.run(2.0, [obj("tumbler", cx=323, z=704.0)]); r.run(2.0, [obj("tumbler", cx=320)])
assert not r.msgs, r.msgs
a = d.F5AutoTarget()
f = types.SimpleNamespace(state="없음", hide=None, cur_event=None, pend=None, last_hand_t=None, seen_hand=False, last_hand_far_15=None,
                          selector=types.SimpleNamespace(locked_cls="tumbler"),
                          ref={"cls": "tumbler", "z": 700.0, "h": 180.0, "area": 9600.0, "box": [280, 180, 360, 300]})
assert a.update(f, [obj("tumbler")], False, 1.0, K[0]) == []
f.ref = dict(f.ref, h=90.0); assert a.update(f, [obj("tumbler")], False, 1.1, K[0]) == ["기준 다시 잡음: 텀블러 (높이 9.0cm 바뀜)"]
f.ref = dict(f.ref, area=9600.0 * 0.8); assert a.update(f, [obj("tumbler")], False, 1.2, K[0]) == ["기준 다시 잡음: 텀블러 (크기 바뀜)"]
f.ref = dict(f.ref, z=725.0); assert a.update(f, [obj("tumbler")], False, 1.3, K[0]) == []          # 25mm는 30mm 아래
f.ref = dict(f.ref, z=735.0); assert a.update(f, [obj("tumbler")], False, 1.4, K[0]) == ["기준 다시 잡음: 텀블러 (3.5cm 옮겨짐)"]
f.ref = dict(f.ref, h=float("nan")); assert a.update(f, [obj("tumbler")], False, 1.5, K[0]) == []   # 높이를 못 재면 높이로는 알리지 않음
print("PASS 3b 7mm 흔들림·25mm 차이는 알리지 않고, 35mm 옮김·높이 9cm·넓이 0.8배는 한 번씩 알림")

# 4. 화면에서 고른 물체: 손이 화면 밖이고 쉬는 상태면 고른 물체로 대상·기준을 바꾼다. 손이 있으면 손이 나갈 때까지 기다린다
two = [obj("tumbler"), obj("box", cx=480, w=140, h=90)]
r = Rig(); r.run(2.0, two); assert ref_cls(r) == "tumbler"
r.run(1.0, two, sel_cls="box")
assert r.f5.selector.locked_cls == "box" and ref_cls(r) == "box" and r.msgs == ["대상 변경 (화면에서 고름): 텀블러 → 상자"], r.msgs
r = Rig(); r.run(2.0, two)
r.run(2.0, two, hand_uv=(80, 400), hand_z=650.0, sel_cls="box")
assert r.f5.seen_hand and r.f5.selector.locked_cls == "tumbler" and ref_cls(r) == "tumbler" and set(r.passed[-30:]) == {None}
assert r.msgs == ["손을 화면 밖으로 빼면 대상을 상자로 바꿉니다 (지금 대상: 텀블러, 잡는 중에는 바꾸지 않음)"], r.msgs
r.run(1.8, two, sel_cls="box"); assert r.f5.selector.locked_cls == "box" and ref_cls(r) == "box", r.msgs
assert r.msgs[-1] == "대상 변경 (화면에서 고름): 텀블러 → 상자", r.msgs
r = Rig(); r.run(2.0, two); r.run(1.0, two, sel_cls="tumbler"); assert set(r.passed[-15:]) == {0} and not r.msgs    # 같은 물체를 고르면 전과 같이 넘김
print("PASS 4 고른 물체가 잠긴 물체와 다르면: 손이 없을 때는 곧바로 바꿈, 손이 있으면 넘기지 않고 '손을 화면 밖으로 빼면 대상을 상자로 바꿉니다' 한 줄을 내고 기다렸다가 손이 나간 뒤 바꿈. 같은 물체면 전과 같음")

# 5. 녹화가 걸려 있으면(준비·카운트다운·녹화 중) 새 규칙은 아무것도 하지 않는다: 같은 입력에 새 규칙 없는 F5와 프레임마다 같다
for rec in ({"started": False}, {"started": True}):
    r = Rig(rec=rec); plain = f45.F5StateMachine(mode="E2"); t = 100.0; n = 0
    seq = [(2.0, [obj("tumbler")], None, None), (0.4, [obj("tumbler")], (215, 240), None), (5.0, [obj("box", **BOX)], None, None),
           (2.0, two, None, "box"), (2.0, two, (80, 400), "tumbler")]
    for secs, objs, hv, sc in seq:
        for _ in range(int(round(secs / DT))):
            a = r.run(DT, objs, hand_uv=hv, sel_cls=sc, blobs=[([300, 220, 340, 260], 660.0)] if n % 40 < 20 else ())
            depth, lms = scene(objs, hv, 700.0, [([300, 220, 340, 260], 660.0)] if n % 40 < 20 else ())
            sel = next((i for i, o in enumerate(objs) if o["cls"] == sc), None) if sc else None
            b = plain.step(objs, lms, depth, K, None, t * 1000.0, is_new_hand=True, frame_idx=n, preferred_idx=sel); t += DT; n += 1
            assert r.passed[-1] == sel
            assert a["state"] == b["state"] and r.f5.ref == plain.ref and r.f5.selector.locked_cls == plain.selector.locked_cls
    assert r.f5.transitions == plain.transitions and not r.msgs and r.e.notice is None and r.e.last_change["by"] == "시작"
    assert r.e.f5_autotarget.seen == {} and r.e.f5_autotarget.base is None and r.e.f5_autotarget.sig is None
print("PASS 5 녹화가 걸려 있으면(준비 중·녹화 중) 같은 입력 171프레임에 새 규칙 없는 F5와 상태·전이·기준·잠금이 프레임마다 같고, 알림도 없음")

# 6. 끄면 전과 같다 + 촬영 대본 알림이 떠 있으면 덮지 않는다
r = Rig(auto=False); r.run(2.0, two); r.run(1.0, two, sel_cls="box")
assert set(r.passed[-15:]) == {1} and r.f5.selector.locked_cls == "box" and not r.msgs
r = Rig(); r.e.notice = {"text": "대본 알림", "until": time.time() + 60}
r.run(2.0, [obj("tumbler")]); r.run(1.4, [obj("box", **BOX)])
assert r.msgs == ["대상 자동 변경: 텀블러 → 상자"] and r.e.notice["text"] == "대본 알림" and r.e.last_change["by"] == "자동"
print("PASS 6 끄면 고른 물체를 전처럼 곧바로 넘김. 촬영 대본 알림이 떠 있으면 큰 알림은 덮지 않고 알림 줄과 마지막 설정 변경에만 남김")

# 7. 손 추적만 끊기고 손이 물체를 덮고 있음 (수정 1회차): 마우스를 손바닥으로 덮어 검출이 빠지고 옆에 상자가 보여도 대상을 바꾸지 않는다
MOUSE = dict(cx=320, cy=240, w=60, h=90, z=860.0)          # 작업대(900)에서 4cm 올라온 마우스
SIDE = [obj("box", cx=540, w=140, h=90)]
PALM = [([270, 180, 370, 300], 830.0)]                      # 마우스를 덮은 손바닥 (마우스보다 3cm 가까움, 손 추적에는 안 잡힘)
r = Rig(); r.run(2.0, [obj("mouse", **MOUSE)] + SIDE); assert ref_cls(r) == "mouse"
r.run(3.0, SIDE, blobs=PALM)
assert r.f5.selector.locked_cls == "mouse" and ref_cls(r) == "mouse" and not r.msgs, r.msgs
assert r.e.f5_autotarget.wait == "마우스가 있던 자리가 아직 비지 않아 대상을 바꾸지 않음 (손이 덮고 있을 수 있음)", r.e.f5_autotarget.wait
r.run(0.2, [obj("mouse", **MOUSE)] + SIDE); assert r.f5.selector.locked_cls == "mouse" and not r.msgs      # 손을 떼면 마우스 그대로
r.run(1.2, SIDE)                                                                                         # 마우스를 정말 치움 (자리 깊이 = 작업대)
assert r.f5.selector.locked_cls == "box" and r.msgs == ["대상 자동 변경: 마우스 → 상자"], r.msgs
r = Rig(); r.run(2.0, [obj("mouse", **MOUSE)]); r.run(1.4, [obj("box", cx=330, w=140, h=90, z=800.0)])   # 같은 자리에 상자를 놓음 (자리가 더 가까워짐)
assert r.f5.selector.locked_cls == "box", r.msgs
r = Rig(); r.run(2.0, [obj("mouse", **MOUSE)] + SIDE); r.run(3.0, SIDE, no_depth=True)                   # 깊이 그림이 없으면(정렬 끔) 하지 않음
assert r.f5.selector.locked_cls == "mouse" and not r.msgs
print("PASS 7 손 추적이 끊긴 채 손바닥이 마우스를 3초 덮고 옆에 상자가 보여도 대상 그대로. 마우스를 정말 치우면 바꿈, 같은 자리에 상자를 놓아도 바꿈, 깊이가 없으면 안 바꿈")

# 8. 손 추적만 끊기고 손이 물체를 감싸 쥐고 있음: 막힌 기준을 풀지 않는다. 손을 떼면 푼다
GRIP = [([330, 200, 370, 290], 665.0)]                      # 텀블러 박스 오른쪽을 감싼 손가락 (텀블러보다 3.5cm 가까움)
def grip_rig():
    r = Rig(); r.run(2.0, [obj("tumbler")])
    r.run(0.14, [obj("tumbler")], hand_uv=(215, 240), hand_z=700.0)
    assert r.f5.seen_hand and r.f5.last_hand_far_15 is False
    return r
r = grip_rig(); ref0 = dict(r.f5.ref)
r.run(3.0, [obj("tumbler", cx=330)], blobs=GRIP)            # 박스가 1cm쯤 밀리고 손이 얹힘
assert r.f5.state == "없음" and r.f5.last_hand_far_15 is False and r.f5.ref == ref0 and not r.msgs, (r.f5.state, r.f5.last_hand_far_15, r.msgs)
assert r.e.f5_autotarget.wait == "텀블러에 손이 얹혀 있을 수 있어 기준을 다시 잡지 않음", r.e.f5_autotarget.wait
r.run(2.0, [obj("tumbler", cx=450)])                        # 손을 떼고 물체는 옮겨져 있음
assert abs(ref_cx(r) - 450) < 1 and r.msgs and r.msgs[-1].startswith("기준 다시 잡음: 텀블러"), r.msgs
r = grip_rig(); ref0 = dict(r.f5.ref)
r.run(3.0, [obj("tumbler", w=60, h=110)])                   # 손에 가려 박스가 쉴 때의 0.69배로 줄어 보임
assert r.f5.last_hand_far_15 is False and r.f5.ref == ref0 and not r.msgs
r = grip_rig(); r.run(3.0, [obj("tumbler", cx=450)], no_depth=True)
assert r.f5.last_hand_far_15 is False and abs(ref_cx(r) - 320) < 1 and not r.msgs
r = grip_rig(); r.run(3.0, [obj("tumbler", cx=400, w=64, h=96, z=875.0)])   # 손 없이 17.5cm 멀리 옮김: 화면 박스는 0.64배로 줄지만 깊이로 맞춘 넓이는 같다 → 푼다
assert abs(r.f5.ref["z"] - 875.0) < 1 and len(r.msgs) == 1, (r.f5.ref, r.msgs)
print("PASS 8 손 추적이 끊긴 채 텀블러를 3초 감싸 쥐고 있으면(박스 안에 3.5cm 가까운 덩어리, 또는 박스가 0.69배로 줄어 보임) 기준 그대로. 손을 떼면 새 자리로 잡음. 멀리 옮겨 화면에서 작아진 것은 막지 않음. 깊이가 없으면 안 풂")
print("ALL PASS")

"""기본 모드 단추와 깊이 색 범위 저장 시험. flask·카메라 없이 dashboard.py를 불러 설정 부분만 본다.
쓰기: python test_dashboard_default.py   (DASH_DIR=dashboard.py가 있는 폴더, 없으면 이 파일 옆)"""
import json, os, sys, types, tempfile, threading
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

# 1. 기본 모드 값 = 시연 20판(12-09) 백업 jetson_state.txt의 settings (시연 모드·모자이크 빼고)
DEMO20 = {"align": True, "blur_person": False, "classes": "tumbler,box,mouse", "conf": 0.4, "demo_hide": True, "dmax": 0.95, "dmin": 0.5,
          "e_mode": "E2", "ema": 0.3, "filters": False, "hand_on": True, "keep_hand": True, "keep_objects": True,
          "roi_median": 30.0, "roi_min_valid": 0.1, "roi_trim_cm": 5.0}
assert d.DEMO_DEFAULT == {k: v for k, v in DEMO20.items() if k not in ("demo_hide", "blur_person")}, d.DEMO_DEFAULT
assert "demo_hide" not in d.DEMO_DEFAULT and "blur_person" not in d.DEMO_DEFAULT
assert d.step_name(d.DEMO_DEFAULT) == "A5"
print("PASS 기본 모드 값이 시연 20판 설정과 같고(14개), 시연 모드·사람 모자이크는 없음. 단계 이름 A5")

# 2. 저장 파일 읽고 쓰기
tmp = tempfile.mkdtemp(); d.STATE_FILE = os.path.join(tmp, "dashboard_state.json")
assert d.load_state() == {}
json.dump({"blur_person": False, "demo_hide": True}, open(d.STATE_FILE, "w"))          # 옛 파일 (깊이 범위 없음)
assert d.load_state() == {"blur_person": False, "demo_hide": True}
json.dump({"blur_person": False, "demo_hide": False, "dmin": 0.5, "dmax": 0.95}, open(d.STATE_FILE, "w"))
assert d.load_state() == {"blur_person": False, "demo_hide": False, "dmin": 0.5, "dmax": 0.95}
for bad in ({"dmin": 0.9, "dmax": 0.5}, {"dmin": 0.5}, {"dmin": "x", "dmax": 1}, {"dmin": 0, "dmax": 1}, {"dmin": 0.5, "dmax": 99}):
    json.dump({"blur_person": True, **bad}, open(d.STATE_FILE, "w"))
    got = d.load_state()
    assert "dmin" not in got and "dmax" not in got, (bad, got)                         # 말이 안 되는 범위는 버린다 (글자면 파일 전체를 버림)
open(d.STATE_FILE, "w").write("[1, 2]"); assert d.load_state() == {}
print("PASS 저장 파일: 옛 파일(범위 없음)도 읽고, 뒤집힌·한쪽뿐·범위 밖 값은 쓰지 않음")


def engine(settings, rec=None):
    e = d.Engine.__new__(d.Engine)   # 카메라·모델 없이 설정 부분만
    e.lock = threading.Lock(); e.settings = dict(settings); e.rec = rec; e.persisted = {}; e.message = ""; e.last_change = {}
    return e


# 3. 기본 모드: 바뀐 설정을 되돌리고, 시연 모드·모자이크는 그대로, 깊이 범위는 저장
os.remove(d.STATE_FILE)
messy = dict(DEMO20, dmin=0.25, dmax=0.65, conf=0.25, classes="cup", ema=0.0, filters=True, e_mode="E0", hand_on=False, demo_hide=True, blur_person=False)
e = engine(messy)
assert e.change("시험", "기본 모드 (시연 20판 설정)", dict(d.DEMO_DEFAULT), unless_rec=True) is True
assert e.settings == DEMO20, e.settings                                               # demo_hide True, blur_person False 그대로
assert e.last_change["what"].startswith("기본 모드") and e.last_change["by"] == "시험"
assert json.load(open(d.STATE_FILE)) == {"blur_person": False, "demo_hide": True, "dmin": 0.5, "dmax": 0.95}
assert e.persisted == {"blur_person": False, "demo_hide": True, "dmin": 0.5, "dmax": 0.95}
print("PASS 기본 모드: 14개 값이 돌아오고 시연 모드·모자이크는 그대로, 깊이 범위가 파일에 남음")

# 4. 녹화가 걸려 있으면(카운트다운 포함) 거절하고 아무것도 안 바꿈
for rec in ({"started": False, "cd_t0": 1.0}, {"started": True, "t0": 1.0}):
    e = engine(messy, rec=rec); before = dict(e.settings); os.remove(d.STATE_FILE) if os.path.exists(d.STATE_FILE) else None
    assert e.change("시험", "기본 모드", dict(d.DEMO_DEFAULT), unless_rec=True) is False
    assert e.settings == before and e.last_change == {} and not os.path.exists(d.STATE_FILE)
print("PASS 녹화 중·카운트다운 중에는 기본 모드를 거절 (설정·기록·파일 그대로)")

# 5. 깊이 범위만 바꿔도 저장되고(손으로, 자동 단추), 다른 설정만 바꾸면 파일을 쓰지 않음. 녹화 중 보통 설정 변경은 전처럼 됨
e = engine(DEMO20)
assert e.change("시험", "dmin, dmax", {"dmin": 0.3, "dmax": 2.0}) is True
assert json.load(open(d.STATE_FILE))["dmax"] == 2.0 and d.load_state()["dmin"] == 0.3
os.remove(d.STATE_FILE); e.change("시험", "conf", {"conf": 0.5}); assert not os.path.exists(d.STATE_FILE)
e = engine(DEMO20, rec={"started": True, "t0": 0.0}); assert e.change("시험", "conf", {"conf": 0.5}) is True and e.settings["conf"] == 0.5
print("PASS 깊이 범위를 바꾸면 저장, 다른 설정만 바꾸면 파일 안 씀, 녹화 중 보통 설정 변경은 전과 같음")

# 5-2. 슬라이더를 끄는 동안(save=False)은 화면 값만 바뀌고 파일은 그대로, 놓을 때(save=True) 저장
e = engine(DEMO20); e.change("시험", "dmin, dmax", {"dmin": 0.5, "dmax": 0.95}); before = open(d.STATE_FILE).read(); kept = dict(e.persisted)
for v in (0.55, 0.6, 0.65):
    assert e.change("시험", "dmin, dmax", {"dmin": v, "dmax": 1.2}, save=False) is True
assert e.settings["dmin"] == 0.65 and open(d.STATE_FILE).read() == before and e.persisted == kept
e.change("시험", "dmin, dmax", {"dmin": 0.65, "dmax": 1.2}); assert d.load_state()["dmin"] == 0.65 and e.persisted["dmax"] == 1.2
print("PASS 슬라이더를 끄는 동안은 파일을 쓰지 않고 놓을 때 한 번 저장")

# 6. 화면과 길
assert 'id="defmode"' in d.PAGE and "default_mode:true" in d.PAGE and ">기본 모드 (시연 설정)</button>" in d.PAGE
assert 'title="시연 20판 설정으로 되돌림 (시연 모드·모자이크는 그대로)"' in d.PAGE
assert "oninput=()=>depthRange(false)" in d.PAGE and "onchange=()=>depthRange(true)" in d.PAGE and "no_save:true" in d.PAGE
src = open(d.__file__, encoding="utf-8").read()
assert 'self.auto_done = all(k in kept for k in PERSIST_RANGE_KEYS)' in src and 'if d.get("default_mode"):' in src and "unless_rec=True)" in src
print("PASS 화면에 기본 모드 단추가 있고, 저장된 범위가 있으면 시작 때 자동 맞춤을 건너뜀")
print("모두 통과")

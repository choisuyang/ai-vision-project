"""녹화 시작 안내(판 번호·물체·행동) 시험. flask 없이 dashboard.py를 불러 순서표 읽기와 안내 내용만 본다.
쓰기: python test_dashboard_guide.py [demo20_plan.csv 경로]"""
import os, sys, types, tempfile
fl = types.ModuleType("flask")
for n in ("Flask", "Response", "abort", "jsonify", "request", "send_from_directory"):
    setattr(fl, n, object)
sys.modules["flask"] = fl


class _Fake:
    """없는 모듈 대신 넣는 빈 것: 어떤 이름을 꺼내도, 불러도 자기 자신을 돌려준다."""
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self

    def __call__(self, *a, **k):
        return self


# pyrealsense2가 없는 PC에서도 돌도록 가짜 모듈을 넣는다 (이 시험은 카메라를 쓰지 않는다). FAKE_RS=1이면 있어도 가짜를 쓴다.
try:
    if os.environ.get("FAKE_RS"):
        raise ImportError("FAKE_RS")
    import pyrealsense2  # noqa: F401
    RS_NOTE = "pyrealsense2 진짜"
except ImportError:
    fake = types.ModuleType("pyrealsense2")
    fake.__getattr__ = lambda name: _Fake()
    sys.modules["pyrealsense2"] = fake
    RS_NOTE = "pyrealsense2 가짜"
sys.path.insert(0, os.environ.get("DASH_DIR") or os.path.dirname(os.path.abspath(__file__)))
import dashboard as d

HEAD = "trial_id,block,scene_name,target_cls,polarity,subtype,cue_script,placement,distractor,box_angle_hint,expect_contact,expect_grasp,expect_lift,expect_release,action_desc\n"
# 아래 줄은 시험용 가짜다 (실제 순서표 demo20_plan.csv의 내용을 쓰지 않는다)
ROWS = ('T01,1,fake_01_tumbler,tumbler,pos,pos_lift,demo_pos_lift,"가짜 자리 A, 세움",—,—,1,1,1,1,가짜 행동 하나\n'
        '# 주석 줄\n\n'
        'T02,1,fake_02_box,box,neg,neg_nolift,demo_neg_nolift,"가짜 자리 B, 90° 세로",없음,90°,1,1,0,1,가짜 행동 둘\n'
        'T03,1,fake_03_box,box,pos,pos_lift,demo_pos_lift,가짜 자리 C,가짜통 (좌측 끝 9cm+ 밖),45°,1,1,1,1,가짜 행동 셋\n')
tmp = os.path.join(tempfile.mkdtemp(), "demo20_plan.csv")
open(tmp, "w", encoding="utf-8-sig", newline="").write(HEAD + ROWS)
plan = d.load_plan(tmp)
assert plan[1] == 3 and len(plan[2]) == 10 and set(plan[0]) == {"fake_01_tumbler", "fake_02_box", "fake_03_box"}, plan
print("PASS 순서표 읽기 (BOM, # 주석, 빈 줄 건너뜀):", plan[1], "판")

g = d.scene_guide("fake_02_box", "demo_neg_nolift", plan)
assert g["in_plan"] and g["n"] == 2 and g["total"] == 3 and g["trial_id"] == "T02" and g["obj_ko"] == "상자" and not g["retake"]
assert g["action"] == d.GUIDE_SHORT["demo_neg_nolift"] and g["place"] == "가짜 자리 B · 90° 세로", g   # 행동은 대본에 맞는 한 줄. 각도가 이미 자리 글귀에 있으면 두 번 안 씀
assert d.scene_guide("fake_02_box", None, plan)["action"] == d.GUIDE_SHORT["demo_neg_nolift"]   # 녹화에 대본을 안 걸어도 순서표의 대본 이름으로 찾음
g = d.scene_guide("fake_03_box", None, plan)
assert g["place"] == "가짜 자리 C · 45° · 방해 가짜통 왼쪽 끝 9cm+ 밖" and g["distractor"] == "가짜통 왼쪽 끝 9cm+ 밖", g   # 방해 물체가 있으면 자리 줄 끝에
for sc in ("fake_01_tumbler", "fake_02_box"):                # 방해 물체 칸이 —, 없음 이면 붙이지 않음
    g0 = d.scene_guide(sc, None, plan)
    assert g0["distractor"] is None and "방해" not in g0["place"], g0
assert "distractor" not in d.GUIDE_PUBLIC


def em_width(s):
    """띠 한 줄의 어림 폭(글자 크기 배수): 한글·한자 1, 그 밖의 글자 0.6, 빈칸 0.3. 띠 글자는 창 폭의 1.25%이고 영상 칸은 창의 32%쯤이라
    영상 칸 폭 450px에서 글자 17.5px, 쓸 수 있는 폭 426px → 24.3배까지 한 줄에 들어간다 (Edge에서 따로 확인)."""
    return sum(0.3 if c == " " else 1.0 if ord(c) >= 0x1100 else 0.6 for c in s)


ONE_LINE_EM = 24.0
# 놓는 자리 글귀 줄이기 (지어낸 글귀로 규칙만 본다)
for full, short in (("중앙 (약 99cm), 12° 비스듬", "가운데 · 12° 비스듬"), ("중앙 → 우측 1~2cm, 눕힘", "가운데 → 오른쪽 1~2cm · 눕힘"),
                    ("옆쪽 영역 (11~22cm)", "옆쪽 11~22cm"), ("좌측 끝", "왼쪽 끝"), ("", None), (None, None)):
    assert d.place_short(full) == short, (full, d.place_short(full))
print("PASS 계획에 있는 판: 번호·물체·자리·행동")

g = d.scene_guide("fake_02_box_r2", None, plan)
assert g["in_plan"] and g["n"] == 2 and g["retake"] is True, g
g = d.scene_guide("fake_02_box_2", None, plan)           # 같은 이름이 있어 붙은 번호
assert g["in_plan"] and g["n"] == 2 and g["retake"] is False, g
g = d.scene_guide("fake_02_box_r2_2", None, plan)
assert g["in_plan"] and g["n"] == 2 and g["retake"] is True, g
print("PASS 다시 찍기(_r2)와 붙은 번호(_2)는 떼고 찾음")

g = d.scene_guide("reh_01_tumbler", "demo_pos_lift", plan)
assert not g["in_plan"] and g["n"] is None and g["scene"] == "reh_01_tumbler" and g["obj_ko"] == "텀블러"
assert g["action"] == d.GUIDE_SHORT["demo_pos_lift"], g   # 시연 대본은 한 줄 글귀
assert set(d.GUIDE_SHORT) == {k for k in d.CUE_SCRIPTS if k.startswith("demo_")} and all(len(v) <= 26 and "\n" not in v for v in d.GUIDE_SHORT.values())
assert d.script_action("grasp") == d.CUE_SCRIPTS["grasp"]["label"] and d.script_action(None) is None
g = d.scene_guide("scene", None, plan)
assert not g["in_plan"] and g["obj_ko"] is None and g["action"] is None, g
# 한 줄 글귀와 들기: 들어 올리는 대본(양성)에는 "들어"가 있고, 들지 않는 대본(음성)에는 없다
for k, v in d.GUIDE_SHORT.items():
    assert ("들어" in v) == k.startswith("demo_pos_"), (k, v)
print("PASS 계획에 없는 판: 장면 이름과 대본 이름만")

# 카운트다운 기본값: 시연 대본 10초, 다른 대본 5초, 대본 없음 0 (녹화 길이와 대본 시간은 그대로)
assert d.default_countdown("demo_neg_nolift") == 10 and d.default_countdown("grasp") == 5 and d.default_countdown(None) == 0 and d.default_countdown("") == 0
assert d.DEMO_COUNTDOWN_S <= d.MAX_COUNTDOWN_S
assert all(sum(x for x, _ in v["steps"]) == 15 for k, v in d.CUE_SCRIPTS.items() if k.startswith("demo_"))
assert "k.startsWith('demo_')?10:5" in d.PAGE and "startsWith('demo_')?10:5;" in d.PAGE
print("PASS 카운트다운 기본값: 시연 대본 10초, 다른 대본 5초, 없음 0. 시연 대본 길이 15초 그대로")

g = d.scene_guide("fake_02_box", None, d.load_plan(os.path.join(tempfile.mkdtemp(), "none.csv")))
assert not g["in_plan"] and g["obj_ko"] == "상자" and g["plan_sha1"] is None, g
print("PASS 순서표 파일이 없어도 돈다")

# status()와 스냅샷 .json(= status 사본)에는 판 번호와 물체만 남고, 판 이름표·자리·행동은 /api/guide(화면 띠 전용)에만 있다
import json, threading, time, types as _t
gfull = d.scene_guide("fake_02_box", "demo_neg_nolift", plan)
pub = d.guide_public(gfull)
assert set(pub) == {"in_plan", "n", "total", "retake", "cls", "obj_ko"} and pub["n"] == 2 and pub["total"] == 3 and pub["obj_ko"] == "상자", pub
assert d.guide_public(None) is None
r1 = {"started": False, "cd_t0": time.perf_counter(), "t0": None, "path": os.path.join(d.HERE, "bags", "x", "x.db3"), "scene": "fake_02_box",
      "mode": "single", "seconds": 15.0, "until_stop": False, "person_frames": 0, "countdown": 5.0, "script": None, "steps": None, "guide": gfull}
eng = _t.SimpleNamespace(slock=threading.Lock(), lock=threading.Lock(), perf=[], frame_times=[], hist=[], selected=None,
                         settings=dict(next(iter(d.STEP_SETTINGS.values()))), last_change={}, rec=r1, last_rec=None, released=None,
                         cam_open=True, caminfo={}, static={}, persisted={}, valid_pre=None, valid_post=None, objects=[], plane=None,
                         _plane_warn_text=lambda: None, plane_cap=None, f5_latest=None, f5=None, notice=None, sel_idx=None, persons=0,
                         message="", viewers=0, last_frame_wall=None)
st = d.Engine.status(eng)
assert st["recording"]["phase"] == "countdown" and st["recording"]["guide"] == pub, st["recording"]
txt = json.dumps(st, ensure_ascii=False, default=str)
for bad in ("trial_id", "place", "action", "plan_sha1", "T02", gfull["place"], gfull["action"], "가짜 자리"):
    assert bad and bad not in txt, bad
full = d.Engine.guide_full(eng)
assert full["trial_id"] == "T02" and full["action"] == gfull["action"] and full["place"] == gfull["place"] and full["file"].endswith("x.db3"), full
eng.rec = None
assert d.Engine.guide_full(eng) is None and d.Engine.status(eng)["recording"] is None
import inspect
assert "st = self.status()" in inspect.getsource(d.Engine.snapshot) and "guide" not in inspect.getsource(d.Engine.snapshot)
print("PASS status·스냅샷에는 판 번호와 물체만 (판 이름표·자리·행동 없음), 전체는 guide_full에만")

if len(sys.argv) > 1:                                       # 실제 순서표 20판
    plan = d.load_plan(sys.argv[1])
    assert plan[1] == 20, plan[1]
    for k, row in plan[0].items():
        g = d.scene_guide(k, row["cue_script"], plan)
        assert g["in_plan"] and 1 <= g["n"] <= 20 and g["total"] == 20 and g["obj_ko"] in ("텀블러", "상자", "마우스") and g["action"] and g["place"] and "(" not in g["place"] and "," not in g["place"], g
        assert em_width(g["place"]) <= ONE_LINE_EM and em_width(g["action"]) <= ONE_LINE_EM, (k, em_width(g["place"]), em_width(g["action"]))   # 폭 450px 한 줄
        has_dis = (row.get("distractor") or "").strip() not in ("", "없음", "—", "-")
        assert has_dis == ("방해" in g["place"]) == (g["distractor"] is not None), (k, g["place"])   # 방해 물체가 있는 판은 띠에 들어감
        n_dis = globals().get("n_dis", 0) + int(has_dis)
        assert g["cls"] == d.scene_target_cls(k), (k, g["cls"])
        assert ("들어" in g["action"]) == (row["expect_lift"].strip() == "1"), (k, g["action"], row["expect_lift"])   # 한 줄 글귀가 순서표의 기대 들기와 맞음
    assert sorted(d.scene_guide(k, None, plan)["n"] for k in plan[0]) == list(range(1, 21))
    assert n_dis >= 1, n_dis
    print("PASS 실제 순서표 20판 모두 번호·물체·자리·행동이 나오고 한 줄 글귀가 기대 들기와 맞음. 방해 물체 판", n_dis, "개가 띠에 들어가고 모두 한 줄 폭 안, sha1", plan[2])
print("ALL PASS (" + RS_NOTE + ", Python " + sys.version.split()[0] + ")")

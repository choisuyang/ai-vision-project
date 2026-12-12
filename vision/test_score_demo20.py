#!/usr/bin/env python3
"""score_demo20.py 단위 시험. 12-09 평가 기록(12-08 잡기 4판, 12-07 텀블러 2판의 *_transitions.csv)과 가짜 정답을 쓴다.
볼트의 기록은 읽기만 하고, 잘라 만든 시험 자료는 임시 폴더에 둔다.
  python test_score_demo20.py
"""
import csv, io, json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_demo20 as sd

DATA = os.path.join(HERE, "..", "data", "2026-12-09 F4·F5")
BOX2 = os.path.join(DATA, "4takes_e2_h2", "grasp_box_2_transitions.csv")
TUM2 = os.path.join(DATA, "tumbler_e2_h2", "grasp_tumbler_2_transitions.csv")
COLS = ["from", "to", "frame", "confirm_frame", "cam_ts_ms", "confirm_cam_ts_ms", "t_s", "why"]
GT_COLS = ("trial_id,scene_name,target_cls,labeler,fps,ref_ok_3s,gt_has_contact,gt_has_grasp,gt_has_lift,gt_has_release,"
           "gt_contact_frame,gt_grasp_frame,gt_lift_frame,gt_putdown_frame,gt_release_frame,"
           "gt_contact_cam_ts_ms,gt_grasp_cam_ts_ms,gt_lift_cam_ts_ms,gt_putdown_cam_ts_ms,gt_release_cam_ts_ms,note").split(",")


def cut(src, f0, f1, dst):
    """기록에서 프레임 f0~f1 사이 전이만 잘라 한 판짜리 파일로 만든다."""
    rows = [r for r in sd.read_csv(src) if f0 <= int(r["frame"]) <= f1]
    with io.open(dst, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    return rows


def synth(dst, seq, t0=1000.0, fps=30.0):
    """(상태, 프레임) 목록으로 전이 파일을 만든다."""
    prev, rows = "없음", []
    for st, fr in seq:
        ts = t0 + fr / fps * 1000.0
        rows.append({"from": prev, "to": st, "frame": fr, "confirm_frame": fr, "cam_ts_ms": ts, "confirm_cam_ts_ms": ts, "t_s": ts / 1000, "why": "시험"})
        prev = st
    with io.open(dst, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)


def write_gt(path, rows):
    with io.open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write("# 가짜 정답 (시험용)\r\n#   머리 줄은 건너뛴다\r\n")
        w = csv.DictWriter(f, fieldnames=GT_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in GT_COLS})


def gt_row(scene, c, g, l, r, ts=None, frames=None, fps="15", labeler="A"):
    d = {"trial_id": scene, "scene_name": scene, "labeler": labeler, "fps": fps, "ref_ok_3s": "1",
         "gt_has_contact": c, "gt_has_grasp": g, "gt_has_lift": l, "gt_has_release": r}
    for k, v in (ts or {}).items():
        d[f"gt_{k}_cam_ts_ms"] = v
    for k, v in (frames or {}).items():
        d[f"gt_{k}_frame"] = v
    return d


def test_real_records_release_rule(tmp):
    """실제 기록: 접촉만 거친 뒤의 놓기는 놓기로 세지 않는다."""
    full = sd.f5_summary(sd.load_transitions(os.path.dirname(BOX2), "grasp_box_2"))
    assert full["n_events"] == 5 and full["n_release_all"] == 5, full
    assert full["n_release_contact_only"] == 1, full                    # 2번 사건 (접촉 ⇒ 놓기)
    assert full["has"] == {"contact": 1, "grasp": 1, "lift": 1, "release": 1}, full
    tum = sd.f5_summary(sd.load_transitions(os.path.dirname(TUM2), "grasp_tumbler_2"))
    assert tum["n_release_all"] == 4 and tum["n_release_contact_only"] == 3, tum   # 놓기 4번 중 들기 뒤는 1번
    # grasp_box_2의 2번 사건만 자른 판: 접촉 ⇒ 놓기 → 잡기 0, 들기 0, 놓기 0
    rows = cut(BOX2, 150, 250, os.path.join(tmp, "t_contact_only_transitions.csv"))
    assert [(r["from"], r["to"]) for r in rows] == [("없음", "접촉"), ("접촉", "놓기"), ("놓기", "없음")], rows
    s = sd.f5_summary(sd.load_transitions(tmp, "t_contact_only"))
    assert s["has"] == {"contact": 1, "grasp": 0, "lift": 0, "release": 0}, s
    assert s["times"]["release"] is None and s["n_release_all"] == 1
    # 1번 사건만 자른 판: 접촉→들기→내려놓음 ⇒ 놓기 → 잡기(갈음) 1, 들기 1, 놓기 1, 잡기 시각은 없음
    cut(BOX2, 0, 145, os.path.join(tmp, "t_lift_transitions.csv"))
    s = sd.f5_summary(sd.load_transitions(tmp, "t_lift"))
    assert s["has"] == {"contact": 1, "grasp": 1, "lift": 1, "release": 1}, s
    assert s["times"]["grasp"] is None and s["times"]["lift"][1] == 67 and s["times"]["release"][1] == 131, s["times"]
    print("PASS 1 실제 기록: 놓기 세는 법 (접촉만 거친 놓기 뺌, 잡기는 들기로 갈음)")


def test_state_paths(tmp):
    """상태 길마다 있었나 4가지."""
    cases = {
        "p_pass": ([("접근", 100), ("없음", 130)], (0, 0, 0, 0)),
        "p_touch_back": ([("접근", 90), ("접촉", 100), ("접근", 130), ("없음", 160)], (1, 0, 0, 0)),      # 접촉 → 접근 복귀
        "p_touch_rel": ([("접촉", 100), ("놓기", 130), ("없음", 145)], (1, 0, 0, 0)),                      # 접촉 ⇒ 놓기 (손 숨음 길)
        "p_nolift": ([("접촉", 100), ("잡기", 110), ("놓기", 150), ("없음", 165)], (1, 1, 0, 1)),          # 안 들고 놓음
        "p_lift": ([("접촉", 100), ("잡기", 110), ("들기", 130), ("내려놓음", 200), ("놓기", 230), ("없음", 245)], (1, 1, 1, 1)),
        "p_grasp_open": ([("접촉", 100), ("잡기", 110), ("접촉", 140), ("접근", 160)], (1, 1, 0, 0)),      # 잡았다 벌리고 접근 복귀: 놓기 전이 없음
        "p_end_holding": ([("접촉", 100), ("들기", 130)], (1, 1, 1, 0)),                                   # 든 채 녹화 끝
    }
    for name, (seq, want) in cases.items():
        synth(os.path.join(tmp, name + "_transitions.csv"), seq)
        h = sd.f5_summary(sd.load_transitions(tmp, name))["has"]
        assert (h["contact"], h["grasp"], h["lift"], h["release"]) == want, (name, h)
    print("PASS 2 상태 길 7가지")


def test_two_labelers(tmp):
    """표시자 따로 매기기, 갈린 판, 시각 규칙(0.3초 안 평균, 넘으면 뺌, 한쪽만이면 뺌), 음성 잘못 들기."""
    t0, fps = 1000.0, 30.0
    ts = lambda fr: t0 + fr / fps * 1000.0
    d = os.path.join(tmp, "two")
    os.makedirs(d)
    lift = [("접촉", 100), ("잡기", 110), ("들기", 130), ("내려놓음", 200), ("놓기", 230), ("없음", 245)]
    for n in ("s1", "s2", "s3"):
        synth(os.path.join(d, n + "_transitions.csv"), lift, t0, fps)
    synth(os.path.join(d, "s4_transitions.csv"), [("접촉", 100), ("들기", 130), ("내려놓음", 200), ("놓기", 230)], t0, fps)  # 음성인데 F5가 듦
    synth(os.path.join(d, "s5_transitions.csv"), [("접촉", 100), ("놓기", 130), ("없음", 145)], t0, fps)                    # 건드리기, 접촉 ⇒ 놓기
    A = [gt_row("s1", 1, 1, 1, 1, ts={"contact": ts(97), "lift": ts(127), "release": ts(233)}, fps="30"),     # F5 − A = +0.1, +0.1, −0.1
         gt_row("s2", 1, 1, 1, 1, ts={"contact": ts(100), "lift": ts(130)}, fps="30"),
         gt_row("s3", 1, 1, 1, 1, ts={"contact": ts(100)}, fps="30"),
         gt_row("s4", 1, 0, 0, 0, fps="30"),
         gt_row("s5", 1, 0, 0, 0, fps="30")]
    B = [gt_row("s1", 1, 1, 1, 1, ts={"contact": ts(103), "lift": ts(127), "release": ts(233)}, fps="30", labeler="B"),  # contact 갈림 0.2초 → 평균 = ts(100) → 차이 0
         gt_row("s2", 1, 1, 1, 1, ts={"contact": ts(112), "lift": ts(130)}, fps="30", labeler="B"),                       # contact 0.4초 갈림 → 뺌
         gt_row("s3", 1, 1, 1, 0, fps="30", labeler="B"),                                                                 # 놓기 있었나 갈림, contact 한쪽만
         gt_row("s4", 1, 0, 0, 0, fps="30", labeler="B"),
         gt_row("s5", 1, 0, 0, 0, fps="30", labeler="B")]
    write_gt(os.path.join(d, "gtA.csv"), A)
    write_gt(os.path.join(d, "gtB.csv"), B)
    summ, trials, times = sd.score([sd.load_gt(os.path.join(d, "gtA.csv")), sd.load_gt(os.path.join(d, "gtB.csv"))], d, pass_n=4, tol_s=0.3)
    la, lb = summ["labelers"]
    assert la["trials_ok"] == 4 and la["wrong_trials"] == ["s4"] and la["pass"] is True, la
    assert lb["trials_ok"] == 3 and lb["wrong_trials"] == ["s3", "s4"] and lb["pass"] is False, lb
    assert summ["accuracy_pass"] is False                                 # 둘 다 넘어야 통과
    assert la["false_lift"] == 1 and la["false_lift_trials"] == ["s4"] and la["neg_trials"] == 2, la
    assert summ["labeler_disagree_trials"] == 1 and summ["labeler_disagree"][0] == {"scene": "s3", "kinds": ["release"], "judge_kinds": ["release"]}, summ["labeler_disagree"]
    assert summ["f5_release_after_contact_only_total"] == 1               # s5
    tk = summ["times"]["by_kind"]
    assert tk["contact"]["n"] == 1 and abs(tk["contact"]["signed_median_s"]) < 1e-6, tk["contact"]        # s1 평균
    assert tk["contact"]["excluded"]["split"] == 1 and tk["contact"]["excluded"]["one_only"] == 1, tk["contact"]
    assert tk["contact"]["excluded"]["no_gt"] == 2, tk["contact"]
    assert tk["lift"]["n"] == 2 and abs(tk["lift"]["abs_median_s"] - 0.05) < 1e-3, tk["lift"]              # 0.1, 0.0
    assert tk["release"]["n"] == 1 and abs(tk["release"]["signed_median_s"] + 0.1) < 1e-3, tk["release"]
    lg = summ["times"]["labeler_gap"]["by_kind"]["contact"]
    assert lg["n"] == 2 and abs(lg["abs_median_s"] - 0.3) < 1e-3, lg                                        # 0.2, 0.4
    assert summ["times"]["all"]["n"] == 4
    # 표시자 한 명이면 그 정답을 그대로 쓴다
    s1, _, _ = sd.score([sd.load_gt(os.path.join(d, "gtA.csv"))], d, pass_n=4)
    assert s1["times"]["by_kind"]["contact"]["n"] == 3 and s1["times"]["labeler_gap"] is None and s1["accuracy_pass"] is True
    print("PASS 3 표시자 두 명: 따로 매김, 갈린 판, 시각 규칙, 음성 잘못 들기")


def test_frame_only_and_header(tmp):
    """정답에 프레임만 있을 때: 웹 화면 헤더(.json)면 bag_first_cam_ts_ms를 기준으로 시각을 만든다 (rec_start 아님)."""
    d = os.path.join(tmp, "hdr")
    os.makedirs(d)
    bag_first = 5000.0
    trs = [{"from": "없음", "to": "접촉", "frame": 777, "confirm_frame": 780, "cam_ts_ms": bag_first + 3000.0},
           {"from": "접촉", "to": "들기", "frame": 800, "confirm_frame": 803, "cam_ts_ms": bag_first + 4000.0},
           {"from": "들기", "to": "놓기", "frame": 860, "confirm_frame": 860, "cam_ts_ms": bag_first + 6000.0}]
    with io.open(os.path.join(d, "h1.json"), "w", encoding="utf-8") as f:
        json.dump({"f5_transitions": trs, "bag_first_cam_ts_ms": bag_first, "rec_start_cam_ts_ms": bag_first - 66.7}, f)
    write_gt(os.path.join(d, "gt.csv"), [gt_row("h1", 1, 1, 1, 1, frames={"contact": 87, "lift": 120}, fps="30")])  # 2.9초, 4.0초
    s, _, _ = sd.score([sd.load_gt(os.path.join(d, "gt.csv"))], d, pass_n=1)
    tk = s["times"]["by_kind"]
    assert abs(tk["contact"]["signed_median_s"] - 0.1) < 1e-3 and abs(tk["lift"]["signed_median_s"]) < 1e-3, tk
    # 헤더에 bag_first가 없으면 프레임 번호로 견주지 않고 뺀다 (웹 화면의 F5 프레임은 파일 프레임 번호가 아님)
    with io.open(os.path.join(d, "h1.json"), "w", encoding="utf-8") as f:
        json.dump({"f5_transitions": trs}, f)
    s, _, _ = sd.score([sd.load_gt(os.path.join(d, "gt.csv"))], d, pass_n=1)
    assert s["times"]["by_kind"]["contact"]["n"] == 0 and s["times"]["by_kind"]["contact"]["excluded"]["no_time_base"] == 1
    # eval_f45.py 출력(_transitions.csv)이면 프레임 번호끼리 견준다
    d2 = os.path.join(tmp, "frm")
    os.makedirs(d2)
    synth(os.path.join(d2, "h1_transitions.csv"), [("접촉", 90), ("들기", 120), ("놓기", 200)])
    write_gt(os.path.join(d2, "gt.csv"), [gt_row("h1", 1, 1, 1, 1, frames={"contact": 87, "lift": 120}, fps="30")])
    s, _, _ = sd.score([sd.load_gt(os.path.join(d2, "gt.csv"))], d2, pass_n=1)
    assert abs(s["times"]["by_kind"]["contact"]["signed_median_s"] - 0.1) < 1e-3
    print("PASS 4 프레임만 있는 정답: bag_first_cam_ts_ms 기준")


def test_errors_and_cli(tmp):
    """빈 gt_has 칸, 없는 F5 기록은 멈춘다. 명령줄로 돌리면 결과 파일 3개가 나온다."""
    d = os.path.join(tmp, "err")
    os.makedirs(d)
    synth(os.path.join(d, "e1_transitions.csv"), [("접촉", 100), ("들기", 130), ("놓기", 200)])
    write_gt(os.path.join(d, "bad.csv"), [gt_row("e1", 1, 1, "", 1)])
    try:
        sd.load_gt(os.path.join(d, "bad.csv"))
        raise AssertionError("빈 gt_has_lift를 받아들임")
    except ValueError:
        pass
    write_gt(os.path.join(d, "gt.csv"), [gt_row("e1", 1, 1, 1, 1), gt_row("e2", 0, 0, 0, 0)])
    try:
        sd.score([sd.load_gt(os.path.join(d, "gt.csv"))], d)
        raise AssertionError("없는 판을 그냥 넘김")
    except FileNotFoundError:
        pass
    synth(os.path.join(d, "e2_transitions.csv"), [("접근", 100), ("없음", 130)])
    out = os.path.join(d, "out")
    assert sd.main(["--gt", os.path.join(d, "gt.csv"), "--f5-dir", d, "--out", out, "--pass-n", "2", "--allow-deviation"]) == 0
    assert sorted(os.listdir(out)) == ["score_summary.json", "score_times.csv", "score_trials.csv"]
    js = json.load(io.open(os.path.join(out, "score_summary.json"), encoding="utf-8"))
    assert js["labelers"][0]["trials_ok"] == 2 and js["accuracy_pass"] is True
    assert js["rule_deviation"] is True and len(js["rule_deviation_why"]) == 2, js["rule_deviation_why"]   # 표시자 1명, pass_n 2
    assert js["overall_pass"] is False                                    # 시간 값이 없으면 최종 통과가 아니다
    # 실제 정답 양식(빈 칸)은 gt_has가 비어 있어 채점을 거부해야 한다
    tpl = os.path.join(HERE, "..", "data", "2026-12-11 시연20회 대본", "demo20_gt_template.csv")
    if os.path.isfile(tpl):
        assert len(sd.read_csv(tpl)) == 20
        try:
            sd.load_gt(tpl)
            raise AssertionError("빈 양식을 받아들임")
        except ValueError:
            pass
    print("PASS 5 잘못된 입력에서 멈춤, 명령줄 실행")


def _refused(argv):
    """명령줄이 잠긴 조건 때문에 멈추는지 (argparse 오류 = SystemExit 2)."""
    err, sys.stderr = sys.stderr, io.StringIO()
    try:
        sd.main(argv)
        return False
    except SystemExit as e:
        return e.code == 2
    finally:
        sys.stderr = err


def test_locked_rules(tmp):
    """잠긴 실행 조건(--gt 2개, 18, 0.3, 1), neg_pass, overall_pass, script_sha1."""
    import hashlib
    d = os.path.join(tmp, "lock")
    os.makedirs(d)
    t0, fps = 1000.0, 30.0
    ts = lambda fr: t0 + fr / fps * 1000.0
    lift = [("접촉", 100), ("잡기", 110), ("들기", 130), ("내려놓음", 200), ("놓기", 230), ("없음", 245)]
    names = ["k%02d" % i for i in range(1, 21)]
    for n in names[:14]:                                                  # 양성 14
        synth(os.path.join(d, n + "_transitions.csv"), lift, t0, fps)
    for n in names[14:]:                                                  # 음성 6: 지나감
        synth(os.path.join(d, n + "_transitions.csv"), [("접근", 100), ("없음", 130)], t0, fps)
    def gt(lab, shift):
        return ([gt_row(n, 1, 1, 1, 1, ts={"contact": ts(100 + shift), "lift": ts(130 + shift), "release": ts(230 + shift)}, fps="30", labeler=lab) for n in names[:14]]
                + [gt_row(n, 0, 0, 0, 0, fps="30", labeler=lab) for n in names[14:]])
    ga, gb, out = os.path.join(d, "gtA.csv"), os.path.join(d, "gtB.csv"), os.path.join(d, "out")
    write_gt(ga, gt("A", 0))
    write_gt(gb, gt("B", 3))
    base = ["--f5-dir", d, "--out", out]
    # 멈추는 경우 넷
    assert _refused(["--gt", ga] + base)                                  # 표시자 한 명
    assert _refused(["--gt", ga, "--gt", gb, "--pass-n", "17"] + base)
    assert _refused(["--gt", ga, "--gt", gb, "--tol-s", "0.5"] + base)
    assert _refused(["--gt", ga, "--gt", gb, "--neg-max", "2"] + base)
    assert not os.path.exists(out)                                        # 멈추면 결과 파일을 만들지 않는다
    # 기본값 + 표시자 둘: 돌고, 벗어남 없음, 20/20, 최종 통과, sha1 기록
    assert sd.main(["--gt", ga, "--gt", gb] + base) == 0
    js = json.load(io.open(os.path.join(out, "score_summary.json"), encoding="utf-8"))
    assert js["rule_deviation"] is False and js["rule_deviation_why"] == [], js
    assert [l["trials_ok"] for l in js["labelers"]] == [20, 20] and js["accuracy_pass"] and js["neg_pass"] and js["times"]["time_pass"] is True
    assert js["overall_pass"] is True
    assert js["script_sha1"] == hashlib.sha1(io.open(os.path.join(HERE, "score_demo20.py"), "rb").read()).hexdigest()
    assert js["rule"]["locked"] == {"n_gt": 2, "pass_n": 18, "tol_s": 0.3, "neg_max": 1}
    # 음성 판에서 F5가 듦: 1판이면 neg_pass 유지(19/20), 2판이면 neg_pass 실패 → 사건 18/20이어도 최종 미달
    synth(os.path.join(d, names[14] + "_transitions.csv"), lift, t0, fps)
    s, _, _ = sd.score([sd.load_gt(ga), sd.load_gt(gb)], d)
    assert [l["false_lift"] for l in s["labelers"]] == [1, 1] and s["neg_pass"] is True and s["overall_pass"] is True
    synth(os.path.join(d, names[15] + "_transitions.csv"), lift, t0, fps)
    s, _, _ = sd.score([sd.load_gt(ga), sd.load_gt(gb)], d)
    assert [l["trials_ok"] for l in s["labelers"]] == [18, 18] and s["accuracy_pass"] is True
    assert [l["neg_pass"] for l in s["labelers"]] == [False, False] and s["neg_pass"] is False and s["overall_pass"] is False
    # 시간이 기준을 넘으면 최종 미달: 두 표시자가 같이 0.5초 이르게 표시
    synth(os.path.join(d, names[14] + "_transitions.csv"), [("접근", 100), ("없음", 130)], t0, fps)
    synth(os.path.join(d, names[15] + "_transitions.csv"), [("접근", 100), ("없음", 130)], t0, fps)
    write_gt(ga, gt("A", -15))
    write_gt(gb, gt("B", -15))
    s, _, _ = sd.score([sd.load_gt(ga), sd.load_gt(gb)], d)
    assert s["accuracy_pass"] and s["neg_pass"] and s["times"]["time_pass"] is False and s["overall_pass"] is False
    # 함수로 직접 불러도 벗어남이 요약에 남는다
    s, _, _ = sd.score([sd.load_gt(ga)], d, pass_n=17, tol_s=0.5, neg_max=2)
    assert s["rule_deviation"] is True and len(s["rule_deviation_why"]) == 4, s["rule_deviation_why"]
    print("PASS 6 잠긴 실행 조건, neg_pass, overall_pass, script_sha1")


if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="score_demo20_test_")
    try:
        tests = (test_real_records_release_rule, test_state_paths, test_two_labelers, test_frame_only_and_header, test_errors_and_cli, test_locked_rules)
        for t in tests:
            t(tmp)
        print(f"{len(tests)}/{len(tests)} 통과")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

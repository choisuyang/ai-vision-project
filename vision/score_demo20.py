#!/usr/bin/env python3
"""시연 20회 채점: 사람 정답(표시자 1~2명)과 F5 전이 기록을 견준다. (기획서 7절 잡기 판단 줄, 12-09 결과 전 규칙)

읽기만 한다. f45.py, eval_f45.py는 건드리지 않고, 그 결과 파일만 읽는다.

입력
  --gt   정답 CSV (demo20_gt_template.csv 형식, # 줄은 건너뜀). 표시자마다 한 번씩, 최대 2번.
         판 이름(scene_name)이 있어야 한다 = 총괄 비서가 대응표로 blind_XX를 되돌린 뒤의 파일.
  --f5-dir  판마다 F5 전이 기록이 있는 폴더. 아래 둘 중 있는 것을 쓴다.
         <scene_name>_transitions.csv  (eval_f45.py 출력: from,to,frame,confirm_frame,cam_ts_ms,...)
         <scene_name>.json             (웹 화면 녹화 헤더의 "f5_transitions")
  --out  결과 폴더 (score_trials.csv, score_times.csv, score_summary.json)

규칙
  1. F5 "있었나"
     contact = 접촉으로 들어간 적이 있다 (참고용, 판 맞음에는 안 넣음)
     grasp   = 잡기 또는 들기에 간 적이 있다 (잡기는 들기로 갈음)
     lift    = 들기에 간 적이 있다
     release = 쥠 사건(접촉·잡기·들기·내려놓음이 이어진 구간) 가운데 잡기나 들기를 거치고 놓기로 끝난 것이 있다.
               접촉만 거친 뒤의 놓기, 접촉 → 접근 복귀는 놓기가 아니다.
  2. 판 맞음 = grasp, lift, release 셋 다 정답과 같다. 표시자마다 따로 세고, 모두 --pass-n(18) 이상이어야 통과.
     판을 빼지 않는다. 표시자끼리 gt_has_*가 갈린 판 수를 적는다.
  3. 전이 시각(contact, grasp, lift, putdown, release): 표시자가 둘이면 두 표시가 --tol-s(0.3초) 안일 때 평균을 정답으로 쓴다.
     0.3초 넘게 갈리거나 한쪽만 표시했으면 시간 지표에서 빼고 수를 적는다. 표시자 사이 차이의 중앙값·p95도 적는다.
     두 쪽 모두 카메라 시각(cam_ts_ms)으로 견준다. 정답에 cam_ts가 없고 프레임만 있으면
     녹화 헤더의 bag_first_cam_ts_ms + 프레임 ÷ fps로 바꾼다 (rec_start_cam_ts_ms는 쓰지 않음: 파일 첫 프레임이 1~2장 뒤).
     대본 지시문 시각은 채점에 쓰지 않는다.
     F5 시각은 그 전이의 cam_ts_ms(조건이 처음 참이 된 프레임)이고, 판 안에서 처음 나온 것을 쓴다
     (release는 위 1의 조건을 채운 첫 놓기). F5에 그 전이가 없으면 "F5 없음"으로 세고 시간 지표에서 뺀다.
     grasp는 F5가 잡기 상태를 실제로 거쳤을 때만 시각이 있다 (들기 시각으로 대신하지 않음).
  4. 음성 잘못 들기 = 정답 들기 없음(gt_has_lift = 0)인 판 가운데 F5 들기 있음인 판 수 (표시자마다).
     표시자마다 --neg-max(1) 이하여야 neg_pass.
  5. 최종 overall_pass = 사건 정확도(표시자 모두) and 음성(표시자 모두) and 시간(전체 |차이| 중앙값 ≤ 0.3초). 시간 값이 없으면 통과가 아니다.
  6. 잠긴 실행 조건: --gt 두 개, --pass-n 18, --tol-s 0.3, --neg-max 1. 하나라도 다르면 멈춘다.
     시험으로 꼭 바꿔 돌려야 하면 --allow-deviation을 주고, 그때는 요약에 rule_deviation = true와 이유가 남는다.
     요약에는 이 스크립트 파일의 sha1(script_sha1)도 남는다.

실행 (시연 채점, 기본값 그대로)
  python score_demo20.py --gt <1차 정답.csv> --gt <2차 정답.csv> --f5-dir <전이 기록 폴더> --out <결과 폴더>
"""
import argparse, csv, hashlib, io, json, os, sys

HOLD = ("접촉", "잡기", "들기", "내려놓음")
KINDS = ("contact", "grasp", "lift", "putdown", "release")
STATE_OF = {"contact": "접촉", "grasp": "잡기", "lift": "들기", "putdown": "내려놓음"}
HAS = ("contact", "grasp", "lift", "release")
JUDGE = ("grasp", "lift", "release")          # 판 맞음에 쓰는 셋 (기획서 7절)
LOCKED = {"n_gt": 2, "pass_n": 18, "tol_s": 0.3, "neg_max": 1}   # 결과 전에 잠근 실행 조건 (기획서 7절)


def script_sha1():
    with io.open(os.path.abspath(__file__), "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def deviations(n_gt, pass_n, tol_s, neg_max):
    """잠긴 조건과 다른 점을 글로 돌려준다 (없으면 빈 목록)."""
    out = []
    if n_gt != LOCKED["n_gt"]:
        out.append(f"표시자 {n_gt}명 (잠긴 값 {LOCKED['n_gt']}명)")
    if pass_n != LOCKED["pass_n"]:
        out.append(f"pass_n {pass_n} (잠긴 값 {LOCKED['pass_n']})")
    if abs(tol_s - LOCKED["tol_s"]) > 1e-12:
        out.append(f"tol_s {tol_s} (잠긴 값 {LOCKED['tol_s']})")
    if neg_max != LOCKED["neg_max"]:
        out.append(f"neg_max {neg_max} (잠긴 값 {LOCKED['neg_max']})")
    return out


def read_csv(path):
    """# 줄과 빈 줄을 건너뛰고 읽는다 (BOM 허용)."""
    with io.open(path, encoding="utf-8-sig", newline="") as f:
        lines = [l for l in f.read().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    return list(csv.DictReader(lines))


def load_transitions(f5_dir, scene):
    p_csv = os.path.join(f5_dir, scene + "_transitions.csv")
    p_json = os.path.join(f5_dir, scene + ".json")
    if os.path.isfile(p_csv):
        rows = read_csv(p_csv)
    elif os.path.isfile(p_json):
        with io.open(p_json, encoding="utf-8") as f:
            rows = json.load(f).get("f5_transitions")
        if rows is None:
            raise ValueError(f"{p_json}: f5_transitions 없음")
    else:
        return None
    return [{"from": r["from"], "to": r["to"], "frame": int(float(r["frame"])), "cam_ts_ms": float(r["cam_ts_ms"])} for r in rows]


def load_bag_first(f5_dir, scene):
    """녹화 헤더 <scene>.json의 bag_first_cam_ts_ms (파일 첫 프레임의 카메라 시각). 없으면 None.
    rec_start_cam_ts_ms는 쓰지 않는다: 파일 첫 프레임이 그보다 1~2장 뒤다 (12-09 검증 P3)."""
    p = os.path.join(f5_dir, scene + ".json")
    if not os.path.isfile(p):
        return None
    with io.open(p, encoding="utf-8") as f:
        v = json.load(f).get("bag_first_cam_ts_ms")
    return None if v is None else float(v)


def f5_summary(trs):
    """전이 목록 → 있었나 4가지, 전이별 첫 시각(ms)·프레임, 쥠 사건 목록."""
    events, cur = [], None
    for t in trs:
        if t["to"] in HOLD:
            if cur is None:
                cur = {"states": [], "start": t, "end": None, "end_state": None}
            if t["to"] not in cur["states"]:
                cur["states"].append(t["to"])
        elif cur is not None:
            cur["end"], cur["end_state"] = t, t["to"]
            events.append(cur)
            cur = None
    if cur is not None:                       # 녹화가 쥔 채 끝남
        events.append(cur)
    reached = {t["to"] for t in trs}
    ok_rel = [e for e in events if e["end_state"] == "놓기" and ("잡기" in e["states"] or "들기" in e["states"])]
    has = {"contact": int("접촉" in reached), "grasp": int("잡기" in reached or "들기" in reached),
           "lift": int("들기" in reached), "release": int(bool(ok_rel))}
    times = {}
    for k, st in STATE_OF.items():
        first = next((t for t in trs if t["to"] == st), None)
        times[k] = (first["cam_ts_ms"], first["frame"]) if first else None
    times["release"] = (ok_rel[0]["end"]["cam_ts_ms"], ok_rel[0]["end"]["frame"]) if ok_rel else None
    return {"has": has, "times": times, "n_events": len(events),
            "n_release_all": sum(1 for t in trs if t["to"] == "놓기"),          # 참고: 놓기로 들어간 전이 전부
            "n_release_contact_only": sum(1 for e in events if e["end_state"] == "놓기") - len(ok_rel),
            "event_states": ["→".join(e["states"]) + ("⇒" + e["end_state"] if e["end_state"] else "⇒(녹화 끝)") for e in events]}


def _num(v):
    v = (v or "").strip()
    return float(v) if v else None


def load_gt(path):
    out = {}
    for r in read_csv(path):
        scene = (r.get("scene_name") or "").strip()
        if not scene:
            raise ValueError(f"{path}: scene_name 없는 줄이 있음 (대응표로 판 이름을 되돌린 파일이어야 함)")
        if scene in out:
            raise ValueError(f"{path}: {scene}가 두 번 나옴")
        has = {}
        for k in HAS:
            v = (r.get(f"gt_has_{k}") or "").strip()
            if v not in ("0", "1"):
                raise ValueError(f"{path}: {scene} gt_has_{k}가 비었거나 0/1이 아님 ('{v}')")
            has[k] = int(v)
        out[scene] = {"has": has, "fps": _num(r.get("fps")), "labeler": (r.get("labeler") or "").strip(),
                      "ts": {k: _num(r.get(f"gt_{k}_cam_ts_ms")) for k in KINDS},
                      "frame": {k: _num(r.get(f"gt_{k}_frame")) for k in KINDS},
                      "ref_ok_3s": (r.get("ref_ok_3s") or "").strip(), "trial_id": (r.get("trial_id") or "").strip()}
    return out


def gt_ts_ms(g, k, bag_first):
    """정답 시각(ms). cam_ts 칸이 있으면 그것, 없으면 파일 첫 프레임 시각 + 프레임 ÷ fps. 못 구하면 None."""
    if g["ts"][k] is not None:
        return g["ts"][k]
    if g["frame"][k] is not None and g["fps"] and bag_first is not None:
        return bag_first + g["frame"][k] / g["fps"] * 1000.0
    return None


def gt_minus_f5_s(g, k, f5t, bag_first, f5_frames_are_bag):
    """F5 − 정답 (초). 시각으로 견주고, 시각을 못 구하면 프레임 번호로 견준다
    (F5 프레임이 파일 프레임 번호일 때만 = eval_f45.py 출력). 못 구하면 None."""
    if f5t is None:
        return None
    t = gt_ts_ms(g, k, bag_first)
    if t is not None:
        return (f5t[0] - t) / 1000.0
    if g["frame"][k] is not None and g["fps"] and f5_frames_are_bag:
        return (f5t[1] - g["frame"][k]) / g["fps"]
    return None


def pct(vals, q):
    """끝값 포함 선형 보간 백분위 (numpy 기본과 같음)."""
    v = sorted(vals)
    if not v:
        return None
    pos = (len(v) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def stat(vals):
    a = [abs(x) for x in vals]
    return {"n": len(vals), "abs_median_s": None if not a else round(pct(a, 50), 4), "abs_p95_s": None if not a else round(pct(a, 95), 4),
            "signed_median_s": None if not vals else round(pct(vals, 50), 4)}


def score(gts, f5_dir, pass_n=18, tol_s=0.3, neg_max=1):
    scenes = list(gts[0])
    for i, g in enumerate(gts[1:], 2):
        if set(g) != set(scenes):
            raise ValueError(f"표시자 {i}의 판 목록이 표시자 1과 다름: {sorted(set(g) ^ set(scenes))}")
    f5, missing, bag_first, from_csv = {}, [], {}, {}
    for sc in scenes:
        trs = load_transitions(f5_dir, sc)
        if trs is None:
            missing.append(sc)
        else:
            f5[sc] = f5_summary(trs)
            bag_first[sc] = load_bag_first(f5_dir, sc)
            from_csv[sc] = os.path.isfile(os.path.join(f5_dir, sc + "_transitions.csv"))
    if missing:
        raise FileNotFoundError(f"F5 전이 기록이 없는 판 {len(missing)}개: {missing} (폴더 {f5_dir})")

    trial_rows, time_rows = [], []
    labelers = []
    for li, g in enumerate(gts, 1):
        n_ok, false_lift, wrong = 0, [], []
        per_has = {k: 0 for k in HAS}
        for sc in scenes:
            fh, gh = f5[sc]["has"], g[sc]["has"]
            for k in HAS:
                per_has[k] += int(fh[k] == gh[k])
            ok = all(fh[k] == gh[k] for k in JUDGE)
            n_ok += ok
            if not ok:
                wrong.append(sc)
            if gh["lift"] == 0 and fh["lift"] == 1:
                false_lift.append(sc)
        labelers.append({"labeler": li, "name": next((g[s]["labeler"] for s in scenes if g[s]["labeler"]), ""),
                         "trials": len(scenes), "trials_ok": n_ok, "pass": n_ok >= pass_n, "wrong_trials": wrong,
                         "has_match": per_has, "neg_trials": sum(1 for s in scenes if g[s]["has"]["lift"] == 0),
                         "false_lift": len(false_lift), "false_lift_trials": false_lift,
                         "neg_pass": len(false_lift) <= neg_max,
                         "ref_ok_3s_zero": [s for s in scenes if g[s]["ref_ok_3s"] == "0"]})

    disagree = []
    if len(gts) == 2:
        for sc in scenes:
            d = [k for k in HAS if gts[0][sc]["has"][k] != gts[1][sc]["has"][k]]
            if d:
                disagree.append({"scene": sc, "kinds": d, "judge_kinds": [k for k in d if k in JUDGE]})

    # 전이 시각
    inter = {k: [] for k in KINDS}
    excl = {k: {"split": 0, "one_only": 0, "f5_missing": 0, "no_gt": 0, "no_time_base": 0} for k in KINDS}
    diffs = {k: [] for k in KINDS}
    for sc in scenes:
        for k in KINDS:
            f5t = f5[sc]["times"][k]
            per = [gt_minus_f5_s(g[sc], k, f5t, bag_first[sc], from_csv[sc]) if f5t else None for g in gts]
            marked = [(g[sc]["ts"][k] is not None) or (g[sc]["frame"][k] is not None and bool(g[sc]["fps"])) for g in gts]
            status, d_use, lab_gap = "", None, None
            if len(gts) == 2 and all(marked):
                a, b = gts[0][sc], gts[1][sc]
                if a["ts"][k] is not None and b["ts"][k] is not None:
                    lab_gap = (b["ts"][k] - a["ts"][k]) / 1000.0
                else:
                    lab_gap = b["frame"][k] / b["fps"] - a["frame"][k] / a["fps"]
                inter[k].append(lab_gap)
            if not any(marked):
                status = "정답 없음"
                excl[k]["no_gt"] += 1
            elif len(gts) == 2 and not all(marked):
                status = "한쪽만 표시"
                excl[k]["one_only"] += 1
            elif len(gts) == 2 and abs(lab_gap) > tol_s + 1e-9:
                status = "표시 갈림"
                excl[k]["split"] += 1
            elif f5t is None:
                status = "F5 없음"
                excl[k]["f5_missing"] += 1
            elif any(x is None for x in per):
                status = "시각 못 맞춤"          # 정답이 프레임뿐인데 파일 첫 프레임 시각(.json)이 없음
                excl[k]["no_time_base"] += 1
            else:
                d_use = sum(per) / len(per)          # 두 표시 평균을 정답으로 = 두 차이의 평균
                diffs[k].append(d_use)
                status = "씀"
            time_rows.append({"scene": sc, "kind": k, "status": status,
                              "f5_cam_ts_ms": "" if f5t is None else f5t[0], "f5_frame": "" if f5t is None else f5t[1],
                              "f5_minus_gt_s": "" if d_use is None else round(d_use, 4),
                              "labeler_gap_s": "" if lab_gap is None else round(lab_gap, 4)})
    all_d = [x for k in KINDS for x in diffs[k]]
    all_inter = [x for k in KINDS for x in inter[k]]
    times = {"by_kind": {k: stat(diffs[k]) | {"excluded": excl[k]} for k in KINDS}, "all": stat(all_d),
             "labeler_gap": {"by_kind": {k: stat(inter[k]) for k in KINDS}, "all": stat(all_inter)} if len(gts) == 2 else None,
             "time_pass": None if not all_d else stat(all_d)["abs_median_s"] <= tol_s}      # 값이 없으면 None

    for sc in scenes:
        row = {"scene": sc, "trial_id": gts[0][sc]["trial_id"]}
        for k in HAS:
            row[f"f5_{k}"] = f5[sc]["has"][k]
        for li, g in enumerate(gts, 1):
            for k in HAS:
                row[f"gt{li}_{k}"] = g[sc]["has"][k]
            row[f"ok{li}"] = int(all(f5[sc]["has"][k] == g[sc]["has"][k] for k in JUDGE))
        row["f5_events"] = " | ".join(f5[sc]["event_states"])
        row["f5_release_after_contact_only"] = f5[sc]["n_release_contact_only"]
        trial_rows.append(row)

    dev = deviations(len(gts), pass_n, tol_s, neg_max)
    acc_pass = all(l["pass"] for l in labelers)
    neg_pass = all(l["neg_pass"] for l in labelers)
    summary = {"script_sha1": script_sha1(), "rule_deviation": bool(dev), "rule_deviation_why": dev,
               "overall_pass": bool(acc_pass and neg_pass and times["time_pass"] is True),
               "neg_pass": neg_pass,
               "rule": {"pass_n": pass_n, "tol_s": tol_s, "neg_max": neg_max, "n_gt": len(gts), "locked": dict(LOCKED), "judge": list(JUDGE),
                        "release": "잡기나 들기를 거치고 놓기로 끝난 쥠 사건만", "grasp": "잡기 또는 들기"},
               "trials": len(scenes), "labelers": labelers,
               "accuracy_pass": acc_pass,
               "labeler_disagree_trials": len(disagree), "labeler_disagree_judge_trials": sum(1 for d in disagree if d["judge_kinds"]),
               "labeler_disagree": disagree,
               "f5_release_after_contact_only_total": sum(f5[s]["n_release_contact_only"] for s in scenes),
               "f5_grasp_state_trials": sum(1 for s in scenes if f5[s]["times"]["grasp"] is not None),
               "times": times}
    return summary, trial_rows, time_rows


def write_csv(path, rows):
    with io.open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", action="append", required=True, help="정답 CSV (표시자마다 한 번, 최대 2번)")
    p.add_argument("--f5-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pass-n", type=int, default=18)
    p.add_argument("--tol-s", type=float, default=0.3)
    p.add_argument("--neg-max", type=int, default=1, help="표시자마다 음성 잘못 들기 허용 수")
    p.add_argument("--allow-deviation", action="store_true",
                   help="잠긴 조건(--gt 2개, 18, 0.3, 1)과 달라도 돌린다. 요약에 rule_deviation이 남는다 (시연 채점에는 쓰지 않음)")
    a = p.parse_args(argv)
    if len(a.gt) > 2:
        p.error("--gt는 최대 2번")
    dev = deviations(len(a.gt), a.pass_n, a.tol_s, a.neg_max)
    if dev and not a.allow_deviation:
        p.error("잠긴 실행 조건과 다릅니다: " + "; ".join(dev) + " (시험으로 돌리려면 --allow-deviation)")
    summary, trial_rows, time_rows = score([load_gt(g) for g in a.gt], a.f5_dir, a.pass_n, a.tol_s, a.neg_max)
    summary["inputs"] = {"gt": a.gt, "f5_dir": a.f5_dir}
    os.makedirs(a.out, exist_ok=True)
    write_csv(os.path.join(a.out, "score_trials.csv"), trial_rows)
    write_csv(os.path.join(a.out, "score_times.csv"), time_rows)
    with io.open(os.path.join(a.out, "score_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    for l in summary["labelers"]:
        print(f"표시자 {l['labeler']} {l['name']}: 판 맞음 {l['trials_ok']}/{l['trials']} ({'통과' if l['pass'] else '미달'}, 기준 {a.pass_n}), "
              f"음성 잘못 들기 {l['false_lift']}/{l['neg_trials']} ({'통과' if l['neg_pass'] else '미달'}, 허용 {a.neg_max}), 틀린 판 {l['wrong_trials']}")
    print(f"사건 정확도 통과: {summary['accuracy_pass']} · 표시자끼리 갈린 판 {summary['labeler_disagree_trials']} (판정 셋에서 {summary['labeler_disagree_judge_trials']})")
    t = summary["times"]
    for k in KINDS:
        s = t["by_kind"][k]
        print(f"  {k:8s} n={s['n']:2d} |차이| 중앙 {s['abs_median_s']} p95 {s['abs_p95_s']} 초, 뺌 {s['excluded']}")
    print(f"  전체     n={t['all']['n']} |차이| 중앙 {t['all']['abs_median_s']} p95 {t['all']['abs_p95_s']} 초 → 시간 기준(≤ {a.tol_s}) {'값 없음' if t['time_pass'] is None else ('통과' if t['time_pass'] else '미달')}")
    if t["labeler_gap"]:
        print(f"  표시자 사이 차이 n={t['labeler_gap']['all']['n']} 중앙 {t['labeler_gap']['all']['abs_median_s']} p95 {t['labeler_gap']['all']['abs_p95_s']} 초")
    print(f"최종 overall_pass: {summary['overall_pass']} (사건 {summary['accuracy_pass']}, 음성 {summary['neg_pass']}, 시간 {t['time_pass']}) · 스크립트 sha1 {summary['script_sha1'][:10]}")
    if summary["rule_deviation"]:
        print("주의: 잠긴 조건과 다르게 돌렸습니다 (rule_deviation) →", "; ".join(summary["rule_deviation_why"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""잡기 녹화 나란히 실행 결과 정리 (PC, numpy만) — 5-c 통과 기준 3개와 5-b 손가락 자료.

  python grasp_eval.py <runs 폴더> <cue json 폴더> <결과 폴더> [--eye 눈 표시.csv]
  --eye: 눈 표시 구간을 csv로 준다 (열: object,kind,start,end,note. kind = present/hold, 구간은 [start, end)). 안 주면 아래 EYE(12-06 녹화)를 쓴다.
         물체 이름은 장면 이름에서 grasp_를 뗀 것 (grasp_tumbler_2 → tumbler_2). 쓴 구간은 결과 폴더의 grasp_eye_used.csv에 그대로 적는다.
  경고: 손이 잡힌 프레임이 눈 표시 "있음" 구간 ±8프레임 밖에 있으면 경고를 낸다 (눈 표시가 틀렸거나 손이 아닌 것을 잡은 것).

입력
  <runs>/<시각>_grasp_<물체>_<방식>[_all]/frames.csv, summary.json   grasp_pair.py가 Jetson에서 만든 것
  <cues>/grasp_<물체>.json                                           녹화 때 저장된 지시문 시각 (cue_events의 cam_ts_ms)
구간 — 두 가지로 나눈다
  눈 표시 (주 기준): 녹화를 10프레임(0.67초)마다 한 장씩 보고 표시한 구간. 경계는 ±5프레임. 아래 EYE.
      있음 = 손이 화면에 보임, 쥠 = 손이 물체를 쥐거나 들고 있음 (다가오는 중·놓고 빼는 중은 뺌).
      지시문 시각과 실제 동작이 어긋나서 (텀블러는 3번만 잡음, "손 화면 밖" 지시 중에도 손이 있음) 이쪽을 주 기준으로 쓴다.
  지시문 (참고): 잡기 4초 + 놓기 3초 = 손 구간, 밖 1초. 카메라 시각 기준.
5-c (실시간 재생 실행): 짝맞춤 % (>= 95), 전체 FPS (>= 14.5), 손 구간의 손 추적 ms p95 (<= 60), 같은 구간 66.7ms 초과 비율.
  손 구간 = 눈 표시 "있음" 구간의 앞뒤 8프레임(0.5초)까지 (들어오고, 가리고, 나가는 구간). 지시문 기준 값도 같이 적는다.
5-b (버리지 않는 실행 _all): 물체마다 손 잡힘 %, 손끝 깊이 쓸 수 있는 비율, 보이는 손가락 비율.
  보이는 손가락 = 손끝 5x5 깊이가 있고, 손목 깊이 ±15cm 안이고, 물체 깊이보다 2cm 넘게 멀지 않음 (기획서 F4).
  물체 깊이 = 손 박스가 물체 박스와 겹치기 전 마지막 값 (기획서 F5). 물체 박스는 COCO yolo11n의 가장 높은 점수 검출.
  물체 깊이가 아직 없는 프레임(물체가 한 번도 안 잡힌 채 손이 온 경우)은 보임을 판정할 수 없어 비율에서 뺀다 (판정 가능 % 열).
  다가오기 = 쥠 시작 전 1초(15프레임), 빼기 = 쥠 끝난 뒤 1초. 둘 다 "있음" 구간 안만.
  쥠 구간은 놓인 높이와 들어 올림으로 다시 나눈다. 들어 올림 = 깊이가 있는 손끝들의 중앙값이 물체 깊이 기준보다 3cm 넘게 가까움.
      들어 올린 동안에는 기준(놓여 있을 때 깊이)이 옛 값이라 손끝이 거의 다 "보임"으로 나온다. 그래서 따로 적는다.
손 추적 ms를 상태로 나눔: 이어 잡힘(앞 프레임도 잡힘), 새로 잡힘(앞 프레임은 못 잡음), 못 잡음(손바닥 찾기만 돌고 끝).
2차 묶음 (격프레임·잘라 넣기·웹 화면 쉼): summary.json의 variant와 웹 화면 상태로 나눠 같은 기준을 적는다.
  격프레임에서는 손 추적에 보낸 프레임(sent=1)만 손 ms와 짝맞춤을 센다. 2프레임 예산(133.3ms) 초과 비율도 같이 적는다.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

TIPS = (4, 8, 12, 16, 20)
TIP_NAME = {4: "엄지", 8: "검지", 12: "중지", 16: "약지", 20: "새끼"}
KIND = {"잡아 들기": "잡기", "손 빼기": "놓기", "화면 밖": "밖"}
OBJ = ("tumbler", "box", "mouse")
MARGIN = 8  # 손 구간 = 있음 구간 앞뒤 8프레임 (0.5초)
NEAR = 15  # 다가오기·빼기 = 쥠 앞뒤 15프레임 (1초)
LIFT = 30.0  # 손끝 중앙값이 물체 깊이 기준보다 이만큼(mm) 넘게 가까우면 들어 올림
# 눈으로 표시한 구간 [시작, 끝) — 버리지 않는 실행의 프레임 번호 (0~599, 15fps). 10프레임마다 본 것이라 경계는 ±5프레임.
EYE = {
    "tumbler": {"present": [(20, 228), (265, 405)], "hold": [(55, 205), (285, 375)],
                "note": "잡은 것 2번 (첫 번째는 놓지 않고 2번 들어 올림 = 들어 올리기 3번). 405프레임 뒤로는 손이 안 나옴 (지시 4·5번째는 안 함)"},
    "box": {"present": [(8, 425), (455, 535)], "hold": [(28, 88), (108, 188), (228, 318), (358, 418), (468, 528)],
            "note": "잡은 것 5번. 1~4번 사이에는 손이 화면 가장자리에 남아 있음"},
    "mouse": {"present": [(18, 135), (158, 285), (298, 600)], "hold": [(45, 135), (175, 275), (325, 405), (445, 535), (565, 600)],
              "note": "잡은 것 5번. 5번째는 녹화가 끝날 때 쥐고 있음"},
}


def read_csv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fnum(v):
    return float(v) if v not in ("", None) else np.nan


def load_cues(p):
    j = json.load(open(p, encoding="utf-8"))
    ev = j["cue_events"]
    out = []
    for i, e in enumerate(ev):
        kind = next(v for k, v in KIND.items() if k in e["text"])
        end = ev[i + 1]["cam_ts_ms"] if i + 1 < len(ev) else j["rec_end_cam_ts_ms"] + 1e9
        out.append({"start": e["cam_ts_ms"], "end": end, "kind": kind, "attempt": (e["step"] - 1) // 3 + 1})
    return out


def tag(rows, cues):
    """프레임마다 지시문 (구간 종류, 시도 번호). 첫 지시문 전 프레임은 ("앞", 0)."""
    out = []
    for r in rows:
        ts = float(r["cam_ts_ms"])
        c = next((c for c in cues if c["start"] <= ts < c["end"]), None)
        out.append((c["kind"], c["attempt"]) if c else ("앞", 0))
    return out


def in_spans(idx, spans, margin=0):
    m = np.zeros(len(idx), bool)
    for a, b in spans:
        m |= (idx >= a - margin) & (idx < b + margin)
    return m


def variant(s):
    v = s.get("variant") or {}
    he, cr, le = v.get("hand_every", 1), v.get("crop", 0), v.get("lost_every", 1)
    if he > 1 and cr:
        return "(가) 격프레임+잘라 넣기"
    if he > 1:
        return "격프레임"
    if cr:
        return "잘라 넣기"
    if le > 1:
        return "(나) 놓친 동안만 격프레임"
    return "기본"


def pct(x):
    return round(100.0 * float(np.mean(x)), 1) if len(x) else ""


def p95(x):
    return round(float(np.percentile(x, 95)), 1) if len(x) else ""


def med(x):
    return round(float(np.median(x)), 1) if len(x) else ""


def load_eye(p):
    eye = {}
    for r in read_csv(p):
        e = eye.setdefault(r["object"], {"present": [], "hold": [], "note": ""})
        e[r["kind"]].append((int(r["start"]), int(r["end"])))
        if r.get("note"):
            e["note"] = r["note"]
    return eye


def main():
    global EYE, OBJ
    argv = sys.argv[1:]
    if "--eye" in argv:
        i = argv.index("--eye")
        EYE = load_eye(argv[i + 1])
        del argv[i:i + 2]
    runs, cues_dir, out = argv[:3]
    os.makedirs(out, exist_ok=True)
    dirs = [d for d in sorted(glob.glob(os.path.join(runs, "*"))) if os.path.exists(os.path.join(d, "summary.json"))]
    found = []
    for d in dirs:
        o = json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))["scene"].replace("grasp_", "")
        if o not in found:
            found.append(o)
    OBJ = tuple([o for o in OBJ if o in found] + [o for o in found if o not in OBJ])  # 실행에 나온 물체만, 원래 순서 먼저
    miss = [o for o in OBJ if o not in EYE]
    if miss:
        sys.exit(f"눈 표시 구간이 없는 물체: {miss} (--eye csv에 넣어 주세요)")
    cues = {o: load_cues(os.path.join(cues_dir, f"grasp_{o}.json")) for o in OBJ}
    write_csv(os.path.join(out, "grasp_eye_used.csv"),
              [{"object": o, "kind": k, "start": a, "end": b, "note": EYE[o]["note"]} for o in OBJ for k in ("present", "hold") for a, b in EYE[o][k]])
    warns = []
    # 프레임 번호 = 카메라 프레임 번호(fnum) - 녹화 첫 번호. 버리지 않는 실행에서 구한다 (실시간 실행은 프레임을 건너뜀).
    first = {}
    for d in dirs:
        if d.endswith("_all"):
            rows = read_csv(os.path.join(d, "frames.csv"))
            first[json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))["scene"].replace("grasp_", "")] = int(rows[0]["fnum"])
    c_rows, o_rows, g_rows, cue_rows, st_rows, lines = [], [], [], [], [], []

    def say(s=""):
        print(s)
        lines.append(s)

    for d in dirs:
        s = json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))
        obj = s["scene"].replace("grasp_", "")
        rows = read_csv(os.path.join(d, "frames.csv"))
        idx = np.array([int(r["fnum"]) for r in rows]) - first[obj]
        tags = tag(rows, cues[obj])
        kinds = np.array([k for k, _ in tags])
        hand_ms = np.array([fnum(r["hand_ms"]) for r in rows])
        has = ~np.isnan(hand_ms)
        got = np.array([r["hand"] == "1" for r in rows])
        sent = np.array([r.get("sent", "1") != "0" for r in rows])  # 1차 실행에는 sent 열이 없다 (모두 보냄)
        dash = s["dashboard_before"]
        dash_state = "쉼" if dash.get("on") and dash.get("camera_open") is False else ("켜짐" if dash.get("on") else "꺼짐")
        batch = "2차" if "2차" in s.get("note", "") or "격프레임만" in s.get("note", "") else ("1차" if "5-c 묶음" in s.get("note", "") or "5-b" in s.get("note", "") else "시험")
        present, hold = in_spans(idx, EYE[obj]["present"]), in_spans(idx, EYE[obj]["hold"])
        seg = hand_ms[in_spans(idx, EYE[obj]["present"], MARGIN) & has]
        seg_cue = hand_ms[np.isin(kinds, ("잡기", "놓기")) & has]
        rest = hand_ms[~in_spans(idx, EYE[obj]["present"], MARGIN) & has]
        si = np.nonzero(sent)[0]  # 손 추적에 보낸 프레임만 차례로
        got_s, ms_s = got[si], hand_ms[si]
        prev = np.concatenate([[False], got_s[:-1]])
        segm = in_spans(idx[si], EYE[obj]["present"], MARGIN) & has[si]
        for label, m in (("이어 잡힘", got_s & prev), ("새로 잡힘", got_s & ~prev), ("못 잡음", ~got_s)):
            x = ms_s[segm & m]
            st_rows.append({"run": os.path.basename(d), "object": obj, "mode": s["mode"], "realtime": int(s["realtime"]), "note": s.get("note", ""),
                            "batch": batch, "variant": variant(s), "dashboard": dash_state,
                            "state": label, "frames": int(len(x)), "share_pct": round(100.0 * len(x) / max(1, int(segm.sum())), 1),
                            "med_ms": med(x), "p95_ms": p95(x), "over60_pct": pct(x > 60.0), "over66_pct": pct(x > 66.7),
                            "share_of_over60_pct": round(100.0 * float((x > 60.0).sum()) / max(1, int((ms_s[segm] > 60.0).sum())), 1)})
        seg_sent = in_spans(idx, EYE[obj]["present"], MARGIN) & sent
        outside = got & sent & ~in_spans(idx, EYE[obj]["present"], MARGIN)  # 손이 새로 잡힌 프레임(보낸 것)인데 "있음" ±8 밖
        if outside.any():
            warns.append(f"경고: {os.path.basename(d)} — 손이 잡힌 프레임 {int(outside.sum())}개가 눈 표시 있음 ±{MARGIN}프레임 밖 (프레임 {[int(v) for v in idx[outside][:12]]}{' …' if outside.sum() > 12 else ''})")
        c1, c2, c3 = s["paired_pct"] >= 95.0, s["fps"] >= 14.5, (len(seg) > 0 and np.percentile(seg, 95) <= 60.0)
        c_rows.append({
            "run": os.path.basename(d), "object": obj, "mode": s["mode"], "realtime": int(s["realtime"]),
            "batch": batch, "variant": variant(s), "dashboard": dash_state, "sent_pct": s.get("sent_pct", 100.0),
            "frames": s["frames"], "bag_frames": s["bag_fnum_span"], "wall_s": s["wall_s"], "fps": s["fps"],
            "paired_pct": s["paired_pct"], "hand_pct": s["hand_pct"],
            **{f"{k[:-3]}_med": v["med"] for k, v in s["stages"].items()}, **{f"{k[:-3]}_p95": v["p95"] for k, v in s["stages"].items()},
            "hand_seg_frames": int(len(seg)), "hand_seg_med_ms": med(seg), "hand_seg_p95_ms": p95(seg), "hand_seg_over66_pct": pct(seg > 66.7),
            "hand_seg_over133_pct": pct(seg > 133.3), "hand_found_seg_pct": pct(got[seg_sent]), "hand_outside_present8": int(outside.sum()),
            "hand_avail_present_pct": pct(got[present]), "hand_avail_hold_pct": pct(got[hold]),  # 처리한 프레임 중 손 결과가 있는 비율 (앞 결과를 이어 쓴 프레임 포함)
            "cue_seg_p95_ms": p95(seg_cue), "cue_seg_over66_pct": pct(seg_cue > 66.7),
            "no_hand_p95_ms": p95(rest), "hand_tracked_med_ms": med(hand_ms[got & has]), "hand_tracked_p95_ms": p95(hand_ms[got & has]),
            "hand_lost_med_ms": med(hand_ms[present & ~got & has]), "hand_lost_p95_ms": p95(hand_ms[present & ~got & has]),
            "all_over66_pct": s["hand_over_66_7_pct"], "hand_max_ms": s["hand_ms_max"],
            "cpu_main": s["cpu_cores"]["main_process"], "cpu_hand": s["cpu_cores"]["hand"], "cpu_system": s["cpu_cores"]["system_busy"],
            "dash_on": int(bool(s["dashboard_before"].get("on"))), "dash_fps_before": s["dashboard_before"].get("fps"),
            "dash_fps_after": s["dashboard_after"].get("fps"), "dash_yolo_ms": s["dashboard_before"].get("yolo_ms"),
            "pass_pair": int(c1), "pass_fps": int(c2), "pass_hand_p95": int(c3), "pass_all": int(c1 and c2 and c3), "note": s.get("note", "")})

        if not d.endswith("_all"):
            continue
        # ----- 5-b: 버리지 않는 실행 -----
        ov = np.array([r["overlap"] == "1" for r in rows])
        ok = np.array([[r[f"ok{i}"] == "1" for i in TIPS] for r in rows])
        vis = np.array([[r[f"vis{i}"] == "1" for i in TIPS] for r in rows])
        det = np.array([r["det_cls"] != "" for r in rows])
        ref = np.array([r["obj_mm"] != "" for r in rows])
        objmm = np.array([fnum(r["obj_mm"]) for r in rows])
        tipd = np.array([[fnum(r[f"d{i}"]) if r[f"ok{i}"] == "1" else np.nan for i in TIPS] for r in rows])
        anytip = ~np.all(np.isnan(tipd), axis=1)
        tipmed = np.array([np.nanmedian(x) if a else np.nan for x, a in zip(tipd, anytip)])
        lift = anytip & ref & (tipmed < objmm - LIFT)
        diff = np.array([[fnum(r[f"d{i}"]) - fnum(r["obj_mm"]) if r[f"ok{i}"] == "1" else np.nan for i in TIPS] for r in rows])

        def cell(m, label, extra=None):
            h = m & got
            hr = h & ref  # 판정 가능 = 손이 잡혔고 물체 깊이 기준도 있음
            dd = diff[hr][~np.isnan(diff[hr])]
            ht, hl = hr & anytip & ~lift, hr & lift
            return {"object": obj, "segment": label, **(extra or {}), "frames": int(m.sum()), "hand_frames": int(h.sum()), "hand_pct": pct(got[m]),
                    "judged_frames": int(hr.sum()), "judged_of_hand_pct": pct(ref[h]),
                    "tip_depth_ok_pct": pct(ok[h].ravel()), "visible_pct": pct(vis[hr].ravel()),
                    "ge1_visible_of_hand_pct": pct(vis[hr].sum(1) >= 1), "ge2_visible_of_hand_pct": pct(vis[hr].sum(1) >= 2),
                    "ge1_visible_of_all_pct": pct((vis[m].sum(1) >= 1) & got[m] & ref[m]), "ge2_visible_of_all_pct": pct((vis[m].sum(1) >= 2) & got[m] & ref[m]),
                    "over20mm_pct": pct(dd > 20.0),
                    "table_frames": int(ht.sum()), "visible_table_pct": pct(vis[ht].ravel()), "ge1_visible_table_pct": pct(vis[ht].sum(1) >= 1),
                    "lifted_frames": int(hl.sum()), "visible_lifted_pct": pct(vis[hl].ravel()),
                    "ref_mm_values": "/".join(f"{v:g}" for v in sorted(set(objmm[hr].tolist()))[:8]),
                    "overlap_of_hand_pct": pct(ov[h]), "object_detected_pct": pct(det[m]),
                    "tip_minus_obj_mm_med": med(dd), "tip_minus_obj_mm_p10": round(float(np.percentile(dd, 10)), 1) if len(dd) else "",
                    "tip_minus_obj_mm_p90": round(float(np.percentile(dd, 90)), 1) if len(dd) else "",
                    **{f"vis_{TIP_NAME[i]}": pct(vis[hr][:, k]) for k, i in enumerate(TIPS)}}
        o_rows.append(cell(present, "있음 (손이 화면에 보임)"))
        o_rows.append(cell(hold, "쥠 (쥐거나 들고 있음)"))
        o_rows.append(cell(present & ~hold, "그 밖 (있음 - 쥠)"))
        o_rows.append(cell(present & in_spans(idx, [(a - NEAR, a) for a, _ in EYE[obj]["hold"]]), "다가오기 (쥠 전 1초)"))
        o_rows.append(cell(present & in_spans(idx, [(b, b + NEAR) for _, b in EYE[obj]["hold"]]), "빼기 (쥠 뒤 1초)"))
        o_rows.append(cell(~in_spans(idx, EYE[obj]["present"], MARGIN), "없음 (있음 구간 0.5초 밖)"))
        for k, (a, b) in enumerate(EYE[obj]["hold"]):
            g_rows.append(cell((idx >= a) & (idx < b), f"쥠 {k + 1}번", {"from": a, "to": b}))
        for label in ("잡기", "놓기", "밖"):
            m = kinds == label
            cue_rows.append({"object": obj, "cue": label, "frames": int(m.sum()), "hand_pct": pct(got[m]), "eye_present_pct": pct(present[m]),
                             "eye_hold_pct": pct(hold[m])})

    write_csv(os.path.join(out, "grasp_5c_runs.csv"), c_rows)
    write_csv(os.path.join(out, "grasp_5b_objects.csv"), o_rows)
    write_csv(os.path.join(out, "grasp_5b_holds.csv"), g_rows)
    write_csv(os.path.join(out, "grasp_cue_vs_eye.csv"), cue_rows)
    write_csv(os.path.join(out, "grasp_5c_hand_state.csv"), st_rows)

    say(f"== 손 검출이 눈 표시 있음 ±{MARGIN}프레임 밖인지 (실행 {len(dirs)}개 중 경고 {len(warns)}개) ==")
    for w_ in warns:
        say(w_)
    say()
    say("== 눈으로 표시한 구간 ==")
    for o in OBJ:
        say(f"{o:8s} 있음 {EYE[o]['present']}  쥠 {EYE[o]['hold']}  — {EYE[o]['note']}")
    say()
    say("== 지시문 구간과 실제 동작 (버리지 않는 실행) ==")
    for r in cue_rows:
        say(f"{r['object']:8s} 지시 {r['cue']}: {r['frames']}프레임 중 눈 표시 있음 {r['eye_present_pct']}%, 쥠 {r['eye_hold_pct']}%, 손 잡힘 {r['hand_pct']}%")
    say()
    say("== 5-c 나란히 실행 (실시간 재생, 웹 화면 켜짐). 손 구간 = 눈 표시 있음 ±0.5초 ==")
    say("물체     방식     프레임   FPS    짝맞춤  손구간 p95 (지시문 기준)  66.7ms 초과  yolo 중앙/p95  손 중앙/p95   CPU 메인/손/전체  통과(짝·FPS·손)")
    for r in c_rows:
        if r["realtime"] and r["batch"] == "1차":
            say(f"{r['object']:8s} {r['mode']:8s} {r['frames']}/{r['bag_frames']}  {r['fps']:5.2f}  {r['paired_pct']:5.1f}%  {r['hand_seg_p95_ms']:6}ms ({r['cue_seg_p95_ms']})       "
                f"{r['hand_seg_over66_pct']:5}%     {r['yolo_med']}/{r['yolo_p95']}   {r['hand_med']}/{r['hand_p95']}   "
                f"{r['cpu_main']}/{r['cpu_hand']}/{r['cpu_system']}   {'OX'[1 - r['pass_pair']]}{'OX'[1 - r['pass_fps']]}{'OX'[1 - r['pass_hand_p95']]}")
    say()
    say("== 손 추적 ms: 손이 잡혔을 때와 (손이 있는데) 못 잡았을 때 ==")
    for r in c_rows:
        if r["batch"] == "1차":
            say(f"{r['object']:8s} {r['mode']:8s}{' 버리지 않음' if not r['realtime'] else ''}: 잡힘 중앙 {r['hand_tracked_med_ms']} / p95 {r['hand_tracked_p95_ms']}ms, "
                f"못 잡음 중앙 {r['hand_lost_med_ms']} / p95 {r['hand_lost_p95_ms']}ms, 손 없는 구간 p95 {r['no_hand_p95_ms']}ms")
    say()
    say("== 손 구간 안 손 추적 ms를 상태로 나눔 (실시간 process) ==")
    for r in st_rows:
        if r["realtime"] and r["mode"] == "process" and r["batch"] == "1차":
            say(f"{r['object']:8s} {r['state']:6s}: {r['frames']:3d}프레임 ({r['share_pct']:5}%)  중앙 {r['med_ms']} / p95 {r['p95_ms']}ms  60ms 초과 {r['over60_pct']}%  "
                f"(60ms 초과 프레임 중 {r['share_of_over60_pct']}%)")
    say()
    say("== 5-c 2차 묶음 (별도 프로세스, 실시간). 같은 기준 3개, 손 ms는 손 추적에 보낸 프레임만 ==")
    say("웹 화면  방식                         물체      프레임   FPS    보냄    짝맞춤  손구간 p95  66.7 초과  133.3 초과  손 찾음(손구간)  손 중앙  CPU 메인/손/전체  통과")
    order = ["기본", "격프레임", "(가) 격프레임+잘라 넣기", "잘라 넣기", "(나) 놓친 동안만 격프레임"]
    for r in sorted([r for r in c_rows if r["batch"] == "2차"], key=lambda r: (r["dashboard"] != "쉼", order.index(r["variant"]), OBJ.index(r["object"]))):
        say(f"{r['dashboard']:4s}  {r['variant']:22s}  {r['object']:8s} {r['frames']}/{r['bag_frames']}  {r['fps']:5.2f}  {r['sent_pct']:5.1f}%  {r['paired_pct']:5.1f}%  "
            f"{r['hand_seg_p95_ms']:6}ms   {r['hand_seg_over66_pct']:5}%    {r['hand_seg_over133_pct']:5}%     {r['hand_found_seg_pct']:5}%      {r['hand_seg_med_ms']:5}   "
            f"{r['cpu_main']}/{r['cpu_hand']}/{r['cpu_system']}   {'OX'[1 - r['pass_pair']]}{'OX'[1 - r['pass_fps']]}{'OX'[1 - r['pass_hand_p95']]}")
    say()
    say("== 2차 묶음: 손 구간 안 손 ms를 상태로 나눔 ==")
    for r in sorted([r for r in st_rows if r["batch"] == "2차"], key=lambda r: (r["dashboard"] != "쉼", order.index(r["variant"]), OBJ.index(r["object"]))):
        say(f"{r['dashboard']:4s}  {r['variant']:22s}  {r['object']:8s} {r['state']:6s}: {r['frames']:3d}프레임 ({r['share_pct']:5}%)  중앙 {r['med_ms']} / p95 {r['p95_ms']}ms  60ms 초과 {r['over60_pct']}%")
    say()
    say("== 5-b 물체별 (버리지 않는 실행, process) ==")
    say("물체     구간                          프레임  손 잡힘  판정 가능(잡힌 것 중)  손끝 깊이  보이는 손가락  손끝 1개+ (판정 중 / 전체 중)  2개+ (판정 중 / 전체 중)  물체 검출  손끝-물체 깊이 mm (10%/중앙/90%)  2cm 넘게 먼 손끝")
    for r in o_rows:
        say(f"{r['object']:8s} {r['segment']:26s} {r['frames']:5d}  {str(r['hand_pct']):>5}%   {str(r['judged_of_hand_pct']):>5}%   {str(r['tip_depth_ok_pct']):>5}%    {str(r['visible_pct']):>5}%       "
            f"{str(r['ge1_visible_of_hand_pct']):>5}% / {str(r['ge1_visible_of_all_pct']):>5}%            {str(r['ge2_visible_of_hand_pct']):>5}% / {str(r['ge2_visible_of_all_pct']):>5}%        "
            f"{str(r['object_detected_pct']):>5}%   {r['tip_minus_obj_mm_p10']}/{r['tip_minus_obj_mm_med']}/{r['tip_minus_obj_mm_p90']}   {r['over20mm_pct']}%")
    say()
    say("== 5-b 쥠 구간을 놓인 높이와 들어 올림으로 나눔 (판정 가능 프레임) ==")
    for r in o_rows:
        if r["segment"].startswith("쥠"):
            say(f"{r['object']:8s} 판정 가능 {r['judged_frames']:3d}: 놓인 높이 {r['table_frames']:3d}프레임 보임 {r['visible_table_pct']}% (1개+ {r['ge1_visible_table_pct']}%), "
                f"들어 올림 {r['lifted_frames']:3d}프레임 보임 {r['visible_lifted_pct']}%")
    say()
    say("== 5-b 쥠 구간마다 ==")
    for r in g_rows:
        say(f"{r['object']:8s} {r['segment']} [{r['from']},{r['to']})  프레임 {r['frames']:3d}  손 {r['hand_frames']:3d} ({str(r['hand_pct']):>5}%)  판정 가능 {r['judged_frames']:3d}  깊이 {str(r['tip_depth_ok_pct']):>5}%  "
            f"보임 {str(r['visible_pct']):>5}%  1개+ {str(r['ge1_visible_of_hand_pct']):>5}% (전체 중 {str(r['ge1_visible_of_all_pct']):>5}%)  "
            f"엄지/검지/중지/약지/새끼 " + "/".join(str(r[f"vis_{TIP_NAME[i]}"]) for i in TIPS)
            + f"  놓인 높이 {r['table_frames']} 보임 {r['visible_table_pct']}% / 들어 올림 {r['lifted_frames']} 보임 {r['visible_lifted_pct']}%  기준 깊이 {r['ref_mm_values']}")
    with open(os.path.join(out, "grasp_eval.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

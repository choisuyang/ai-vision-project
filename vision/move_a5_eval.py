#!/usr/bin/env python3
"""move_a5 녹화(텀블러 옮기기)에서 A2 원래 값과 A2+EMA가 새 위치에 닿는 시간을 잰다 — 사다리 A의 A5 확정용 (검증봇 채점 기준).

  python3 move_a5_eval.py runs/pos3d_move_a5/<A5onA2 폴더> --meta bags/20261206_move_a5/move_a5.json \
      [--person runs/pos3d_move_a5/<person 폴더>] --out runs/move_a5_eval

입력
  run       pos3d.py --align --roi-median 30 --roi-trim-cm 5 --ema 0.3 결과 (X/Y/Z_raw_mm = A2, X/Y/Z_mm = A2+EMA 재생)
  --meta    녹화 .json (cue_events의 cam_ts_ms로 구간을 나눈다)
  --person  같은 녹화를 --classes person으로 돌린 결과 (손 가림 세기. 없으면 생략)
텀블러 고르기: 프레임마다 cup·bottle 박스 중 가장 큰 박스 (pos10_tumbler.py와 같음)
비교하는 값
  A2        X/Y/Z_raw_mm
  A5재생    X/Y/Z_mm (pos3d 재생 EMA. 끊김 1.0초를 처리 벽시계 t_s로 재서, 재생이 15fps보다 빠르면 실제보다 덜 끊긴다)
  A5실시간  같은 EmaTracker를 cam_ts_ms로 다시 돌린 값 (웹 화면처럼 15fps로 처리할 때와 같은 끊김)
  게이트없음  텀블러 A2 값에 α 0.3 EMA를 게이트·끊김 없이 (참고값, 판정에 안 씀)
채점 (검증봇 "move_a5 채점 기준")
  구간      밀기 지시(①②③④) cam_ts부터 다음 밀기 지시 cam_ts까지 (마지막은 녹화 끝까지)
  새 위치   다음 밀기 지시 직전 1초의 A2 중앙값. 그 1초에 텀블러가 5프레임보다 적게 잡히면 직전 마지막 15검출 (창을 결과에 적음)
  옛 위치   이 밀기 지시 직전 1초의 A2 중앙값 (같은 대체 규칙). 새−옛 20mm 미만이면 "움직임 없음"
  도달      새 위치에서 3D 10mm 안에 연속 5프레임, 그 첫 프레임. 텀블러가 안 잡힌 프레임이 끼면 끊김
  지연      A5 도달 − A2 도달 (cam_ts ms, 프레임)
  리셋      EMA 트랙이 새로 시작된 줄 (EMA == 원래 값, 녹화 첫 텀블러 줄 제외). 밀기 지시부터 그 값의 도달까지 사이에 있으면 "리셋 있음"
결과
  <out>/move_a5_moves.csv    밀기 지시마다 1줄
  <out>/move_a5_frames.csv   프레임마다 1줄 (텀블러 4가지 값, 리셋·까닭, 손 겹침)
  <out>/move_a5_eval.txt     화면에 찍은 것과 같은 요약
"""
import argparse
import csv
import json
import os

import numpy as np

TUMBLER = ("cup", "bottle")
ALPHA = 0.3
NEAR_MM, STREAK = 10.0, 5          # 도달: 10mm 안 연속 5프레임
WIN_MS, MIN_WIN, FALLBACK_N = 1000.0, 5, 15
MOVED_MM = 20.0                    # 새−옛이 이보다 작으면 움직임 없음
TIMEOUT_MS = 1000.0                # EmaTracker 끊김 기준
SERIES = ("A2", "A5r", "A5c", "NG")
NAMES = {"A2": "A2", "A5r": "A5재생", "A5c": "A5실시간", "NG": "게이트없음"}


def read_frames(path):
    with open(path, encoding="utf-8") as f:
        head, lines = [], []
        for line in f:
            (head if line.startswith("#") else lines).append(line)
    return head, list(csv.DictReader(lines))


def area(r):
    return (float(r["x2"]) - float(r["x1"])) * (float(r["y2"]) - float(r["y1"]))


def box(r):
    return tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))


def overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def xyz(r, raw):
    v = [r[k] for k in (("X_raw_mm", "Y_raw_mm", "Z_raw_mm") if raw else ("X_mm", "Y_mm", "Z_mm"))]
    return None if "" in v else np.array([float(x) for x in v])


class EmaTracker:
    """pos3d.py EmaTracker와 같은 계산. 새 트랙을 만든 까닭을 같이 돌려준다."""

    def __init__(self, alpha, gate_mm=100.0, timeout_s=1.0):
        self.alpha, self.gate, self.timeout = alpha, gate_mm, timeout_s
        self.tracks, self.last = [], {}

    def update(self, cls, xyz_, t):
        self.tracks = [tr for tr in self.tracks if t - tr["t"] <= self.timeout]
        best, best_d, near = None, self.gate, None
        for tr in self.tracks:
            if tr["cls"] != cls or tr.get("used_t") == t:
                continue
            d = float(np.linalg.norm(tr["xyz"] - xyz_))
            near = d if near is None else min(near, d)
            if d < best_d:
                best, best_d = tr, d
        why, self.last_d = "", (None if best is None else best_d)
        if best is None:
            if near is not None:
                why = f"게이트 {near:.0f}mm"
            elif cls not in self.last:
                why = f"{cls} 처음"
            elif self.last[cls] == t:
                why = "같은 프레임 두 번째 박스"
            else:
                why = f"끊김 {(t - self.last[cls]) * 1000:.0f}ms"
            best = {"cls": cls, "xyz": xyz_.copy(), "t": t}
            self.tracks.append(best)
        else:
            best["xyz"] = self.alpha * xyz_ + (1 - self.alpha) * best["xyz"]
            best["t"] = t
        best["used_t"] = t
        self.last[cls] = t
        return best["xyz"].copy(), why


def load(run, person_run):
    head, rows = read_frames(os.path.join(run, "frames.csv"))
    frames = {}
    for r in rows:
        frames.setdefault(int(r["frame"]), []).append(r)
    persons = {}
    if person_run:
        for r in read_frames(os.path.join(person_run, "frames.csv"))[1]:
            if r["cls"] == "person":
                persons.setdefault(int(r["frame"]), []).append(box(r))
    trk_c, trk_r = EmaTracker(ALPHA), EmaTracker(ALPHA)
    T, ng, prev_cls, last_box, rep_err, first = [], None, None, None, 0.0, True
    for fno in sorted(frames):
        rs_ = frames[fno]
        cam, ts = float(rs_[0]["cam_ts_ms"]), float(rs_[0]["t_s"])
        live, rep = {}, {}
        for i, r in enumerate(rs_):  # pos3d와 같은 순서로 모든 검출을 트래커에 넣는다
            raw = xyz(r, True) if r["cls"] and r["depth_zero"] != "1" else None
            if raw is None:
                continue
            live[i] = trk_c.update(r["cls"], raw, cam / 1000.0) + (trk_c.last_d,)  # 이어 붙인 트랙과의 거리 (게이트 여유 보기)
            rep[i] = trk_r.update(r["cls"], raw, ts)
            rep_err = max(rep_err, float(np.abs(rep[i][0] - xyz(r, False)).max()))
        d = {"frame": fno, "cam_ms": cam, "t_s": ts, "persons": persons.get(fno, [])}
        cand = [(i, r) for i, r in enumerate(rs_) if r["cls"] in TUMBLER]
        if cand:
            i, r = max(cand, key=lambda ir: area(ir[1]))
            if i in live:
                raw = xyz(r, True)
                ng = raw.copy() if ng is None else ALPHA * raw + (1 - ALPHA) * ng
                a5r = xyz(r, False)
                d.update(cls=r["cls"], conf=float(r["conf"]), n_box=len(cand), box=box(r), A2=raw, A5r=a5r, A5c=live[i][0], NG=ng.copy(),
                         why_r="" if first else rep[i][1], why_c="" if first else live[i][1], jump_c=live[i][2],
                         eq_r=(not first) and bool(np.all(np.abs(a5r - raw) < 0.006)),
                         cls_switch=prev_cls is not None and r["cls"] != prev_cls)
                prev_cls, last_box, first = r["cls"], box(r), False
        ref = d.get("box", last_box)
        d["hand"] = ref is not None and any(overlap(p, ref) for p in d["persons"])
        T.append(d)
    return head, T, rep_err


def position_before(tum, t):
    pts = [d for d in tum if t - WIN_MS <= d["cam_ms"] < t]
    how = "직전 1초"
    if len(pts) < MIN_WIN:
        pts = [d for d in tum if d["cam_ms"] < t][-FALLBACK_N:]
        how = f"1초 안 {len([d for d in tum if t - WIN_MS <= d['cam_ms'] < t])}검출뿐 → 직전 {len(pts)}검출"
    p = np.array([d["A2"] for d in pts])
    med = np.median(p, axis=0)
    return med, {"how": how, "n": len(pts), "from_ms": pts[0]["cam_ms"], "to_ms": pts[-1]["cam_ms"],
                 "spread_mm": float(np.linalg.norm(p - med, axis=1).max())}


def arrival(T, j0, j1, key, target):
    for j in range(j0, j1 - STREAK + 1):
        if all(key in T[k] and np.linalg.norm(T[k][key] - target) <= NEAR_MM for k in range(j, j + STREAK)):
            return j
    return None


def evaluate(T, meta):
    t0 = meta["bag_first_cam_ts_ms"]
    tum = [d for d in T if "A2" in d]
    pushes = [e for e in meta["cue_events"] if e["text"][:1] in "①②③④⑤⑥⑦⑧⑨"]
    end_ms = meta["bag_last_cam_ts_ms"] + 1.0
    idx = lambda t: next((j for j, d in enumerate(T) if d["cam_ms"] >= t), len(T))  # noqa: E731
    moves = []
    for k, e in enumerate(pushes):
        s = e["cam_ts_ms"]
        nxt = pushes[k + 1]["cam_ts_ms"] if k + 1 < len(pushes) else end_ms
        j0, j1 = idx(s), idx(nxt)
        old, old_w = position_before(tum, s)
        new, new_w = position_before(tum, nxt)
        dist = float(np.linalg.norm(new - old))
        m = {"cue": e["text"][:1], "text": e["text"], "push_s": (s - t0) / 1000, "end_s": (nxt - t0) / 1000,
             "old": old, "new": new, "dist_mm": dist, "old_w": old_w, "new_w": new_w, "moved": dist >= MOVED_MM,
             "frames": j1 - j0, "missed": sum(1 for d in T[j0:j1] if "A2" not in d),
             "hand": sum(1 for d in T[j0:j1] if d["hand"]),
             "hand_missed": sum(1 for d in T[j0:j1] if d["hand"] and "A2" not in d)}
        prev = [d for d in tum if d["cam_ms"] < s][-1:]
        seg = prev + [d for d in T[j0:j1] if "A2" in d]
        gaps = [(b["cam_ms"] - a["cam_ms"], a, b) for a, b in zip(seg, seg[1:])]
        g = max(gaps, key=lambda x: x[0]) if gaps else (0.0, None, None)
        m["gap_ms"] = g[0]
        m["gap_at_s"] = None if g[1] is None else ((g[1]["cam_ms"] - t0) / 1000, (g[2]["cam_ms"] - t0) / 1000)
        m["gaps_over_1s"] = sum(1 for x in gaps if x[0] > TIMEOUT_MS)
        if m["moved"]:
            start = next((j for j in range(j0, j1) if "A2" in T[j] and np.linalg.norm(T[j]["A2"] - old) > NEAR_MM), None)
            m["start_s"] = None if start is None else (T[start]["cam_ms"] - t0) / 1000
            m["start_frame"] = None if start is None else T[start]["frame"]
            for key in SERIES:
                a = arrival(T, j0, j1, key, new)
                m[f"arr_{key}"] = None if a is None else T[a]["frame"]
                m[f"arr_{key}_s"] = None if a is None else (T[a]["cam_ms"] - t0) / 1000
                m[f"arr_{key}_j"] = a
            a2 = m["arr_A2_j"]
            m["move_missed"] = None if a2 is None or start is None else sum(1 for d in T[start:a2 + 1] if "A2" not in d)
            m["move_hand"] = None if a2 is None or start is None else sum(1 for d in T[start:a2 + 1] if d["hand"])
            for key, why in (("A5r", "why_r"), ("A5c", "why_c"), ("NG", None)):
                a = m[f"arr_{key}_j"]
                if a is not None and a2 is not None:
                    m[f"delay_{key}_ms"] = T[a]["cam_ms"] - T[a2]["cam_ms"]
                    m[f"delay_{key}_fr"] = T[a]["frame"] - T[a2]["frame"]
                if why:
                    stop = a if a is not None else j1 - 1
                    m[f"resets_{key}"] = [(T[j]["frame"], T[j][why]) for j in range(j0, stop + 1) if T[j].get(why)]
                    m[f"switch_{key}"] = [T[j]["frame"] for j in range(j0, stop + 1) if T[j].get("cls_switch")]
                    # 움직임 시작부터 그 값의 도달까지 (정지 구간 리셋은 위치가 같아서 지연에 영향 없음)
                    m[f"move_resets_{key}"] = [x for x in m[f"resets_{key}"] if start is not None and x[0] >= T[start]["frame"]]
            if start is not None and m["arr_A5c_j"] is not None:
                jumps = [T[j]["jump_c"] for j in range(start, m["arr_A5c_j"] + 1) if T[j].get("jump_c") is not None]
                m["max_jump_mm"] = max(jumps) if jumps else None
        moves.append(m)
    return moves


def fmt3(v):
    return "(" + ", ".join(f"{x:.0f}" for x in v) + ")"


def report(moves, T, meta, rep_err, head):
    t0 = meta["bag_first_cam_ts_ms"]
    out = []
    p = out.append
    tum = [d for d in T if "A2" in d]
    p(f"move_a5 채점 ({meta.get('recorded')}, {meta['frames_in_bag']}프레임, {meta['bag_duration_s']}초, 텀블러 잡힌 프레임 {len(tum)}/{len(T)})")
    p(f"재생 EMA 재현 확인: pos3d X/Y/Z_mm과 이 스크립트 EmaTracker(t_s) 차이 최대 {rep_err:.3f}mm (반올림 0.01mm 수준이면 같은 계산)")
    p(f"손 겹침: person 박스가 텀블러 박스(안 잡힌 프레임은 마지막 박스)와 겹친 프레임 {sum(1 for d in T if d['hand'])}")
    p("")
    for m in moves:
        p(f"[{m['cue']}] 지시 {m['push_s']:.2f}초 ~ {m['end_s']:.2f}초 ({m['frames']}프레임): {m['text']}")
        p(f"   옛 위치 {fmt3(m['old'])}  창 {m['old_w']['how']} ({(m['old_w']['from_ms'] - t0) / 1000:.2f}~{(m['old_w']['to_ms'] - t0) / 1000:.2f}초, 흩어짐 최대 {m['old_w']['spread_mm']:.1f}mm)")
        p(f"   새 위치 {fmt3(m['new'])}  창 {m['new_w']['how']} ({(m['new_w']['from_ms'] - t0) / 1000:.2f}~{(m['new_w']['to_ms'] - t0) / 1000:.2f}초, 흩어짐 최대 {m['new_w']['spread_mm']:.1f}mm)")
        p(f"   이동 거리 {m['dist_mm']:.1f}mm → {'채점' if m['moved'] else '움직임 없음 (채점 안 함)'}")
        p(f"   텀블러 빠진 프레임 {m['missed']}/{m['frames']}, 손 겹침 {m['hand']} (그중 텀블러 빠짐 {m['hand_missed']}), "
          f"가장 긴 끊김 {m['gap_ms']:.0f}ms" + (f" ({m['gap_at_s'][0]:.2f}~{m['gap_at_s'][1]:.2f}초)" if m['gap_at_s'] else "")
          + f", 1초 넘는 끊김 {m['gaps_over_1s']}번")
        if not m["moved"]:
            continue
        p(f"   움직임 시작 {m['start_s']:.2f}초 (프레임 {m['start_frame']}, 지시 뒤 {m['start_s'] - m['push_s']:.2f}초), "
          f"A2 도달까지 텀블러 빠짐 {m['move_missed']}, 손 겹침 {m['move_hand']}")
        for key in SERIES:
            a = m[f"arr_{key}"]
            line = f"   {NAMES[key]:<6} 도달 " + ("없음" if a is None else f"프레임 {a} ({m[f'arr_{key}_s']:.3f}초)")
            if key != "A2" and f"delay_{key}_ms" in m:
                line += f"  지연 {m[f'delay_{key}_ms']:.1f}ms = {m[f'delay_{key}_fr']}프레임"
            if f"resets_{key}" in m:
                rs_ = m[f"resets_{key}"]
                line += "  리셋 " + ("없음" if not rs_ else "있음 " + ", ".join(f"f{f}({w})" for f, w in rs_))
                mr = m[f"move_resets_{key}"]
                line += f"; 움직임 중 리셋 {'없음' if not mr else ', '.join(f'f{f}' for f, _ in mr)}"
                if m[f"switch_{key}"]:
                    line += f"  cup↔bottle 바뀜 f{','.join(map(str, m[f'switch_{key}']))}"
            p(line)
        if m.get("max_jump_mm") is not None:
            p(f"   게이트 여유: 움직임 중 새 검출과 이어 붙인 트랙(A5실시간) 거리 최대 {m['max_jump_mm']:.1f}mm (게이트 100mm)")
        p("")
    p("기준 대입 (판정은 검증봇): 리셋 없는 이동의 EMA 지연 평균 0.5초 이하면 A5 확정 채택")
    for key in ("A5c", "A5r"):
        ok = [m for m in moves if m["moved"] and m.get(f"delay_{key}_ms") is not None and not m[f"resets_{key}"]]
        bad = [m for m in moves if m["moved"] and m[f"resets_{key}"]]
        if ok:
            mean = float(np.mean([m[f"delay_{key}_ms"] for m in ok]))
            fr = float(np.mean([m[f"delay_{key}_fr"] for m in ok]))
            verdict = "채택 조건 충족 (0.5초 이하)" if mean <= 500 else "0.5초 넘음 → α를 바꾼 다음 단계"
            p(f"   {NAMES[key]}: 리셋 없는 이동 {len(ok)}개 [{' '.join(m['cue'] for m in ok)}] 지연 평균 {mean:.1f}ms ({fr:.1f}프레임) → {verdict}"
              + (f"; 리셋 있어 뺀 이동 [{' '.join(m['cue'] for m in bad)}]" if bad else ""))
        else:
            p(f"   {NAMES[key]}: 리셋 없는 이동이 없음 → 판정 불가, 100mm 안쪽 이동으로 다시 녹화")
    p("")
    resets = [(d["frame"], (d["cam_ms"] - t0) / 1000, d["why_c"], d["why_r"]) for d in T if d.get("why_c") or d.get("why_r")]
    p(f"녹화 전체 텀블러 트랙 리셋 (A5실시간 {sum(1 for x in resets if x[2])}번, A5재생 {sum(1 for x in resets if x[3])}번; "
      f"EMA==원래 값 규칙으로 찾은 A5재생 {sum(1 for d in T if d.get('eq_r'))}번):")
    for f, s, c, r in resets:
        p(f"   f{f} {s:6.2f}초  실시간: {c or '-':<16} 재생: {r or '-'}")
    return out


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="pos3d.py 결과 폴더 (A2 + EMA 0.3)")
    ap.add_argument("--meta", required=True, help="녹화 .json (cue_events)")
    ap.add_argument("--person", help="같은 녹화의 --classes person 결과 폴더 (손 가림)")
    ap.add_argument("--out", default="runs/move_a5_eval")
    a = ap.parse_args()
    with open(a.meta, encoding="utf-8") as f:
        meta = json.load(f)
    head, T, rep_err = load(a.run, a.person)
    moves = evaluate(T, meta)
    lines = report(moves, T, meta, rep_err, head)
    os.makedirs(a.out, exist_ok=True)
    print("\n".join(lines))
    with open(os.path.join(a.out, "move_a5_eval.txt"), "w", encoding="utf-8") as f:
        f.write(f"# run {a.run} | meta {a.meta} | person {a.person}\n" + "\n".join(lines) + "\n")
    t0 = meta["bag_first_cam_ts_ms"]
    rows = []
    for d in T:
        r = {"frame": d["frame"], "t_cam_s": round((d["cam_ms"] - t0) / 1000, 4), "cam_ts_ms": d["cam_ms"], "t_s": d["t_s"],
             "cls": d.get("cls", ""), "conf": d.get("conf", ""), "n_box": d.get("n_box", 0)}
        for key in SERIES:
            for c, v in zip("XYZ", d[key] if key in d else ("", "", "")):
                r[f"{key}_{c}"] = "" if v == "" else round(float(v), 2)
        r.update(reset_A5c=d.get("why_c", ""), reset_A5r=d.get("why_r", ""), ema_eq_raw=int(d.get("eq_r", False)),
                 cls_switch=int(d.get("cls_switch", False)), hand=int(d["hand"]), persons=len(d["persons"]))
        rows.append(r)
    write_csv(os.path.join(a.out, "move_a5_frames.csv"), rows, list(rows[0].keys()))
    mrows = []
    for m in moves:
        r = {"cue": m["cue"], "push_s": round(m["push_s"], 3), "end_s": round(m["end_s"], 3), "moved": int(m["moved"]),
             "dist_mm": round(m["dist_mm"], 1), "old_xyz": fmt3(m["old"]), "new_xyz": fmt3(m["new"]),
             "new_X": round(float(m["new"][0]), 2), "new_Y": round(float(m["new"][1]), 2), "new_Z": round(float(m["new"][2]), 2),
             "new_window": m["new_w"]["how"], "new_spread_mm": round(m["new_w"]["spread_mm"], 1),
             "frames": m["frames"], "missed": m["missed"], "hand": m["hand"], "hand_missed": m["hand_missed"],
             "gap_ms": round(m["gap_ms"], 1), "gaps_over_1s": m["gaps_over_1s"], "start_s": m.get("start_s", "")}
        for key in SERIES:
            r[f"arr_{key}_frame"] = m.get(f"arr_{key}", "")
            r[f"arr_{key}_s"] = "" if m.get(f"arr_{key}_s") is None else round(m[f"arr_{key}_s"], 3)
        for key in ("A5r", "A5c", "NG"):
            r[f"delay_{key}_ms"] = "" if m.get(f"delay_{key}_ms") is None else round(m[f"delay_{key}_ms"], 1)
            r[f"delay_{key}_fr"] = m.get(f"delay_{key}_fr", "")
        for key in ("A5r", "A5c"):
            r[f"resets_{key}"] = " ".join(f"f{f}:{w}" for f, w in m.get(f"resets_{key}", []))
            r[f"move_resets_{key}"] = " ".join(f"f{f}:{w}" for f, w in m.get(f"move_resets_{key}", []))
        r["max_jump_mm"] = "" if m.get("max_jump_mm") is None else round(m["max_jump_mm"], 1)
        mrows.append(r)
    write_csv(os.path.join(a.out, "move_a5_moves.csv"), mrows, list(mrows[0].keys()))
    print(f"\n결과: {a.out}/move_a5_moves.csv, move_a5_frames.csv, move_a5_eval.txt")


if __name__ == "__main__":
    main()

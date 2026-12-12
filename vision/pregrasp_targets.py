# -*- coding: utf-8 -*-
"""MuJoCo 재생 앞 단계: 선행 두 가지를 넣고 잡기 전 목표점을 뽑는다 (PC, 읽기만) — AI 비전 프로젝트.

기준 문서: 01 기획/2026-12-10 로봇팔 관점 잡기 전 단계 기획.md (sha1 551b2bbb50) 6절 2단계.
바탕 코드: pregrasp_mvp1.py (sha1 6bc87ac2ad, 최종 컨펌본). 그 파일은 고치지 않고 불러 쓴다.
          민다/안 민다를 고르는 함수(choose_push) 하나만 실행 중에 바꿔 끼운다.
입력(읽기만): MVP-1과 같다 (_f6.jsonl, .json, .db3 깊이 프레임, gt csv 2개). 그림은 저장하지 않는다.
출력: --out 폴더에 prestep_effect.csv(세 방식의 MVP-1 수치), prestep_models.csv(모형마다 중심이 얼마나 옮겨졌나),
      targets.json(재생에 넘기는 목표점), targets_log.txt.
실행: python -X utf8 pregrasp_targets.py --out <폴더>

선행 두 가지 (개발총괄봇 권고, MVP-1 노트 11절)
  1. 높이 상한: 깊이 점 가운데 작업대 위 높이가 (모형 높이 + 40 mm)를 넘는 점을 뺀다.
  2. 옆면 점: 중심은 시선(카메라→앞면 점)을 작업대에 눌러 놓은 선 위에 둔다(MVP-1과 같다). 그 선 위 어디인지를
     "민다/안 민다" 둘 중 하나로 고르지 않고, 옆면 점(높이 ≤ 모형 높이 − 15 mm)만으로 푼다:
     옆면 점과 모형 겉면 사이 |부호 있는 거리| 중앙값이 가장 작은 자리 (0.5 mm 간격으로 훑음).
     옆면 점이 200개 안 되면 풀지 않고 민다/안 민다로 고른 자리를 그대로 쓴다 (표에 적음).
세 방식을 같은 입력으로 차례로 돌린다: r2 그대로 → 높이 상한만 → 높이 상한 + 옆면 점.

이 스크립트가 정한 것
  K. 높이 상한은 덩어리(이어진 화소)를 고른 뒤에 건다. 상한을 걸어 점이 200개 아래로 줄면 상한을 걸지 않는다 (표에 적음).
  L. 옆면 점으로 푸는 범위는 시선 선 위 −20 mm ~ (다 민 양 + 20 mm). 옆면 점은 고르게 3000개까지만 쓴다.
  M. 재생에 넘기는 판 = 정답 닿음 표시를 쓴 시연 15판 (MVP-1 잡음 바닥과 같은 판).
     목표점은 판 값 구간(MVP-1 정한 것 B)에서 뽑는다: ② 50 mm 통과 줄의 TCP, ④ 도착 줄(TCP–겉면 ≤ 20 mm)의 TCP·엄지·검지·손목.
     손목이 그 줄에 없으면 앞뒤 0.3초 안에서 가장 가까운 새 손 줄의 손목을 쓴다 (표에 적음).
  S. (민감도용) 정답 닿음 직전 줄 = 정답 닿음 시각 이전의 마지막 "엄지·검지 둘 다 보임" 새 손 줄. 목표점 파일에 p_contact로 같이 적는다.
  R. ③ 다가오는 방향 벡터는 approach_of()의 차례대로 고른다 (손목 이동 → TCP 이동 → 손목에서 물체 가운데 쪽). 어느 것을 썼는지 적는다.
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

PLAN_SHA1 = "551b2bbb50"
BASE_SHA1 = "6bc87ac2ad"
CAP_ADD_MM = 40.0         # 선행 1: 모형 높이 + 이 값
SIDE_TOP_MM = 15.0        # 선행 2: 모형 높이 − 이 값 아래의 점만 옆면 점
SIDE_MIN_PTS = 200
SIDE_MAX_PTS = 3000
SIDE_PAD_MM = 20.0
SIDE_STEP_MM = 0.5
REPLAY_THR_MM = 20.0      # ④ 도착 문턱 (MVP-1 r2에서 정한 값)
WRIST_NEAR_S = 0.3
VARIANTS = (("r2", "r2 그대로", False, False), ("cap", "높이 상한만", True, False), ("side", "높이 상한 + 옆면 점", True, True))
_ORIG_CHOOSE = mvp.choose_push


def signed_dist_vec(P, m, c=None):
    """mvp.signed_dist와 같은 값을 점 여러 개에 한 번에 낸다. P = N×3 평면 좌표, c = 중심(없으면 m["c"])."""
    P = np.asarray(P, dtype=np.float64)
    c = m["c"] if c is None else c
    rel = P[:, :2] - np.asarray(c, dtype=np.float64)
    z = P[:, 2]
    if m["kind"] == "cyl":
        dr = np.hypot(rel[:, 0], rel[:, 1]) - m["r"]
        if m["h"] is None:
            return dr
        dz = z - m["h"]
        return np.where((dr <= 0) & (dz <= 0), np.maximum(dr, dz), np.hypot(np.maximum(dr, 0), np.maximum(dz, 0)))
    da = np.abs(rel @ m["u"]) - m["ha"]
    db = np.abs(rel @ m["w"]) - m["hb"]
    dz = z - m["h"]
    inside = (da <= 0) & (db <= 0) & (dz <= 0) & (z >= 0)
    out = np.sqrt(np.maximum(da, 0) ** 2 + np.maximum(db, 0) ** 2 + np.maximum(np.maximum(dz, -z), 0) ** 2)
    return np.where(inside, np.maximum(np.maximum(da, db), dz), out)


def cap_points(pts, h_mm):
    """선행 1. (남긴 점, 뺀 점 수)."""
    pts = np.asarray(pts, dtype=np.float64)
    keep = pts[:, 2] <= h_mm + CAP_ADD_MM
    return pts[keep], int((~keep).sum())


def side_points(pts, h_mm):
    """선행 2에 쓰는 옆면 점: 높이 ≤ 모형 높이 − 15 mm. 많으면 고르게 솎는다."""
    pts = np.asarray(pts, dtype=np.float64)
    sp = pts[pts[:, 2] <= h_mm - SIDE_TOP_MM]
    if len(sp) > SIDE_MAX_PTS:
        sp = sp[np.linspace(0, len(sp) - 1, SIDE_MAX_PTS).round().astype(int)]
    return sp


def ray_dir(m_push):
    """시선을 작업대에 눌러 놓은 단위 방향 (앞면 점 → 다 민 중심)."""
    v = np.asarray(m_push["c"], dtype=np.float64) - np.asarray(m_push["foot"], dtype=np.float64)
    return v / np.linalg.norm(v)


def solve_on_ray(m_push, sp):
    """선행 2: 중심 = 앞면 점 + t·시선. 옆면 점의 |부호 있는 거리| 중앙값이 가장 작은 t. (t, 그때 오차, 다 밀었을 때 오차, 안 밀었을 때 오차)"""
    s = ray_dir(m_push)
    foot = np.asarray(m_push["foot"], dtype=np.float64)
    ts = np.arange(-SIDE_PAD_MM, m_push["push_mm"] + SIDE_PAD_MM + 1e-9, SIDE_STEP_MM)
    errs = np.array([np.median(np.abs(signed_dist_vec(sp, m_push, foot + t * s))) for t in ts])
    k = int(np.argmin(errs))
    e_at = lambda t: float(np.median(np.abs(signed_dist_vec(sp, m_push, foot + t * s))))
    return float(ts[k]), float(errs[k]), e_at(m_push["push_mm"]), e_at(0.0)


def make_choose(cap, side):
    """mvp.choose_push 자리에 끼울 함수. cap = 선행 1, side = 선행 2."""
    memo = {}

    def choose(m_push, m_no, pts):
        pts = np.asarray(pts, dtype=np.float64)
        extra = {"n_in": int(len(pts))}
        if cap:
            kept, cut = cap_points(pts, m_push["h"])
            extra["n_cut_cap"] = cut
            if len(kept) >= mvp.FIT_MIN_PTS:
                pts = kept
            else:
                extra["cap_note"] = "상한 뒤 점 부족 → 상한 안 씀"
        m, info = _ORIG_CHOOSE(m_push, m_no, pts)
        info.update(extra)
        if side:
            sp = side_points(pts, m_push["h"])
            info["n_side"] = int(len(sp))
            if len(sp) >= SIDE_MIN_PTS:
                key = (tuple(np.round(m_push["foot"], 3)), len(sp), round(float(sp.sum()), 3))
                if key not in memo:
                    memo[key] = solve_on_ray(m_push, sp)
                t, e, e_push, e_no = memo[key]
                m = dict(m_push)
                m["c"] = np.asarray(m_push["foot"], dtype=np.float64) + t * ray_dir(m_push)
                m["push_mm"] = t
                m["pushed"] = bool(t >= 0.5 * m_push["push_mm"])
                info.update({"side_t_mm": round(t, 1), "side_err": round(e, 2), "side_err_push": round(e_push, 2), "side_err_nopush": round(e_no, 2),
                             "side_full_mm": round(float(m_push["push_mm"]), 1), "chosen": "밂" if m["pushed"] else "안 밂"})
            else:
                info["side_note"] = f"옆면 점 {len(sp)}개 (최소 {SIDE_MIN_PTS}) → 민다/안 민다로 고른 자리"
        return m, info
    return choose


def run_variant(loaded, gt, cap, side, thr_mm=None):
    """한 방식으로 모든 판을 돌린다. mvp.choose_push를 바꿔 끼웠다가 되돌린다."""
    mvp.choose_push = make_choose(cap, side) if (cap or side) else _ORIG_CHOOSE
    try:
        return mvp.run_once(loaded, gt, "fit", thr_mm)
    finally:
        mvp.choose_push = _ORIG_CHOOSE


def load_all(bags, demo_f6):
    loaded = []
    for name, group, path in mvp.find_takes(bags, demo_f6):
        meta, lines = mvp.load_take(path)
        db3 = path[:-len("_f6.jsonl")] + ".db3"
        loaded.append((name, group, path, meta, lines, mvp.DepthSource(db3, meta["f0_plane"]) if os.path.exists(db3) else None))
    return loaded


def effect_row(key, label, res, thr, thr_rule, p95):
    b = mvp.brief(res, thr, thr_rule, p95)
    e2 = b["eval2_arrive"] or {}
    g = lambda d, k: None if not d else d.get(k)
    return {"variant": key, "label": label, "n_lines": b["tcp"]["n"], "tcp_median_mm": b["tcp"]["median"], "tcp_p95_mm": None if p95 is None else round(p95, 2),
            "n_zero": b["tcp"]["n_zero"], "thr_rule_mm": thr_rule, "thr_used_mm": thr, "n_arrive": b["n_arrive"], "n_cross": b["n_cross"],
            "eval1_all_deg": b["eval1"]["all"]["abs_median_deg"], "eval1_all_n": b["eval1"]["all"]["n"],
            "eval1_wo_cant_deg": b["eval1"]["without_cant"]["abs_median_deg"], "eval1_wo_cant_n": b["eval1"]["without_cant"]["n"],
            "eval2_wo_tumbler_s": g(e2.get("without_tumbler"), "median_s"), "eval2_wo_tumbler_n": g(e2.get("without_tumbler"), "n"),
            "eval2_with_tumbler_s": g(e2.get("with_tumbler"), "median_s"), "eval2_with_tumbler_n": g(e2.get("with_tumbler"), "n"),
            "dirs": json.dumps(b["dirs"], ensure_ascii=False)}


def model_rows(results):
    """모형마다: 세 방식의 중심과 r2 대비 옮겨진 거리."""
    base = {(t["take"], k): mr for t in results["r2"] if not t["exclude"] for k, mr in enumerate(t.get("model_refs", []))}
    rows = []
    for t in results["side"]:
        if t["exclude"]:
            continue
        cap_refs = {k: mr for tt in results["cap"] if tt["take"] == t["take"] for k, mr in enumerate(tt.get("model_refs", []))}
        for k, mr in enumerate(t.get("model_refs", [])):
            b, c = base.get((t["take"], k)), cap_refs.get(k)
            if b is None or c is None:
                continue
            f = mr["fit"]
            sh = lambda a, b_: round(float(np.hypot(a["c"][0] - b_["c"][0], a["c"][1] - b_["c"][1])), 1)
            rows.append({"take": t["take"], "trial": t.get("trial"), "cls": t["cls"], "pose": mr["pose"], "model_no": k + 1, "model_h_mm": t["model_h_mm"],
                         "r2_chosen": b["fit"]["chosen"], "r2_push_mm": b["push_mm"], "n_pts": f.get("n_in"), "n_cut_cap": f.get("n_cut_cap"),
                         "cap_chosen": c["fit"]["chosen"], "cap_push_mm": c["push_mm"], "cap_changed": int(c["fit"]["chosen"] != b["fit"]["chosen"]),
                         "n_side": f.get("n_side"), "side_t_mm": f.get("side_t_mm"), "side_full_mm": f.get("side_full_mm"), "side_err_mm": f.get("side_err"),
                         "side_err_push_mm": f.get("side_err_push"), "side_err_nopush_mm": f.get("side_err_nopush"),
                         "shift_cap_mm": sh(c, b), "shift_side_mm": sh(mr, b), "note": f.get("side_note") or f.get("cap_note") or ""})
    return rows


def hand_frame(thumb, index, wrist):
    """그리퍼 자세 근사 (기획 6절: 손목·엄지·검지 3점). 평면 좌표 점 셋 → (닫는 축 y, 손가락 축 a, x = y × a) 단위 벡터.
    y = 엄지→검지, a = 손목→TCP에서 y 쪽 성분을 뺀 것. 못 만들면 None."""
    thumb, index, wrist = (np.asarray(p, dtype=np.float64) for p in (thumb, index, wrist))
    y = index - thumb
    ny = float(np.linalg.norm(y))
    if ny < 1e-6:
        return None
    y = y / ny
    a = (thumb + index) / 2.0 - wrist
    a = a - (a @ y) * y
    na = float(np.linalg.norm(a))
    if na < 1e-6:
        return None
    a = a / na
    return y, a, np.cross(y, a)


def approach_of(alpha_end, wrist2, wrist4, tcp2, tcp4, wrist_near, c3):
    """③ 다가오는 방향 (평면 좌표 단위 벡터)과 위/옆. 차례로 되는 것을 쓴다 (정한 것 R):
    1) 손목이 ② 통과 줄 → ④ 도착 줄로 움직인 벡터 (MVP-1 3번 값과 같은 벡터, 20 mm 넘을 때)
    2) TCP가 ② → ④로 움직인 벡터 (20 mm 넘을 때)   3) 도착 줄 손목 → 물체 가운데.
    위 = 고도각 α ≥ 45° (MVP-1 3-3과 같은 식), 아니면 옆."""
    cands = []
    if alpha_end == "도착 문턱" and wrist2 is not None and wrist4 is not None:
        cands.append(("손목 이동 (② 통과 → ④ 도착)", np.asarray(wrist4, dtype=np.float64) - np.asarray(wrist2, dtype=np.float64), mvp.MOVE_MIN_MM))
    cands.append(("TCP 이동 (② → ④)", np.asarray(tcp4, dtype=np.float64) - np.asarray(tcp2, dtype=np.float64), mvp.MOVE_MIN_MM))
    if wrist_near is not None:
        cands.append(("도착 줄 손목 → 물체 가운데", np.asarray(c3, dtype=np.float64) - np.asarray(wrist_near, dtype=np.float64), 1e-6))
    for src, v, need in cands:
        L = float(np.linalg.norm(v))
        if L >= need:
            al = math.degrees(math.asin(max(-1.0, min(1.0, float(-v[2]) / L))))
            return {"vec": [round(float(x), 4) for x in v / L], "src": src, "move_mm": round(L, 1), "alpha_deg": round(al, 1),
                    "cls": "위" if al >= mvp.ALPHA_TOP_DEG else "옆", "azimuth_deg": round(math.degrees(math.atan2(v[1], v[0])), 1)}
    return None


def span_on_axis(m, y):
    """물체를 축 y(단위 벡터, 평면 좌표)에 눌러 본 길이 = 그 방향으로 턱이 벌려야 하는 폭 (mm)."""
    y = np.asarray(y, dtype=np.float64)
    if m["kind"] == "cyl":
        return float(2.0 * m["r"] * math.hypot(y[0], y[1]) + m["h"] * abs(y[2]))
    return float(2.0 * m["ha"] * abs(y[:2] @ m["u"]) + 2.0 * m["hb"] * abs(y[:2] @ m["w"]) + m["h"] * abs(y[2]))


def dir_changes(res_a, res_b):
    """두 방식에서 판 값 구간의 3번 값(다가오는 방향)이 다른 판. [(판, 앞, 뒤)]"""
    d = lambda t: None if t["exclude"] or t.get("main") is None else t["episodes"][t["main"]]["approach_dir"]
    b = {t["take"]: t for t in res_b}
    return [(t.get("trial") or t["take"], d(t), d(b[t["take"]])) for t in res_a if d(t) != d(b[t["take"]])]


def build_targets(loaded, res, thr, r2_res=None):
    """재생에 넘기는 목표점. res는 방금 돌린 결과(줄마다 dist·t가 loaded의 lines에 붙어 있다).
    r2_res를 주면 같은 모형의 r2(민다/안 민다) 중심을 model["c_r2"]로 같이 적는다 (두 중심 추정의 차이를 재생에 쓰려고)."""
    out = []
    r2_by = {t["take"]: t for t in (r2_res or [])}
    by_name = {n: (meta, lines) for n, _, _, meta, lines, _ in loaded}
    for t in res:
        if t["group"] != "demo20" or t["exclude"] or t.get("gt_status") != "씀":
            continue
        meta, lines = by_name[t["take"]]
        plane = meta["f0_plane"]
        e = t["episodes"][t["main"]] if t.get("main") is not None else None
        row = {"take": t["take"], "trial": t["trial"], "cls": t["cls"], "pose": t["pose"], "thr_mm": thr, "status": "목표점 있음", "notes": [],
               "robot_cant_mvp1": bool(e and e.get("robot_note")), "gt_contact_s": t.get("gt_contact_s")}
        # 구간에 쓰인 모형 = 구간 시작 줄보다 앞에서 잡은 마지막 모형
        refs = [mr for mr in t["model_refs"] if e is None or mr["from_s"] <= e["t_from"] + 1e-6] or t["model_refs"][:1]
        if not refs or e is None:
            row["status"] = "모형 또는 구간 없음"
            out.append(row)
            continue
        mr = refs[-1]
        r2t = r2_by.get(t["take"])
        k_ref = t["model_refs"].index(mr)
        sh = mvp.shape_of(t["cls"], meta["f45_config"]["object_dims_mm"], mr["pose"])
        g = t.get("grip_deg_rest")
        model = {"kind": "cyl" if t["cls"] == "tumbler" else "box", "c": mr["c"], "h": sh["h"], "close": sh["close"], "ready_open": mvp.ready_open(sh["close"]),
                 "grip_deg": g, "push_mm": mr["push_mm"], "fit": {k: v for k, v in mr["fit"].items() if k in ("chosen", "side_t_mm", "n_side", "side_note", "n_cut_cap")}}
        if r2t is not None and len(r2t.get("model_refs", [])) > k_ref:
            model["c_r2"] = r2t["model_refs"][k_ref]["c"]
        if model["kind"] == "cyl":
            model["r"] = sh["r"]
        else:
            ax = math.radians(g - 90.0)
            model.update({"ha": sh["ha"], "hb": sh["hb"], "yaw_deg": round(g - 90.0, 2), "u": [math.cos(ax), math.sin(ax)], "w": [-math.sin(ax), math.cos(ax)]})
        row["model"] = model
        row.update({"cross_s": e["cross_s"], "arrive_s": e["arrive_s"], "alpha_deg": e["alpha_deg"], "approach_dir": e["approach_dir"],
                    "human_open_mm": e["open_mm"], "human_jaw_minus_f3_deg": e["jaw_minus_f3_deg"]})
        if e["cross_s"] is None or e["arrive_s"] is None:
            row["status"] = "통과 없음" if e["cross_s"] is None else "도착 없음"
            out.append(row)
            continue
        seg = [l for l in lines if e["t_from"] - 1e-6 <= l["t"] <= e["t_to"] + 1e-6]
        cross = next(l for l in seg if l["dist"] is not None and abs(l["t"] - e["cross_s"]) < 1e-9)
        arr = next(l for l in seg if l["dist"] is not None and abs(l["t"] - e["arrive_s"]) < 1e-9)
        tp = lambda p: [round(float(x), 2) for x in mvp.to_plane(p, plane)]
        tcp = lambda l: [round(float(x), 2) for x in mvp.to_plane((np.asarray(l["hand"]["thumb_3d"], dtype=np.float64) + np.asarray(l["hand"]["index_3d"], dtype=np.float64)) / 2.0, plane)]
        row["p2"] = {"t": cross["t"], "tcp": tcp(cross), "dist_mm": round(cross["dist"], 2), "open_mm": round(cross["open"], 1)}
        wl, how = arr, "도착 줄"
        if not arr["hand"].get("wrist_3d"):
            c = [l for l in seg if l["fresh"] and l["hand"].get("wrist_3d") and abs(l["t"] - arr["t"]) <= WRIST_NEAR_S]
            wl, how = (min(c, key=lambda l: abs(l["t"] - arr["t"])), "가까운 줄") if c else (None, "없음")
            row["notes"].append(f"도착 줄에 손목 없음 → {how}" + ("" if wl is None else f" ({wl['t'] - arr['t']:+.2f}초)"))
        row["p4"] = {"t": arr["t"], "tcp": tcp(arr), "dist_mm": round(arr["dist"], 2), "sdist_mm": round(arr["sdist"], 2), "open_mm": round(arr["open"], 1),
                     "thumb": tp(arr["hand"]["thumb_3d"]), "index": tp(arr["hand"]["index_3d"]),
                     "wrist": None if wl is None else tp(wl["hand"]["wrist_3d"]), "wrist_how": how, "same_as_p2": bool(arr is cross)}
        # 민감도용: 정답 닿음 직전 줄 (닿음 시각 이전의 마지막 "둘 다 보임" 새 손 줄)
        gt_t = e.get("gt_contact_s")
        pre = [l for l in seg if l["dist"] is not None and gt_t is not None and l["t"] <= gt_t + 1e-6]
        if pre:
            cl = pre[-1]
            cw = cl if cl["hand"].get("wrist_3d") else None
            if cw is None:
                c = [l for l in seg if l["fresh"] and l["hand"].get("wrist_3d") and abs(l["t"] - cl["t"]) <= WRIST_NEAR_S]
                cw = min(c, key=lambda l: abs(l["t"] - cl["t"])) if c else None
            row["p_contact"] = {"t": cl["t"], "before_gt_s": round(gt_t - cl["t"], 3), "tcp": tcp(cl), "dist_mm": round(cl["dist"], 2), "sdist_mm": round(cl["sdist"], 2),
                                "thumb": tp(cl["hand"]["thumb_3d"]), "index": tp(cl["hand"]["index_3d"]), "wrist": None if cw is None else tp(cw["hand"]["wrist_3d"])}
            cf = None if cw is None else hand_frame(row["p_contact"]["thumb"], row["p_contact"]["index"], row["p_contact"]["wrist"])
            if cf is not None:
                row["p_contact"]["frame"] = {"y": [round(float(v), 4) for v in cf[0]], "a": [round(float(v), 4) for v in cf[1]], "x": [round(float(v), 4) for v in cf[2]],
                                             "finger_down_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, float(-cf[1][2]))))), 1)}
        row["approach"] = approach_of(e.get("alpha_end"), None if not cross["hand"].get("wrist_3d") else tp(cross["hand"]["wrist_3d"]),
                                      None if not arr["hand"].get("wrist_3d") else tp(arr["hand"]["wrist_3d"]), row["p2"]["tcp"], row["p4"]["tcp"],
                                      row["p4"]["wrist"], [model["c"][0], model["c"][1], model["h"] / 2.0])
        fr = None if wl is None else hand_frame(row["p4"]["thumb"], row["p4"]["index"], row["p4"]["wrist"])
        if fr is None:
            row["status"] = "그리퍼 자세 없음 (손목 없음)"
            out.append(row)
            continue
        y, a, x = fr
        mm = dict(model)
        mm["c"] = np.asarray(model["c"])
        if mm["kind"] == "box":
            mm["u"], mm["w"] = np.asarray(model["u"]), np.asarray(model["w"])
        row["frame"] = {"y": [round(float(v), 4) for v in y], "a": [round(float(v), 4) for v in a], "x": [round(float(v), 4) for v in x],
                        "jaw_tilt_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, float(y[2]))))), 1),
                        "finger_down_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, float(-a[2]))))), 1)}
        row["span_on_jaw_mm"] = round(span_on_axis(mm, y), 1)
        row["span_over_open"] = bool(row["span_on_jaw_mm"] > mvp.OPEN_MAX_MM)
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bags", default=r"D:\AI 비전 프로젝트\bags")
    ap.add_argument("--demo-f6", default=r"D:\AI 비전 프로젝트\runs\demo20_score_20261209\f6")
    ap.add_argument("--gt", nargs=2, default=[r"D:\AI 비전 프로젝트\runs\demo20_score_20261209\gt\demo20_gt_labeler1_unblinded.csv",
                                              r"D:\AI 비전 프로젝트\runs\demo20_score_20261209\gt\demo20_gt_labeler2_unblinded.csv"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = io.StringIO()

    def say(*s):
        line = " ".join(str(x) for x in s)
        print(line)
        log.write(line + "\n")

    gt = mvp.read_gt(a.gt)
    loaded = load_all(a.bags, a.demo_f6)
    say(f"기준 기획 {PLAN_SHA1} · 바탕 코드 pregrasp_mvp1.py {BASE_SHA1} · 판 {len(loaded)}")
    results, rows = {}, []
    for key, label, cap, side in VARIANTS:
        res, thr, thr_rule, p95 = run_variant(loaded, gt, cap, side)
        results[key] = res
        rows.append(effect_row(key, label, res, thr, thr_rule, p95))
        r_ = rows[-1]
        say(f"[{label}] 잡음 바닥 n {r_['n_lines']} 중앙 {r_['tcp_median_mm']} p95 {r_['tcp_p95_mm']} (0인 줄 {r_['n_zero']}) → 문턱 {r_['thr_rule_mm']:.0f} mm · 도착 {r_['n_arrive']}/{r_['n_cross']}"
            f" · 평가 1 {r_['eval1_all_deg']}° (n {r_['eval1_all_n']}), D19 뺌 {r_['eval1_wo_cant_deg']}° (n {r_['eval1_wo_cant_n']})"
            f" · 평가 2 텀블러 뺌 {r_['eval2_wo_tumbler_s']}초 (n {r_['eval2_wo_tumbler_n']}), 넣음 {r_['eval2_with_tumbler_s']}초 (n {r_['eval2_with_tumbler_n']}) · 방향 {r_['dirs']}")
    mvp.write_csv(os.path.join(a.out, "prestep_effect.csv"), rows, list(rows[0].keys()))
    mrows = model_rows(results)
    mvp.write_csv(os.path.join(a.out, "prestep_models.csv"), mrows, list(mrows[0].keys()))
    cut = [r_ for r_ in mrows if r_["n_cut_cap"]]
    say(f"[선행 1 높이 상한] 모형 {len(mrows)}개 가운데 상한으로 점이 빠진 모형 {len(cut)}"
        + ("" if not cut else ": " + ", ".join(f"{r_['trial'] or r_['take']}#{r_['model_no']} −{r_['n_cut_cap']}/{r_['n_pts']}" for r_ in cut))
        + f" · 민다/안 민다가 바뀐 모형 {sum(r_['cap_changed'] for r_ in mrows)}")
    solved = [r_ for r_ in mrows if r_["side_t_mm"] is not None]
    sh = [r_["shift_side_mm"] for r_ in solved]
    say(f"[선행 2 옆면 점] 푼 모형 {len(solved)}/{len(mrows)} (옆면 점 부족 {len(mrows) - len(solved)}) · r2 중심에서 옮겨진 거리 중앙 {np.median(sh):.1f} mm, p95 {np.percentile(sh, 95):.1f}, 최대 {max(sh):.1f}")
    for r_ in mrows:
        say(f"  {r_['trial'] or r_['take']}#{r_['model_no']} {mvp.KO[r_['cls']]}{'' if not r_['pose'] else ' ' + r_['pose']}: r2 {r_['r2_chosen']} {r_['r2_push_mm']} → 상한 {r_['cap_chosen']} {r_['cap_push_mm']} (뺀 점 {r_['n_cut_cap']})"
            f" → 옆면 t {r_['side_t_mm']}/{r_['side_full_mm']} (옆면 점 {r_['n_side']}, 오차 {r_['side_err_mm']}; 민 자리 {r_['side_err_push_mm']}, 안 민 자리 {r_['side_err_nopush_mm']}) 옮김 {r_['shift_side_mm']} mm {r_['note']}")

    # 재생용 목표점: 선행 둘을 넣은 방식, 문턱 20 mm 고정
    ch = dir_changes(results["r2"], results["side"])
    say(f"[선행 2로 3번 값이 바뀐 판] {len(ch)}: " + ", ".join(f"{n} {a_} → {b_}" for n, a_, b_ in ch))
    mvp.write_csv(os.path.join(a.out, "prestep_dirs.csv"), [{"take": n, "r2": a_, "side": b_} for n, a_, b_ in ch], ["take", "r2", "side"])
    res, thr, thr_rule, p95 = run_variant(loaded, gt, True, True, thr_mm=REPLAY_THR_MM)
    tg = build_targets(loaded, res, thr, results["r2"])
    say(f"[목표점] 문턱 {thr:.0f} mm (기획 식으로는 {thr_rule:.0f}) · 판 {len(tg)}: " + ", ".join(f"{x['trial']} {x['status']}" for x in tg))
    for x in tg:
        if "frame" in x:
            say(f"  {x['trial']} {mvp.KO[x['cls']]}{'' if not x['pose'] else ' ' + x['pose']}: ② {x['p2']['dist_mm']} mm @ {x['p2']['t']:.2f}s → ④ {x['p4']['dist_mm']} mm @ {x['p4']['t']:.2f}s"
                f" · 손가락 아래로 {x['frame']['finger_down_deg']}° · 턱 기울기 {x['frame']['jaw_tilt_deg']}° · 턱 방향 물체 폭 {x['span_on_jaw_mm']} mm"
                + (" (10 cm 넘음)" if x["span_over_open"] else "")
                + ("" if not x.get("approach") else f" · 다가오는 방향 {x['approach']['cls']} α {x['approach']['alpha_deg']}° 방위 {x['approach']['azimuth_deg']}° [{x['approach']['src']}] (MVP-1 3번 값: {x['approach_dir']})")
                + (" · MVP-1 표시: 로봇이 못 잡는 방향" if x["robot_cant_mvp1"] else "") + ("" if not x["notes"] else " · " + "; ".join(x["notes"])))
    with io.open(os.path.join(a.out, "targets.json"), "w", encoding="utf-8") as f:
        json.dump({"plan_sha1": PLAN_SHA1, "base_sha1": BASE_SHA1, "variant": "높이 상한 + 옆면 점", "thr_mm": thr, "thr_rule_mm": thr_rule,
                   "open_max_mm": mvp.OPEN_MAX_MM, "takes": tg}, f, ensure_ascii=False, indent=1)
    with io.open(os.path.join(a.out, "targets_log.txt"), "w", encoding="utf-8") as f:
        f.write(log.getvalue())


if __name__ == "__main__":
    main()

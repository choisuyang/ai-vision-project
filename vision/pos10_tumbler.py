#!/usr/bin/env python3
"""pos3d.py 결과(frames.csv)에서 텀블러 박스 하나만 골라 점마다 한 줄로 요약한다 — 사다리 A 채점용 (검증봇 형식).

  python3 pos10_tumbler.py runs/pos3d_pos10/*_pos10_A0 --step A0 --out runs/pos10_ladderA

고르는 규칙 (프레임마다): cup·bottle 박스 중 가장 큰 박스 = 텀블러.
  - P4는 같은 텀블러가 cup과 bottle로 둘 다 잡힘 → 큰 쪽 하나만
  - P9 뒤쪽 약 1.3m 컵, P3·P7의 작은 cup 박스는 텀블러보다 작아서 빠짐
  - 박스를 고를 때 깊이는 보지 않는다 (깊이 0 비율이 고르는 규칙에 끌려가지 않게)
결과
  <out>/pos10_<step>.csv         점마다 1줄: point, X_mm, Y_mm, Z_mm, depth0_pct, Z_std_mm, proc_ms, n_det, ...
  <out>/pos10_<step>_frames.csv  고른 텀블러의 프레임별 줄 (pos3d frames.csv와 같은 열)
열 정의
  X/Y/Z_mm   깊이가 있는 프레임의 중앙값 (카메라 좌표 mm, 텀블러 앞면 점. A1부터는 컬러 카메라 기준, A0은 깊이 카메라 기준)
  depth0_pct 텀블러가 잡힌 프레임 중 깊이 0 비율
  Z_std_mm   깊이가 있는 마지막 30프레임의 Z 모표준편차 (웹 화면 "최근 30프레임"과 같은 뜻, EMA가 자리 잡은 뒤)
  Z_std_all_mm 깊이가 있는 전체 프레임의 Z 모표준편차
  proc_ms    그 녹화 모든 프레임의 처리 ms 중앙값 (필터+align+YOLO+3D)
  n_det / n_frames  텀블러가 잡힌 프레임 / 전체 프레임
  edge_frames 박스가 화면 끝(1픽셀 안)에 닿은 프레임 수 (잘린 박스는 중심이 텀블러 중심이 아님)
"""
import argparse
import csv
import os
import re

import numpy as np

TUMBLER = ("cup", "bottle")
W, H = 640, 480


def read_frames(path):
    with open(path, encoding="utf-8") as f:
        head = []
        lines = []
        for line in f:
            (head if line.startswith("#") else lines).append(line)
    return head, list(csv.DictReader(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="pos3d.py 결과 폴더")
    ap.add_argument("--step", required=True, help="단계 이름 (A0, A1, ...)")
    ap.add_argument("--out", default="runs/pos10_ladderA")
    ap.add_argument("--last", type=int, default=30, help="Z 표준편차를 볼 마지막 프레임 수")
    a = ap.parse_args()
    head, rows = read_frames(os.path.join(a.run, "frames.csv"))
    os.makedirs(a.out, exist_ok=True)
    frames = {}
    for r in rows:
        frames.setdefault((r["source"], int(r["frame"])), []).append(r)
    picked, per_src = [], {}
    for (src, fr), rs_ in sorted(frames.items()):
        per_src.setdefault(src, {"n_frames": 0, "proc": [], "rows": []})
        d = per_src[src]
        d["n_frames"] += 1
        d["proc"].append(float(rs_[0]["proc_ms"]))
        cand = [r for r in rs_ if r["cls"] in TUMBLER]
        if not cand:
            continue
        best = max(cand, key=lambda r: (float(r["x2"]) - float(r["x1"])) * (float(r["y2"]) - float(r["y1"])))
        d["rows"].append(best)
        picked.append(best)
    out_rows = []
    for src in sorted(per_src, key=lambda s: int(re.sub(r"\D", "", s) or 0)):
        d = per_src[src]
        g = d["rows"]
        ok = [r for r in g if r["depth_zero"] == "0"]
        xyz = np.array([[float(r["X_mm"]), float(r["Y_mm"]), float(r["Z_mm"])] for r in ok]) if ok else np.zeros((0, 3))
        med = np.median(xyz, axis=0) if len(xyz) else [float("nan")] * 3
        z_last = xyz[-a.last:, 2] if len(xyz) else np.array([])
        edge = sum(1 for r in g if float(r["x1"]) <= 1 or float(r["y1"]) <= 1 or float(r["x2"]) >= W - 2 or float(r["y2"]) >= H - 2)
        cls = sorted({r["cls"] for r in g})
        out_rows.append({
            "point": "P%d" % int(re.sub(r"\D", "", src)), "X_mm": round(float(med[0]), 1), "Y_mm": round(float(med[1]), 1),
            "Z_mm": round(float(med[2]), 1),
            "depth0_pct": round(100.0 * (len(g) - len(ok)) / len(g), 1) if g else "",
            "Z_std_mm": round(float(z_last.std()), 2) if len(z_last) > 1 else "",
            "proc_ms": round(float(np.median(d["proc"])), 1), "n_det": len(g),
            "n_frames": d["n_frames"], "n_depth": len(ok),
            "Z_std_all_mm": round(float(xyz[:, 2].std()), 2) if len(xyz) > 1 else "",
            "edge_frames": edge, "cls": "+".join(cls), "source": src,
        })
    path = os.path.join(a.out, f"pos10_{a.step}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(f"# step {a.step} from {a.run} (pos10_tumbler.py: cup·bottle 중 가장 큰 박스 = 텀블러)\n")
        for h in head[:16]:
            if h.startswith(("# step:", "# options:", "# code:", "# model:", "# deproject:", "# depth_source:",
                             "# filters:", "# ema:", "# note:", "# power:")):
                f.write(h)
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    fpath = os.path.join(a.out, f"pos10_{a.step}_frames.csv")
    with open(fpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(picked)
    print(f"{path}")
    for r in out_rows:
        print(f"  {r['point']:>4} n {r['n_det']:>3}/{r['n_frames']} depth0 {r['depth0_pct']:>5}% "
              f"XYZ {r['X_mm']:>7} {r['Y_mm']:>7} {r['Z_mm']:>7}  Zstd30 {r['Z_std_mm']:>6}  edge {r['edge_frames']:>3}  {r['cls']}")


if __name__ == "__main__":
    main()

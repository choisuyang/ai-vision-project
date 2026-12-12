#!/usr/bin/env python3
"""move_a5_eval.py 결과로 그림 1장을 그린다 (볼트 노트용).

  python3 move_a5_plot.py runs/move_a5_eval --out attachments/개발_move_a5_도달.png

위: 녹화 전체에서 텀블러가 처음 자리(P2)에서 떨어진 거리 (A2 점, A5실시간 선), 밀기 지시 세로선, 텀블러 안 잡힌 프레임 눈금
아래: 실제로 움직인 이동마다 새 위치까지 거리 (A2, A5실시간, 게이트없음), 10mm 선, 도달 표시, 움직임 중 리셋 표시
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C_A2, C_A5, C_NG = "#257de0", "#f47230", "#00b894"   # 범주 1·2·3번 (dataviz 기본 팔레트)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False,
                     "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def arr(rows, key):
    return np.array([[float(r[f"{key}_{c}"]) if r[f"{key}_{c}"] != "" else np.nan for c in "XYZ"] for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    F = read(os.path.join(a.eval_dir, "move_a5_frames.csv"))
    M = read(os.path.join(a.eval_dir, "move_a5_moves.csv"))
    t = np.array([float(r["t_cam_s"]) for r in F])
    fr = np.array([int(r["frame"]) for r in F])
    A2, A5, NG = arr(F, "A2"), arr(F, "A5c"), arr(F, "NG")
    reset = np.array([r["reset_A5c"] != "" for r in F])
    det = ~np.isnan(A2[:, 0])
    p2 = np.nanmedian(A2[(t < 4.9) & det], axis=0)
    moved = [m for m in M if m["moved"] == "1"]

    fig = plt.figure(figsize=(10, 6.6), dpi=150)
    gs = fig.add_gridspec(2, len(moved), height_ratios=[1, 1.15], hspace=0.45, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    d0 = np.linalg.norm(A2 - p2, axis=1)
    ax.plot(t[det], d0[det], "o", ms=2.2, color=C_A2, label="A2 원래 값", zorder=3)
    ax.plot(t, np.linalg.norm(A5 - p2, axis=1), "-", lw=1.5, color=C_A5, label="A2+EMA 0.3 (실시간 해당)", zorder=2)
    for m in M:
        ax.axvline(float(m["push_s"]), color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.text(float(m["push_s"]) + 0.15, 150, f"{m['cue']} 지시" + ("" if m["moved"] == "1" else " (안 움직임)"),
                color=INK2, fontsize=8, va="top")
    ax.plot(t[~det], np.full((~det).sum(), -8), "|", ms=5, color=INK2, alpha=0.6, label="텀블러 안 잡힌 프레임")
    ax.set_xlim(0, t[-1] + 0.2)
    ax.set_ylim(-14, 155)
    ax.set_ylabel("처음 자리(P2)에서 거리 mm")
    ax.set_xlabel("녹화 시작 뒤 초 (cam_ts)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), frameon=False, fontsize=8)
    ax.set_title("move_a5 (2026-12-06 16:57, D435 USB 2.1 640×480 15fps): 실제 이동은 2번, 둘 다 약 13~14cm",
                 loc="left", fontsize=10, color=INK)

    for k, m in enumerate(moved):
        bx = fig.add_subplot(gs[1, k])
        new = np.array([float(m["new_X"]), float(m["new_Y"]), float(m["new_Z"])])
        a2f = int(m["arr_A2_frame"])
        lo, hi = float(m["start_s"]) - 0.6, float(m["arr_A5c_s"]) + 1.0
        w = (t >= lo) & (t <= hi)
        for key, data, color, style, lab in (("A2", A2, C_A2, "o-", "A2 원래 값"), ("A5c", A5, C_A5, "-", "A2+EMA (실시간 해당)"),
                                             ("NG", NG, C_NG, "--", "게이트 없는 EMA (참고, 거의 겹침)")):
            dd = np.linalg.norm(data - new, axis=1)
            ok = w & det
            bx.plot(t[ok], dd[ok], style, ms=3 if key == "A2" else 0, lw=1.2 if key == "A2" else 2, color=color, label=lab,
                    zorder=3 if key == "A5c" else 2)
        bx.axhline(10, color=INK2, lw=0.8, ls=(0, (2, 2)))
        bx.text(lo + 0.03, 12, "10mm (도달 기준: 연속 5프레임)", color=INK2, fontsize=7.5)
        ta2, ta5 = float(m["arr_A2_s"]), float(m["arr_A5c_s"])
        bx.annotate(f"A2 도달 f{a2f}", (ta2, 0), (ta2 - 0.55, 55), color=INK, fontsize=8,
                    arrowprops=dict(arrowstyle="-", color=C_A2, lw=1))
        bx.annotate(f"A5 도달 f{m['arr_A5c_frame']}\n+{float(m['delay_A5c_ms']):.0f}ms ({m['delay_A5c_fr']}프레임)", (ta5, 0),
                    (ta5 + 0.12, 38), color=INK, fontsize=8, arrowprops=dict(arrowstyle="-", color=C_A5, lw=1))
        rs = w & reset & det & (t >= float(m["start_s"])) & (t <= ta5)  # 움직임 시작 ~ A5 도달 사이 리셋만
        if rs.any():
            dd = np.linalg.norm(A5 - new, axis=1)
            bx.plot(t[rs], dd[rs], "x", ms=7, mew=1.6, color=INK, label="트랙 리셋 (bottle로 잡힌 1프레임)", zorder=4)
        bx.set_xlim(lo, hi)
        bx.set_ylim(-4, 150)
        bx.grid(axis="y", color=GRID, lw=0.6)
        bx.set_xlabel("녹화 시작 뒤 초 (cam_ts)")
        if k == 0:
            bx.set_ylabel("새 위치까지 거리 mm")
        reset_txt = "리셋 없음" if not m["move_resets_A5c"] else "움직임 중 리셋 있음"
        bx.set_title(f"{'첫' if k == 0 else '두 번째'} 이동 ({m['cue']} 지시 뒤 {float(m['start_s']) - float(m['push_s']):.1f}초 시작), "
                     f"{float(m['dist_mm']):.0f}mm, {reset_txt}", loc="left", fontsize=9, color=INK)
        bx.legend(loc="upper right", frameon=False, fontsize=7.5)
    fig.savefig(a.out, bbox_inches="tight", facecolor="white")
    print(a.out)


if __name__ == "__main__":
    main()

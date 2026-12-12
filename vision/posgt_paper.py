# -*- coding: utf-8 -*-
"""물체 위치 정답 측정: 종이 4장(1:1 인쇄용)과 빈 기록 양식을 만든다 — AI 비전 프로젝트.

기준 문서: 01 기획/2026-12-11 물체 위치 정답 측정 계획.md (sha1 189309f713) 3절·5절.
출력: --out 폴더에
  posgt_20261211.csv            빈 기록 양식 (이미 있으면 덮어쓰지 않는다. --force를 줘야 다시 만든다)
  paper/posgt_paper_coords.csv  종이마다 기준점·자리·윤곽 꼭짓점의 mm 좌표 (종이 왼쪽 아래 귀가 (0, 0))
  paper/posgt_paper_<모형>.pdf · .svg   A4 가로 실제 크기 (4장), paper/posgt_paper_4장.pdf (한 파일)
실행: python -X utf8 posgt_paper.py --out "D:\\AI 비전 프로젝트\\runs\\posgt"

종이 규칙 (계획 3절)
  A4 가로 297×210 mm. 기준점 P1 왼쪽 아래 → P2 오른쪽 아래 → P3 오른쪽 위 → P4 왼쪽 위.
  자리 L·C·R은 종이 가운데 높이(y = 105)에 가로로 놓는다. 가운데 사이: 텀블러 90, 옆세움 상자 80, 눕힌 상자 65, 마우스 70 mm.
  0° 윤곽(실선): 긴 변이 종이 긴 변(x축)과 나란하다. 45° 윤곽(점선): 0°에서 시계 반대 방향으로 45°.
  긴 십자선: 자리 가운데를 지나는 가로·세로 선을 물체 밖까지 긋는다.
이 스크립트가 정한 것 (계획에 숫자가 없어서)
  기준점 자리 (15, 15), (282, 15), (282, 195), (15, 195). 자리 간격은 위 값 (계획의 8~9 cm와 70 mm 이하 안).
  마우스는 실물 둘레를 따라 그려야 하므로 모형 치수 120×79의 옅은 안내 상자만 인쇄한다 (주인이 그 안에 실물 둘레를 그린다).
  인쇄 배율 확인용 100 mm 자를 아래에 넣는다. 인쇄한 뒤 자로 재서 100 mm가 아니면 양식 머리의 좌표를 잰 값으로 고친다.
수정 1회차 (1차 검수 반영)
  종이 방향: P1만 크고 속 빈 점(바깥 지름 12, 안 지름 7 mm, 마지막 손질에서 키움)이고 아랫변에 "이 변을 카메라 쪽으로"를 인쇄한다. 종이를 180° 돌려 붙이면 L·R 정답이 바뀌기 때문이다.
  배율 확인을 세로에도: P1–P4 사이 180 mm, P1–P2 사이 267 mm를 자로 재라고 인쇄한다.
  양식 머리에 장면 이름 규칙을 적는다 (측정점 모드는 같은 장면 폴더 안에서 P 번호를 이어 매긴다).
"""
import argparse
import csv
import io
import math
import os

PLAN_SHA1 = "189309f713"
A4 = (297.0, 210.0)
P1_DOT_MM, P1_HOLE_MM = 12.0, 7.0   # P1만 크고 속 빈 점: 종이 방향을 가리는 표지
DOT_MM = 9.0
REF = {"P1": (15.0, 15.0), "P2": (282.0, 15.0), "P3": (282.0, 195.0), "P4": (15.0, 195.0)}
MID_Y = 105.0
SHEETS = {            # 모형: (한글 이름, 윤곽 종류, 긴 변, 짧은 변 또는 지름, 자리 사이 간격)
    "tumbler": ("텀블러 (세움)", "circle", 85.0, 85.0, 90.0),
    "box_flat": ("상자 눕힘 (115×95 면이 바닥)", "rect", 115.0, 95.0, 65.0),
    "box_side": ("상자 옆세움 (115×40 면이 바닥)", "rect", 115.0, 40.0, 80.0),
    "mouse": ("마우스", "guide", 120.0, 79.0, 70.0),
}
ORDER = ("tumbler", "box_flat", "box_side", "mouse")
SPOT_COLOR = {"L": "#1f5fbf", "C": "#111111", "R": "#c0392b"}
FORM_NAME = "posgt_20261211.csv"
FORM_COLS = ["rec_file", "rec_time", "point", "model", "spot", "angle_deg", "actual", "note"]


def spots(model):
    """자리 가운데 (x, y) mm. 종이 가운데를 C로 두고 좌우로 간격만큼."""
    gap = SHEETS[model][4]
    cx = A4[0] / 2.0
    return {"L": (cx - gap, MID_Y), "C": (cx, MID_Y), "R": (cx + gap, MID_Y)}


def rect_corners(c, long_mm, short_mm, deg):
    """가운데 c, 긴 변이 x축에서 deg(시계 반대 방향)만큼 돈 직사각형의 꼭짓점 4개."""
    a = math.radians(deg)
    u, w = (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))
    return [(c[0] + sx * long_mm / 2.0 * u[0] + sy * short_mm / 2.0 * w[0], c[1] + sx * long_mm / 2.0 * u[1] + sy * short_mm / 2.0 * w[1])
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def angles(model):
    return (0,) if SHEETS[model][1] == "circle" else (0, 45)


def rows_of(model):
    """측정점 순서 (계획 4-2): P01 빈 종이, 그다음 6자리."""
    out = [("P01", "none", "", "")]
    if model == "tumbler":
        seq = [("L", 0), ("C", 0), ("R", 0), ("L", 0), ("C", 0), ("R", 0)]
    else:
        seq = [(s, a) for s in ("L", "C", "R") for a in (0, 45)]
    return out + [(f"P{k + 2:02d}", model, s, a) for k, (s, a) in enumerate(seq)]


def header_line(model, ref=None, sp=None):
    ref, sp = ref or REF, sp or spots(model)
    f = lambda p: f"{p[0]:g},{p[1]:g}"
    return f"# [{model} 종이] " + " / ".join(f"{k} {f(v)}" for k, v in list(ref.items()) + list(sp.items()))


def form_text():
    L = ["# 물체 위치 정답 측정 기록 양식 — 계획 5절 (판정 잠금본 189309f713)",
         "# 종이 기준점 순서: P1 왼쪽 아래, P2 오른쪽 아래, P3 오른쪽 위, P4 왼쪽 위 — 종이마다 왼쪽 아래 귀 (0,0), mm",
         "# 아래 네 줄의 좌표는 인쇄용 종이의 설계 값이다. 인쇄한 종이의 100 mm 자가 100 mm가 아니거나 손으로 그렸으면 자로 잰 값으로 고친다.",
         "# 주인이 채우는 칸: note (예: 종이 밀림), actual (순서나 자리가 바뀌었을 때 실제 자리, 예: C45).",
         "# 장면 이름: 웹 화면의 장면 이름을 rec_file과 똑같이 넣는다 (posgt_tumbler / posgt_box_flat / posgt_box_side / posgt_mouse). 시험 녹화는 posgt_test로 찍는다.",
         "# 측정점 모드는 같은 장면 안에서 P 번호를 이어 매긴다. 한 장면에는 P01(빈 종이)~P07 일곱 개만 있어야 한다.",
         "# 다시 찍을 때: 새 장면 이름 posgt_<모형>_2로 P01부터 찍고 그 모형 7줄의 rec_file을 그 이름으로 고친다. 다른 이름으로 찍었어도 rec_file을 실제 이름으로 고친다 (rec_time은 참고 칸).",
         "# 실수로 한 점을 더 찍었으면 그 모형 아무 줄의 note에 'P0x 버림'을 적는다 (예: P03 버림). 뒤 번호가 한 칸씩 당겨져 자리에 대어진다.",
         "# 종이는 아랫변(P1·P2, 100 mm 자)이 카메라 쪽에 오게 붙인다. P1은 크고 속 빈 점이다."]
    L += [header_line(m) for m in ORDER]
    L.append(",".join(FORM_COLS))
    for m in ORDER:
        for point, model, spot, ang in rows_of(m):
            L.append(",".join([f"posgt_{m}", "", point, model, spot, "" if ang == "" else str(ang), "", ""]))
    return "\n".join(L) + "\n"


def coord_rows():
    out = []
    for m in ORDER:
        name, kind, lg, sh, gap = SHEETS[m]
        for k, p in REF.items():
            out.append({"model": m, "item": "기준점", "name": k, "x_mm": p[0], "y_mm": p[1], "note": (f"지름 {P1_DOT_MM:g} mm 속 빈 점 (안 지름 {P1_HOLE_MM:g} mm, 종이 방향 표지) + 십자" if k == "P1" else f"지름 {DOT_MM:g} mm 점 + 십자")})
        for s, c in spots(m).items():
            out.append({"model": m, "item": "자리 가운데", "name": s, "x_mm": c[0], "y_mm": c[1], "note": f"긴 십자선: 가로 y = {MID_Y:g}, 세로 x = {c[0]:g}"})
            if kind == "circle":
                out.append({"model": m, "item": "0° 윤곽 (실선)", "name": s, "x_mm": c[0], "y_mm": c[1], "note": f"가운데가 이 점인 지름 {lg:g} mm 원"})
                continue
            for ang, style in ((0, "0° 윤곽 (실선)"), (45, "45° 윤곽 (점선)")):
                for i, q in enumerate(rect_corners(c, lg, sh, ang)):
                    out.append({"model": m, "item": style + (" — 안내 상자" if kind == "guide" else ""), "name": f"{s} 꼭짓점 {i + 1}", "x_mm": round(q[0], 1), "y_mm": round(q[1], 1),
                                "note": f"{lg:g}×{sh:g}" + (", 실물 둘레는 이 안에 따라 그린다" if kind == "guide" else "")})
    return out


def draw(model, ax):
    from matplotlib.patches import Circle, Polygon
    name, kind, lg, sh, gap = SHEETS[model]
    ax.set_xlim(0, A4[0])
    ax.set_ylim(0, A4[1])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(A4[0] / 2.0, 201.0, f"{name}   [{model}]", ha="center", va="center", fontsize=15, fontweight="bold")
    ax.text(A4[0] / 2.0, 190.5, "실제 크기(100%)로 인쇄 · '페이지에 맞춤' 끄기 · 실선 = 0°, 점선 = 45°(시계 반대 방향) · L 파랑, C 검정, R 빨강", ha="center", va="center", fontsize=7.5)
    for k, p in REF.items():
        rd = (P1_DOT_MM if k == "P1" else DOT_MM) / 2.0
        ax.add_patch(Circle(p, rd, color="black", lw=0))
        for a, b in ((-rd - 4.5, -rd), (rd, rd + 4.5)):                                              # 십자는 점 밖에만 (속 빈 P1의 안쪽을 가리지 않게)
            ax.plot([p[0] + a, p[0] + b], [p[1], p[1]], color="black", lw=0.6)
            ax.plot([p[0], p[0]], [p[1] + a, p[1] + b], color="black", lw=0.6)
        if k == "P1":
            ax.add_patch(Circle(p, P1_HOLE_MM / 2.0, color="white", lw=0))
        dx = 13 if p[0] < 100 else -11
        ax.text(p[0] + dx, p[1] + (7 if p[1] < 100 else -7), f"{k} ({p[0]:g}, {p[1]:g})" + (" 속 빈 점" if k == "P1" else ""), ha="left" if dx > 0 else "right", va="center", fontsize=8)
    sp = spots(model)
    ax.plot([28, A4[0] - 28], [MID_Y, MID_Y], color="#555555", lw=0.5)                     # 긴 십자선 (가로, 세 자리가 함께 씀)
    for s, c in sp.items():
        col = SPOT_COLOR[s]
        ax.plot([c[0], c[0]], [30, 184], color=col, lw=0.5)                                  # 긴 십자선 (세로)
        ax.add_patch(Circle(c, 1.2, color=col))
        ax.text(c[0] + 2.5, 181.0, f"{s} ({c[0]:g}, {c[1]:g})", color=col, fontsize=9, ha="left", va="center", fontweight="bold")
        if kind == "circle":
            ax.add_patch(Circle(c, lg / 2.0, fill=False, ec=col, lw=1.0))
            continue
        lw0, a0 = (1.0, 1.0) if kind == "rect" else (0.5, 0.6)
        ax.add_patch(Polygon(rect_corners(c, lg, sh, 0), closed=True, fill=False, ec=col, lw=lw0, alpha=a0))
        ax.add_patch(Polygon(rect_corners(c, lg, sh, 45), closed=True, fill=False, ec=col, lw=lw0, ls=(0, (4, 3)), alpha=a0))
        r = (lg + sh) / 2.0 / math.sqrt(2.0) + 6.0                                           # 45° 방향 선을 윤곽 밖까지
        d = math.sqrt(0.5)
        ax.plot([c[0] - r * d, c[0] + r * d], [c[1] - r * d, c[1] + r * d], color=col, lw=0.5, ls=(0, (4, 3)))
    if kind == "guide":
        ax.text(A4[0] / 2.0, 26.5, "마우스: 실물을 옅은 안내 상자(120×79) 가운데에 긴 변을 맞춰 올린 뒤 둘레를 따라 그린다 (0° 실선, 45° 점선). 정답은 십자 가운데다.", ha="center", va="center", fontsize=8)
    ax.text(A4[0] / 2.0, 21.0, "▼  이 변을 카메라 쪽으로 (웹 화면에서 아래쪽)  ▼", ha="center", va="center", fontsize=11, fontweight="bold")
    x0 = A4[0] / 2.0 - 50.0                                                                  # 인쇄 배율 확인용 100 mm 자
    ax.plot([x0, x0 + 100.0], [12.0, 12.0], color="black", lw=0.8)
    for t in range(0, 101, 10):
        ax.plot([x0 + t, x0 + t], [12.0, 14.5 if t % 50 else 16.0], color="black", lw=0.6)
    ax.text(x0 + 50.0, 8.0, "100 mm — 인쇄한 뒤 자로 확인: 이 자 100 mm, P1–P2 사이 267 mm, P1–P4 사이(세로) 180 mm", ha="center", va="center", fontsize=7.5)


def make_paper(out_dir):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["svg.fonttype"] = "path"
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    size = (A4[0] / 25.4, A4[1] / 25.4)
    made = []
    with PdfPages(os.path.join(out_dir, "posgt_paper_4장.pdf")) as book:
        for m in ORDER:
            fig = plt.figure(figsize=size)
            draw(m, fig.add_axes([0, 0, 1, 1]))
            for ext in ("pdf", "svg"):
                p = os.path.join(out_dir, f"posgt_paper_{m}.{ext}")
                fig.savefig(p)
                made.append(p)
            book.savefig(fig)
            plt.close(fig)
    return made + [os.path.join(out_dir, "posgt_paper_4장.pdf")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true", help="기록 양식이 이미 있어도 다시 만든다 (주인이 채운 값이 사라진다)")
    a = ap.parse_args()
    paper = os.path.join(a.out, "paper")
    os.makedirs(paper, exist_ok=True)
    form = os.path.join(a.out, FORM_NAME)
    if os.path.exists(form) and not a.force:
        print(f"기록 양식이 이미 있어 그대로 둔다: {form}")
    else:
        with io.open(form, "w", encoding="utf-8-sig", newline="") as f:
            f.write(form_text().replace("\n", "\r\n"))
        print(f"기록 양식: {form}")
    rows = coord_rows()
    with io.open(os.path.join(paper, "posgt_paper_coords.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for p in make_paper(paper):
        print("종이:", p)
    for m in ORDER:
        print(header_line(m))


if __name__ == "__main__":
    main()

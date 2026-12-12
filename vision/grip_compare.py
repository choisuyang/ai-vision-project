#!/usr/bin/env python3
"""수정 전후 재생 결과 비교 (grip_run.py 출력 두 폴더).

녹화마다: 전이 순서, 잡기 진입 시각, 잡기·들기·놓기 있음(1)/없음(0).
시연 20판은 채점 때의 정답(gt_demo20.csv, 두 표시자 있음/없음이 같음)과 견준다.
있음/없음 세는 법(이 비교에서만): 잡기 = 사건에 잡기나 들기가 있음, 들기 = 들기가 있음,
놓기 = 잡기나 들기가 있은 뒤 놓기에 들어감. 잠근 score_demo20.py의 채점이 아니다.
쓰기: python3 grip_compare.py <전 폴더> <후 폴더> [gt_demo20.csv]
"""
import csv, glob, json, os, sys

def load(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*_result.json"))):
        r = json.load(open(p, encoding="utf-8"))
        out[os.path.basename(p)[:-12]] = r
    return out

def code(r):
    g = l = rel = 0
    held = False
    for t in r["transitions"]:
        if t["to"] in ("잡기", "들기"):
            g = 1; held = True
        if t["to"] == "들기":
            l = 1
        if t["to"] == "놓기" and held:
            rel = 1
        if t["to"] in ("없음", "접근"):
            held = False
    return f"{g}{l}{rel}"

def seq(r):
    return " ".join(f"{t['to']}@{t['rel_s']:.2f}" for t in r["transitions"])

def first(r, st):
    return [t["rel_s"] for t in r["transitions"] if t["to"] == st]

B, A = load(sys.argv[1]), load(sys.argv[2])
gt = {}
if len(sys.argv) > 3:
    for row in csv.DictReader(open(sys.argv[3], encoding="utf-8-sig")):
        gt[row["scene"]] = (row["trial_id"], f"{row['gt1_grasp']}{row['gt1_lift']}{row['gt1_release']}", f"{row['gt2_grasp']}{row['gt2_lift']}{row['gt2_release']}")
same = changed = 0
rows = []
for n in sorted(B):
    if n not in A:
        print("후에 없음:", n); continue
    b, a = B[n], A[n]
    sb, sa = seq(b), seq(a)
    cb, ca = code(b), code(a)
    g = gt.get(n)
    rows.append((n, cb, ca, g, sb, sa, b, a))
    if sb == sa: same += 1
    else: changed += 1
print(f"녹화 {len(rows)}개: 전이 순서·시각이 같은 것 {same}, 달라진 것 {changed}")
print()
print("== 달라진 녹화 ==")
for n, cb, ca, g, sb, sa, b, a in rows:
    if sb == sa: continue
    print(f"{n}  잡기·들기·놓기 {cb} → {ca}" + (f"  정답 {g[1]} ({g[0]})" if g else ""))
    print("   전:", sb)
    print("   후:", sa)
    whys = [t["why"] for t in a["transitions"] if t["to"] == "잡기"]
    print("   후 잡기 까닭:", whys)
print()
print("== 잡기·들기·놓기 있음/없음이 바뀐 녹화 ==")
k = 0
for n, cb, ca, g, *_ in rows:
    if cb != ca:
        k += 1
        print(f"{n}: {cb} → {ca}" + (f"  정답 {g[1]}" if g else ""))
print("없음" if not k else f"{k}개")
if gt:
    print()
    print("== 시연 20판 (채점에 쓴 20개) ==")
    okb = oka = 0
    for n, cb, ca, g, *_ in rows:
        if not g: continue
        okb += cb == g[1]; oka += ca == g[1]
        mark = "" if cb == ca else "  ← 바뀜"
        print(f"{g[0]} {n:24s} 정답 {g[1]} 전 {cb} {'맞음' if cb == g[1] else '틀림'} 후 {ca} {'맞음' if ca == g[1] else '틀림'}{mark}")
    print(f"맞은 판: 전 {okb}/20, 후 {oka}/20 (재생 기준. 채점 때 라이브 값은 16/20)")
    neg = [r for r in rows if r[3] and r[3][1][1] == "0"]
    print(f"정답에 들기가 없는 판 {len(neg)}개에서 들기: 전 {sum(r[1][1]=='1' for r in neg)}, 후 {sum(r[2][1]=='1' for r in neg)}")
    ng = [r for r in rows if r[3] and r[3][1][0] == "0"]
    print(f"정답에 잡기가 없는 판 {len(ng)}개에서 잡기: 전 {sum(r[1][0]=='1' for r in ng)}, 후 {sum(r[2][0]=='1' for r in ng)}")

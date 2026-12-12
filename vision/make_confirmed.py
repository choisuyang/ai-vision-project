#!/usr/bin/env python3
"""눈 확인 결과로 확정 프레임 폴더와 train/val 목록을 만든다 (원본은 읽기만, 복사. 라벨은 확정 박스로 새로 씀).

  python make_confirmed.py --frames <frames_20261206> --review-dir <review_assign> --out <새 폴더>
  python make_confirmed.py ... --dry-run --lists <목록만 둘 폴더>      # 폴더를 만들지 않고 장수와 목록만

규칙 (라벨 눈 확인 기준, 기획봇 2026-12-07 결정)
  train: label_review_*.csv에서 판정이 OK(자동 박스 그대로)·고침(고친 박스)인 장. 뺌·확인 필요는 안 씀.
         눈 확인을 안 한 장은 자동 검사 통과분(labels_check.csv status = 그대로)만 쓴다. 단 --review-all-classes(기본 box)의
         물체는 자동 통과분도 눈 확인한 장만 쓴다. 눈 확인 안 한 장이 남아 있으면 멈춘다 (--allow-unreviewed면 빼고 계속).
         눈 확인을 안 한 이상 장(자동 검사에 걸림)은 안 쓴다.
  val:   val_최종_기획봇결정.csv의 90장, 최종 박스. 그 밖의 val 프레임은 복사하지 않는다 (확인 안 함).
  같은 장을 두 파일이 다르게 판정했으면 멈춘다.
결과: <out>/classes.txt, <세션>/images·labels·depth·persons·meta.json, train_list.csv, val_list.csv, confirmed_log.txt
--out이 이미 있으면 멈춘다 (덮어쓰거나 지우지 않음).
"""
import argparse
import collections
import csv
import datetime as dt
import glob
import hashlib
import os
import shutil
import sys

COPY = ("images", "depth", "persons")
EXT = {"images": ".jpg", "depth": ".png", "persons": ".txt"}
W, H = 640, 480


def sha1_10(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()[:10]


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def stop(msg):
    sys.exit("멈춤: " + msg)


def parse_box(s, what):
    try:
        b = tuple(float(v) for v in s.split(","))
    except ValueError:
        b = ()
    if len(b) != 4 or not (0 <= b[0] < b[2] <= W and 0 <= b[1] < b[3] <= H):
        stop(f"박스가 이상합니다 ({what}): {s!r}")
    return b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--review-dir", required=True)
    ap.add_argument("--out")
    ap.add_argument("--val-file", default="val_최종_기획봇결정.csv")
    ap.add_argument("--review-all-classes", nargs="*", default=["box"], help="자동 통과분도 눈 확인한 장만 쓰는 물체")
    ap.add_argument("--allow-unreviewed", action="store_true", help="위 물체에 눈 확인 안 한 자동 통과분이 남아도 빼고 계속")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--lists", help="--dry-run일 때 목록과 로그를 둘 폴더")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    src = os.path.abspath(a.frames)
    if a.dry_run:
        dst = os.path.abspath(a.lists) if a.lists else stop("--dry-run에는 --lists가 필요합니다")
        os.makedirs(dst, exist_ok=True)
    else:
        if not a.out:
            stop("--out이 필요합니다")
        dst = os.path.abspath(a.out)
        if os.path.exists(dst):
            stop(f"--out이 이미 있습니다 ({dst})")
        if dst == src or dst.startswith(src + os.sep):
            stop("--out이 --frames 안입니다")
    names = [l.strip() for l in open(os.path.join(src, "classes.txt"), encoding="utf-8") if l.strip()]
    check_p = os.path.join(src, "labels_check.csv")
    check = {r["name"]: r for r in read(check_p)}
    files = sorted(glob.glob(os.path.join(a.review_dir, "label_review_*.csv")))
    val_p = os.path.join(a.review_dir, a.val_file)
    log = [f"make_confirmed.py {dt.datetime.now().isoformat(timespec='seconds')}{' (dry-run)' if a.dry_run else ''}", f"원본 {src}",
           f"labels_check.csv {sha1_10(check_p)}", "눈 확인 파일: " + ", ".join(f"{os.path.basename(f)} {sha1_10(f)}" for f in files),
           f"val 파일: {a.val_file} {sha1_10(val_p)}"]

    # ---- train ----
    seen = {}
    for f in files:
        for r in read(f):
            n = os.path.splitext(os.path.basename(r["파일"]))[0]
            if not r["세션"].startswith("train_"):
                continue
            if n not in check:
                stop(f"{os.path.basename(f)}: labels_check.csv에 없는 프레임 {n}")
            v = r["판정"].strip()
            if v not in ("OK", "고침", "뺌", "확인 필요"):
                stop(f"{os.path.basename(f)}: 판정이 비었거나 모르는 값 {v!r} ({n})")
            box = None
            if v == "OK":
                box = parse_box(r["자동 박스 (x1,y1,x2,y2)"], n)
            elif v == "고침":
                box = parse_box(r["고친 박스"], n)
            new = {"verdict": v, "box": box, "by": r["확인자"] or os.path.basename(f), "kind": r["표본/이상/val"], "why": r["이유"]}
            if n in seen and (seen[n]["verdict"], seen[n]["box"]) != (v, box):
                stop(f"같은 장을 두 파일이 다르게 판정: {n} ({seen[n]['by']} {seen[n]['verdict']} ↔ {new['by']} {v})")
            seen[n] = new
    train, skip = [], collections.Counter()
    unrev = []
    for n, c in sorted(check.items()):
        if c["set"] != "train":
            continue
        s, cls = c["session"], c["class"]
        if n in seen:
            r = seen[n]
            if r["box"] is None:
                skip[f"눈 확인 {r['verdict']}"] += 1
                continue
            src_box = f"눈 확인 {r['verdict']} ({r['by']}, {r['kind']})"
            box = r["box"]
        elif c["status"] == "그대로" and c["x1"] != "":
            if cls in a.review_all_classes:
                unrev.append(n)
                skip[f"{cls} 자동 통과인데 눈 확인 안 함"] += 1
                continue
            box, src_box = tuple(float(c[k]) for k in ("x1", "y1", "x2", "y2")), "자동 통과 (눈 확인 안 함)"
        else:
            skip["자동 검사에 걸렸고 눈 확인 안 함"] += 1
            continue
        train.append({"session": s, "name": n, "class": cls, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "box_from": src_box,
                      "auto_pass": int(c["status"] == "그대로"), "hand_touch_auto": c["hand_touch"], "auto_flags": c["flags"]})
    if unrev and not a.allow_unreviewed:
        msg = f"{'·'.join(a.review_all_classes)} 자동 통과분 중 눈 확인 안 한 장이 {len(unrev)}장 남았습니다 (앞 5개 {unrev[:5]}). 결과 파일을 기다리거나 --allow-unreviewed"
        if not a.dry_run:
            stop(msg)
        log.append("주의: " + msg)

    # ---- val ----
    val = []
    for r in read(val_p):
        n = os.path.splitext(os.path.basename(r["파일"]))[0]
        if n not in check or check[n]["set"].startswith("val") is False:
            stop(f"val 파일의 {n}이 labels_check.csv의 val 프레임이 아님")
        if r["최종 판정"] not in ("OK", "고침"):
            stop(f"val 최종 판정이 OK·고침이 아님: {n} {r['최종 판정']!r} (val은 빼지 않는다)")
        b = parse_box(r["최종 박스 (x1,y1,x2,y2)"], n)
        val.append({"session": r["세션"], "name": n, "class": check[n]["class"], "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3],
                    "box_from": f"val 최종 {r['최종 판정']} ({r['정한 방법']})", "occluded30": int(bool(r["손에 가린 30장"].strip())),
                    "val_set": check[n]["set"]})
    if len({v["name"] for v in val}) != len(val):
        stop("val 파일에 같은 프레임이 두 번 있습니다")

    def table(rows, key):
        c = collections.Counter(key(r) for r in rows)
        return ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
    log += [f"train 확정 {len(train)}장: 물체별 {table(train, lambda r: r['class'])}",
            f"  세션별 {table(train, lambda r: r['session'])}",
            f"  박스 출처 {table(train, lambda r: r['box_from'].split(' (')[0])}",
            f"  자동 검사 손 닿음 0인 장 (B3 재료 후보): 물체별 {table([r for r in train if r['hand_touch_auto'] == '0'], lambda r: r['class'])}",
            f"train에서 뺀 장: {dict(skip)}",
            f"val 확정 {len(val)}장: 세션별 {table(val, lambda r: r['session'])}, 손에 가린 30장 표시 {sum(v['occluded30'] for v in val)}장 ({table([v for v in val if v['occluded30']], lambda r: r['session'])})"]

    if not a.dry_run:
        need = [os.path.join(src, r["session"], p, r["name"] + EXT[p]) for r in train + val for p in COPY]
        miss = [p for p in need if not os.path.exists(p)]
        if miss:
            stop(f"없는 파일 {len(miss)}개 (앞 3개 {miss[:3]})")
        os.makedirs(dst)
        shutil.copy2(os.path.join(src, "classes.txt"), os.path.join(dst, "classes.txt"))
        for s in sorted({d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d, "images"))}):
            os.makedirs(os.path.join(dst, s, "images"))
            shutil.copy2(os.path.join(src, s, "meta.json"), os.path.join(dst, s, "meta.json"))
        for r in train + val:
            for p in COPY:
                os.makedirs(os.path.join(dst, r["session"], p), exist_ok=True)
                shutil.copy2(os.path.join(src, r["session"], p, r["name"] + EXT[p]), os.path.join(dst, r["session"], p, r["name"] + EXT[p]))
            os.makedirs(os.path.join(dst, r["session"], "labels"), exist_ok=True)
            cx, cy, w, h = (r["x1"] + r["x2"]) / 2 / W, (r["y1"] + r["y2"]) / 2 / H, (r["x2"] - r["x1"]) / W, (r["y2"] - r["y1"]) / H
            with open(os.path.join(dst, r["session"], "labels", r["name"] + ".txt"), "w", encoding="utf-8", newline="\n") as f:
                f.write(f"{names.index(r['class'])} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
    for name, rows in (("train_list.csv", train), ("val_list.csv", val)):
        with open(os.path.join(dst, name), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open(os.path.join(dst, "confirmed_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()

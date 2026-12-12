#!/usr/bin/env python3
"""프레임 폴더에서 고른 프레임만 모은 폴더를 만든다 (원본은 읽기만, 복사).

  python make_subset.py --frames "D:/.../frames_20261206" --out "D:/.../frames_20261206_autopass" --pick auto-pass

왜: augment_frames.py와 학습은 라벨 파일이 없는 프레임을 "물체 없는 배경"으로 읽는다. 자동 라벨 초안 폴더를 그대로 넣으면
확인 안 한 프레임과 라벨을 못 만든 프레임이 섞여 들어가므로, 쓸 프레임만 모은 폴더를 따로 만든다.

--pick auto-pass   labels_check.csv에서 set = train, status = 그대로 (자동 검사에 하나도 안 걸림), 박스 있음
--pick list --list <csv>   csv의 session·name 칸에 있는 프레임 (눈 확인 뒤 확정 목록용). train_·val_ 모두 가능
train 프레임: images, labels, depth, persons를 복사한다. 라벨 파일이 없는 프레임이 고른 목록에 있으면 멈춘다.
val 세션: meta.json만 복사하고 빈 images/를 만든다 (augment_frames.py가 train·val 녹화가 겹치는지 보게). --pick list면 고른 val 프레임도 복사.
--out이 이미 있으면 멈춘다 (덮어쓰거나 지우지 않음).
"""
import argparse
import csv
import datetime as dt
import hashlib
import os
import shutil
import sys

PARTS = ("images", "labels", "depth", "persons")
EXT = {"images": ".jpg", "labels": ".txt", "depth": ".png", "persons": ".txt"}


def sha1_10(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:10]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pick", choices=("auto-pass", "list"), required=True)
    ap.add_argument("--list", help="--pick list일 때 session·name 칸이 있는 csv")
    a = ap.parse_args(argv)
    src, out = os.path.abspath(a.frames), os.path.abspath(a.out)
    if os.path.exists(out):
        sys.exit(f"멈춤: --out이 이미 있습니다 ({out}). 다른 이름을 쓰세요 (덮어쓰지 않음)")
    if out == src or out.startswith(src + os.sep):
        sys.exit("멈춤: --out이 --frames 안입니다")
    check = os.path.join(src, "labels_check.csv")
    if a.pick == "auto-pass":
        rows = list(csv.DictReader(open(check, encoding="utf-8-sig")))
        picked = [(r["session"], r["name"]) for r in rows if r["set"] == "train" and r["status"] == "그대로" and r["x1"] != ""]
        why = f"labels_check.csv ({sha1_10(check)}) set=train, status=그대로, 박스 있음"
    else:
        if not a.list:
            sys.exit("멈춤: --pick list에는 --list가 필요합니다")
        rows = list(csv.DictReader(open(a.list, encoding="utf-8-sig")))
        picked = [(r["session"], r["name"]) for r in rows]
        why = f"{os.path.basename(a.list)} ({sha1_10(a.list)})"
    if len(set(picked)) != len(picked):
        sys.exit("멈춤: 고른 목록에 같은 프레임이 두 번 있습니다")
    sessions = sorted(d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d, "images")))
    missing = [f"{s}/{part}/{n}{EXT[part]}" for s, n in picked for part in PARTS
               if not os.path.exists(os.path.join(src, s, part, n + EXT[part]))]
    if missing:
        sys.exit(f"멈춤: 고른 프레임에 없는 파일 {len(missing)}개 (앞 5개 {missing[:5]})")
    os.makedirs(out)
    shutil.copy2(os.path.join(src, "classes.txt"), os.path.join(out, "classes.txt"))
    count = {}
    for s in sessions:
        os.makedirs(os.path.join(out, s, "images"))
        shutil.copy2(os.path.join(src, s, "meta.json"), os.path.join(out, s, "meta.json"))
        count[s] = 0
    for s, n in picked:
        for part in PARTS:
            os.makedirs(os.path.join(out, s, part), exist_ok=True)
            shutil.copy2(os.path.join(src, s, part, n + EXT[part]), os.path.join(out, s, part, n + EXT[part]))
        count[s] += 1
    lines = [f"make_subset.py {dt.datetime.now().isoformat(timespec='seconds')}", f"원본 {src}", f"고른 기준: {why}",
             f"프레임 {len(picked)}장 (images·labels·depth·persons 복사). 프레임이 0장인 세션은 meta.json과 빈 images/만 있음"]
    lines += [f"  {s}: {c}장" for s, c in count.items()]
    with open(os.path.join(out, "subset_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "subset_list.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "name"])
        w.writerows(picked)
    print("\n".join(lines))


if __name__ == "__main__":
    main()

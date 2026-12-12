#!/usr/bin/env python3
"""눈 확인 준비 (AI 비전 12-07 할 일 4번). labels_check.csv → 볼 장 목록 3개 + 확인용 그림. PC 전용 (OpenCV·numpy).

  python make_review.py --frames <3-b 프레임 폴더> [--out <그림 폴더, 기본 <frames>/_review>] [--no-images]

목록 (그림 없음, 볼트에 둘 수 있음)
  review_list.csv  볼 장 전부 = train 이상한 장 + train 무작위 표본 + val 확정 세트. `라벨 눈 확인 기준` 6번 양식(파일, 세션, 확인자,
                   표본/이상/val, 판정, 이유, 고친 박스, 가림, 메모)에 자동 박스·까닭·처리 제안·가림(자동 추정)·그림 위치를 붙였다.
  odd_list.csv     train 이상한 장 (자동 검사에 걸린 장)과 까닭
  val_set.csv      val 프레임 전부와 묶음 (val 확정 / val 확정 (가림 보충) / val 확인 안 함)
그림 (주인 손이 나오므로 볼트에 넣지 않는다)
  <out>/sheets/<세션>_<val|odd|sample>_NN.jpg  4장씩 (2x2), 원래 크기 640x480, 위·왼쪽에 10px 눈금 (숫자는 50px마다)
  <out>/zoom/<세션>/<이름>.jpg                  한 장씩 2배, 눈금 같음 (박스를 고칠 때 좌표 읽기용)
  박스 색: 초록 = 자동 검사 통과, 주황 = 자동 검사에 걸림. 박스가 없으면 라벨 없음.
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import augment_frames as af  # noqa: E402

KIND = {"val": "val", "이상": "odd", "표본": "sample"}
EN = {"COCO IoU<0.5": "iou<.5", "덩어리 2+": "blobs2+", "넓이 30%+": "size30", "손 닿음": "hand", "사람 박스만 겹침": "person",
      "못 찾음": "NONE", "평면 없음": "NOPLANE", "사람과 붙음": "STUCK"}
ML, MT = 34, 34  # 눈금 띠 (왼쪽, 위)


def ruled(img, row, k):
    """그림 한 장: k배 확대 + 자동 박스 + 눈금 띠 + 이름."""
    H, W = img.shape[:2]
    big = cv2.resize(img, (W * k, H * k), interpolation=cv2.INTER_CUBIC) if k > 1 else img.copy()
    if row["x1"] != "":
        x1, y1, x2, y2 = (int(float(row[c])) for c in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(big, (x1 * k, y1 * k), (x2 * k - 1, y2 * k - 1), (0, 140, 255) if row["flags"] else (0, 220, 0), 1)
    out = np.full((H * k + MT, W * k + ML, 3), 32, np.uint8)
    out[MT:, ML:] = big
    for v in range(0, W + 1, 10):
        x = ML + v * k
        cv2.line(out, (x, MT - (9 if v % 50 == 0 else 4)), (x, MT - 1), (255, 255, 255), 1)
        if v % 50 == 0 and v < W:
            cv2.putText(out, str(v), (x + 2, MT - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
    for v in range(0, H + 1, 10):
        y = MT + v * k
        cv2.line(out, (ML - (9 if v % 50 == 0 else 4), y), (ML - 1, y), (255, 255, 255), 1)
        if v % 50 == 0 and v < H:
            cv2.putText(out, str(v), (1, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
    fl = " ".join(EN.get(x, x) for x in row["flags"].split(", ") if x)
    txt = f"{row['name']}  [{KIND[row['review']]}]  {'box ' + ','.join(str(int(float(row[c]))) for c in ('x1', 'y1', 'x2', 'y2')) if row['x1'] != '' else 'NO LABEL'}  {fl}"
    cv2.putText(out, txt, (ML + 4, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 220, 255), 1, cv2.LINE_AA)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--lists", default="", help="목록 3개를 쓸 폴더 (기본 <frames>)")
    p.add_argument("--no-images", action="store_true")
    a = p.parse_args()
    out = a.out or os.path.join(a.frames, "_review")
    lists = a.lists or a.frames
    with open(os.path.join(a.frames, "labels_check.csv"), encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    box = lambda r: "" if r["x1"] == "" else ",".join(str(int(float(r[c]))) for c in ("x1", "y1", "x2", "y2"))
    rev = [r for r in rows if r["review"]]
    # 그림 위치: 세션·종류별로 4장씩
    where = {}
    groups = {}
    for r in rev:
        groups.setdefault((r["session"], KIND[r["review"]]), []).append(r)
    for (s, kd), g in groups.items():
        for i, r in enumerate(g):
            where[(r["session"], r["name"])] = (f"sheets/{s}_{kd}_{i // 4:02d}.jpg", ("왼쪽 위", "오른쪽 위", "왼쪽 아래", "오른쪽 아래")[i % 4])
    os.makedirs(lists, exist_ok=True)
    with open(os.path.join(lists, "review_list.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["파일", "세션", "확인자", "표본/이상/val", "판정", "이유", "고친 박스", "가림", "메모",
                    "자동 박스 (x1,y1,x2,y2)", "자동 검사 까닭", "처리 제안", "가림 (자동 추정)", "묶음", "그림", "그림 안 자리", "확대 그림"])
        for r in rev:
            sh, cell = where[(r["session"], r["name"])]
            w.writerow([f"{r['session']}/{r['name']}.jpg", r["session"], "", r["review"], "", "", "", "", "",
                        box(r), r["flags"], r["suggest"], "✓" if r["occl_auto"] == "1" else "", r["set"], sh, cell, f"zoom/{r['session']}/{r['name']}.jpg"])
    with open(os.path.join(lists, "odd_list.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["파일", "세션", "위치", "자동 검사 까닭", "자동 박스 (x1,y1,x2,y2)", "COCO IoU", "덩어리 수", "처리 제안", "손 수", "가림 (자동 추정)"])
        for r in rows:
            if r["review"] == "이상":
                w.writerow([f"{r['session']}/{r['name']}.jpg", r["session"], r["pos"], r["flags"], box(r), r["iou_coco"], r["n_blobs"], r["suggest"], r["n_hand"], "✓" if r["occl_auto"] == "1" else ""])
    with open(os.path.join(lists, "val_set.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["파일", "세션", "위치", "묶음", "처리", "자동 검사 까닭", "자동 박스 (x1,y1,x2,y2)", "COCO IoU", "손 수", "가림 (자동 추정)"])
        for r in rows:
            if r["session"].startswith("val_"):
                w.writerow([f"{r['session']}/{r['name']}.jpg", r["session"], r["pos"], r["set"], r["status"], r["flags"], box(r), r["iou_coco"], r["n_hand"], "✓" if r["occl_auto"] == "1" else ""])
    print("목록:", len(rev), "장 (val", sum(r["review"] == "val" for r in rev), "/ 이상", sum(r["review"] == "이상" for r in rev), "/ 표본", sum(r["review"] == "표본" for r in rev), ")")
    for (s, kd), g in sorted(groups.items()):
        print(f"  {s} {kd}: {len(g)}장, 자동 검사에 걸림 {sum(bool(r['flags']) for r in g)}, 라벨 없음 {sum(r['x1'] == '' for r in g)}")
    if a.no_images:
        return
    n_sheet = n_zoom = 0
    for (s, kd), g in sorted(groups.items()):
        os.makedirs(os.path.join(out, "sheets"), exist_ok=True)
        os.makedirs(os.path.join(out, "zoom", s), exist_ok=True)
        tiles = []
        for r in g:
            img = af.imread(os.path.join(a.frames, s, "images", r["name"] + ".jpg"))
            af.imwrite(os.path.join(out, "zoom", s, r["name"] + ".jpg"), ruled(img, r, 2), [cv2.IMWRITE_JPEG_QUALITY, 88])
            n_zoom += 1
            tiles.append(ruled(img, r, 1))
        for i in range(0, len(tiles), 4):
            part = tiles[i:i + 4]
            h, w_ = part[0].shape[:2]
            canvas = np.zeros((2 * h, 2 * w_, 3), np.uint8)
            for j, t in enumerate(part):
                canvas[(j // 2) * h:(j // 2 + 1) * h, (j % 2) * w_:(j % 2 + 1) * w_] = t
            af.imwrite(os.path.join(out, "sheets", f"{s}_{kd}_{i // 4:02d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
            n_sheet += 1
    print("그림:", n_sheet, "장 (4장씩) +", n_zoom, "장 (2배) →", out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""학습 프레임 늘리기 — 사다리 B2(오프라인 증강)와 B3(깊이로 잘라 붙이는 합성)를 따로 켠다. PC 전용 (Jetson 안 씀).

  python augment_frames.py --frames "D:/AI 비전 프로젝트/frames" --out "D:/AI 비전 프로젝트/frames_more" --aug 2 --yaml           # B2
  python augment_frames.py --frames ... --out ... --aug 2 --synth 2.0 --preview 20 --yaml                                         # B3 (= B2 + 합성)
  python augment_frames.py --frames ... --out ... --aug 2 --synth 2.0 --yaml --clean                                              # 같은 --out에 다시 (예전 결과 지움)

입력 (12-07 프레임 뽑기 3-b가 만드는 모양)
  <frames>/classes.txt                    클래스 이름 한 줄에 하나 (YOLO 번호 순서)
  <frames>/<세션>/images/<이름>.jpg        컬러 640x480
  <frames>/<세션>/labels/<이름>.txt        YOLO: cls cx cy w h (0~1)
  <frames>/<세션>/depth/<이름>.png         컬러에 정렬한 깊이 uint16 (B3와 B2 회전 박스에 씀)
  <frames>/<세션>/persons/<이름>.txt       사람·손 박스 cx cy w h [conf] (0~1), 사람이 없으면 빈 파일. **파일이 없는 프레임은 B3 재료로 안 씀**
  파일 이름: 3-b는 <세션>_f00000처럼 세션 이름으로 시작하게 짓는다. 아니면 aug 출력 이름 앞에 "<세션>__"을 붙인다 (세션끼리 덮어쓰지 않게)
  <frames>/<세션>/meta.json               {"color_intrinsics": {"fx","fy","ppx","ppy"}, "depth_scale": 0.001,
                                           "source_bags": [{"path", "sha1", "recorded_at"}]}   ← source_bags는 모든 세션에 꼭
  세션 이름: train_<물체>_s1, train_<물체>_s2, val_<물체>. **train_으로 시작하는 세션만** 늘릴 대상·재료로 쓴다.
  val_ 세션은 meta.json의 source_bags만 읽는다 (train과 같은 녹화인지 보려고). 이미지는 yaml의 val 목록에만 들어간다.
  이름에 train·val 글자가 있는데 규칙(소문자 train_·val_로 시작)에 안 맞으면 멈춘다. 그 밖의 세션은 건너뛰고 로그에 적는다.
멈추는 경우 (val 보호)
  train 세션과 val 세션의 source_bags가 겹침 (sha1, 파일 이름, 녹화 시각 중 하나라도 같음) / source_bags 없는 세션이 있음
  --out의 aug/·synth/에 예전 결과가 있음 (--clean이면 지우고 다시 만듦)
  끝에서 aug/·synth/의 파일 전체가 출처 csv와 1:1이 아님, 또는 출처 csv의 세션이 지금 train 세션이 아님
결과
  <out>/aug/images, aug/labels            B2: 실제 train 1장마다 변형 --aug 장
  <out>/synth/images, synth/labels        B3: 실제 train 장수 x --synth 장 (다른 train 프레임에 물체를 1~2개 붙임)
  <out>/aug_sources.csv, synth_sources.csv  늘린 이미지마다 1줄: 원본 프레임, 바꾼 것, 회전 박스 방식, 포화 비율, 붙인 물체·크기·자리
  <out>/synth/preview/                     합성 결과 --preview 장 (붙인 박스 표시, 눈으로 보기용. 학습에 안 씀)
  <out>/materials.csv                      B3 재료 후보마다 쓴 것/버린 까닭, 사람·손 박스 겹침
  <out>/data_B1.yaml, data_B2.yaml, data_B3.yaml  (--yaml) 학습 목록. val은 모두 val_ 실제 프레임. 맨 위 주석에 세션별 원본 녹화
  <out>/summary.txt
B2 변형 (OpenCV·numpy로 직접 씀, albumentations 없음 — 요청 없는 설치를 안 해서). 1장마다 아래를 각각 확률로:
  손 모양 가림 p0.5 (박스 한쪽에서 들어오는 살색 둥근 사각형, 박스 넓이의 15~45%, 라벨은 그대로)
  → 회전 p0.7 (±15°, 빈 모서리는 검정)
  → 밝기·대비 p0.8 (밝기 −0.2~+0.3 x 255, 대비 ±40% 평균 기준) → 흐림 p0.5 (가우스 3~7 또는 움직임 3~11 방향 무작위) → 노이즈 p0.4 (가우스 σ 2~8% x 255)
  회전 뒤 박스 (--rot-box auto): 깊이가 있으면 박스 안 물체 마스크(작업대 평면 위 점)를 같이 돌려 박스를 다시 잡고,
  라벨과 마스크 사이 여백을 다시 더한다 (0°면 원래 라벨 그대로). 마스크를 못 만들 때만 클래스별: mouse = ellipse, 나머지 = corners.
  회전 뒤 박스가 화면 밖으로 70% 넘게 나가면 그 박스는 뺀다. Ultralytics 기본 온라인 증강은 학습 때 그대로.
B3 합성 (OpenCV·numpy): 재료 = train 프레임의 라벨 박스 안에서 작업대 평면보다 --plane-mm 이상 높은 점 (정렬 깊이 + 내부 파라미터로 3D 평면 RANSAC).
  물체 마스크(B2 회전 박스와 같은 함수 box_mask): 박스 둘레 6픽셀까지 실제 값을 보고 닫기·열기 → 가장 큰 덩어리 → 안쪽 구멍만 메움
  (1픽셀 검은 테두리를 두르고 채워서, 물체가 박스 네 변에 닿아도 모서리 배경을 물체로 채우지 않는다).
  사람·손 박스와 겹친 박스, persons 파일이 없는 프레임의 박스, 손·팔이 박스 밖으로 이어진 박스(바깥 띠에 높은 점이 많음),
  화면 끝에 닿은 박스, 마스크가 너무 작은 박스는 버린다.
  붙이기 = 다른 train 프레임의 빈 작업대 자리 (기존 박스와 안 겹침). 크기 = 원근(가로는 재료 아래쪽 깊이 / 붙일 자리 5x5 중앙값 깊이,
  세로는 위 끝을 3D로 옮겨 다시 비춘 높이 비) x 무작위 --scale, 최종 배율은 --scale-clip으로 자른다 (잘린 횟수를 csv에).
  box 클래스(--az-classes)는 재료 자리와 방위각 atan(X/Z)이 ±--az-max(10°) 안인 자리에만 붙이고, 그런 자리가 없으면 다른 재료를 고른다
  (네모 물체는 옆으로 옮기면 보이는 옆면이 달라짐). 방위각 차이는 붙인 물체마다 csv에 남긴다.
  라벨 = 붙인 픽셀의 박스. 합성 이미지에는 B2 변형을 다시 하지 않는다.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import sys

import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png")
OUT_ITEMS = ("aug", "synth", "aug_sources.csv", "synth_sources.csv", "materials.csv",
             "data_B1.yaml", "data_B2.yaml", "data_B3.yaml", "summary.txt")  # --clean이 지우는 것 (이것만)


class GuardError(ValueError):
    """val 보호·출력 폴더 검사에 걸림 → 멈춘다 (assert와 달리 python -O에서도 꺼지지 않음)."""


# ---------- 파일 (Windows 한글 경로: cv2.imread/imwrite가 못 읽어서 numpy로) ----------
def imread(path, flags=cv2.IMREAD_COLOR):
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, flags) if buf.size else None


def imwrite(path, img, params=None):
    ext = os.path.splitext(path)[1]
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        raise IOError(f"이미지 저장 실패: {path}")
    buf.tofile(path)


def read_labels(path):
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) == 5:
                    out.append((int(p[0]), *map(float, p[1:])))
    return out


def write_labels(path, labels):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for c, cx, cy, w, h in labels:
            f.write(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def read_csv(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def yolo_to_px(lab, W, H):
    c, cx, cy, w, h = lab
    return c, (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H


def px_to_yolo(c, x1, y1, x2, y2, W, H):
    return c, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H


def int_box(x1, y1, x2, y2, W, H):
    return max(0, int(round(x1))), max(0, int(round(y1))), min(W, int(round(x2))), min(H, int(round(y2)))


# ---------- 세션 ----------
def list_sessions(frames):
    """세션을 이름 앞부분으로 나눈다. 이름에 train·val 글자가 있는데 규칙(소문자 train_·val_로 시작)에 안 맞으면 멈춘다."""
    train, val, other, bad = [], [], [], []
    for d in sorted(os.listdir(frames)):
        if not os.path.isdir(os.path.join(frames, d, "images")):
            continue
        if d.startswith("train_"):
            train.append(d)
        elif d.startswith("val_"):
            val.append(d)
        elif "train" in d.lower() or "val" in d.lower():
            bad.append(d)
        else:
            other.append(d)
    if bad:
        raise GuardError(f"세션 이름이 규칙에 안 맞습니다 (소문자 train_ 또는 val_로 시작해야 함): {bad}")
    return train, val, other


def list_frames(frames, session):
    """train 세션의 (이미지 경로, 라벨 경로, 깊이 경로 또는 None) 목록."""
    if not session.startswith("train_"):  # val_ 보호 (두 번째 잠금)
        raise GuardError(f"train_ 세션만 읽는다: {session}")
    out = []
    for p in sorted(glob.glob(os.path.join(frames, session, "images", "*"))):
        if not p.lower().endswith(IMG_EXT):
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        dp = os.path.join(frames, session, "depth", stem + ".png")
        out.append({"session": session, "stem": stem, "image": p,
                    "label": os.path.join(frames, session, "labels", stem + ".txt"),
                    "depth": dp if os.path.exists(dp) else None})
    return out


def load_meta(frames, session):
    p = os.path.join(frames, session, "meta.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def bag_keys(b):
    """녹화 하나를 알아보는 열쇠: sha1, 파일 이름, 녹화 시각 (하나라도 같으면 같은 녹화로 본다)."""
    k = set()
    if b.get("sha1"):
        k.add("sha1 " + str(b["sha1"]).lower())
    if b.get("path"):
        k.add("파일 " + os.path.basename(str(b["path"]).replace("\\", "/")).lower())
    if b.get("recorded_at"):
        k.add("시각 " + str(b["recorded_at"]))
    return k


def check_sources(frames, train, val):
    """train 세션과 val 세션이 같은 녹화에서 나오지 않았는지 본다 (val은 meta.json의 source_bags만 읽음). {세션: source_bags}"""
    bags, missing = {}, []
    for s in train + val:
        b = (load_meta(frames, s) or {}).get("source_bags")
        # 목록이 아니거나, 비었거나, 경로·sha1·녹화 시각이 하나도 없는 항목([{}] 등)이 있으면 확인할 수 없다
        if not isinstance(b, list) or not b or any(not isinstance(x, dict) or not bag_keys(x) for x in b):
            missing.append(s)
            b = []
        bags[s] = b
    if missing:
        raise GuardError(f"meta.json에 source_bags(녹화 경로·sha1·녹화 시각)가 없거나 빈 항목이 있는 세션: {missing}. "
                         "train·val이 같은 녹화인지 확인할 수 없어 멈춥니다 (3-b가 써야 함)")
    clash = []
    for t in train:
        for v in val:
            common = set().union(*[bag_keys(x) for x in bags[t]]) & set().union(*[bag_keys(x) for x in bags[v]])
            if common:
                clash.append(f"{t} ↔ {v} ({', '.join(sorted(common))})")
    if clash:
        raise GuardError("train과 val이 같은 녹화에서 나왔습니다 (val 점수가 부풀려짐): " + "; ".join(clash))
    return bags


def read_persons(frames, session, stem, W, H):
    """사람·손 박스 px 목록 (3-b가 B0 YOLO person 등으로 남김). 파일이 없으면 None (모름)."""
    p = os.path.join(frames, session, "persons", stem + ".txt")
    if not os.path.exists(p):
        return None
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            q = line.split()
            if len(q) >= 4:
                cx, cy, w, h = map(float, q[:4])
                out.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return out


def boxes_touch(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


# ---------- 출력 폴더 ----------
def has_files(d):
    return os.path.isdir(d) and any(files for _, _, files in os.walk(d))


def clean_out(out, log):
    gone = []
    for name in OUT_ITEMS:
        p = os.path.join(out, name)
        if os.path.isdir(p):
            shutil.rmtree(p)
            gone.append(name + "/")
        elif os.path.isfile(p):
            os.remove(p)
            gone.append(name)
    log(f"--clean: 예전 결과 지움 {gone or '(없음)'}")


def stems(d):
    return {os.path.splitext(f)[0] for f in os.listdir(d)} if os.path.isdir(d) else set()


def verify_outputs(out, train):
    """aug/·synth/의 파일 전체가 출처 csv와 1:1인지, 출처 csv의 세션이 모두 지금 train 세션인지. 문제 목록."""
    problems, train = [], set(train)
    for part, csv_name in (("aug", "aug_sources.csv"), ("synth", "synth_sources.csv")):
        d = os.path.join(out, part)
        if not os.path.isdir(d):
            continue
        rows = read_csv(os.path.join(out, csv_name))
        names = [os.path.splitext(os.path.basename(r["image"]))[0] for r in rows]
        imgs, labs = stems(os.path.join(d, "images")), stems(os.path.join(d, "labels"))
        if len(set(names)) != len(names) or imgs != set(names) or labs != set(names):
            problems.append(f"{part}: 이미지 {len(imgs)}장·라벨 {len(labs)}개, 출처 csv {len(rows)}줄 — 1:1이 아님 "
                            f"(csv에 없는 파일 {sorted((imgs | labs) - set(names))[:5]}, 파일 없는 줄 {sorted(set(names) - imgs)[:5]})")
        used = set()
        for r in rows:
            if part == "aug":
                used.add(r["src_session"])
            else:
                used.add(r["base_session"])
                used.update(re.findall(r"@([^/\s|]+)/", r.get("pastes", "")))
        stale = sorted(s for s in used if s not in train)
        if stale:
            problems.append(f"{part}: 출처 csv의 세션 {stale}이 지금 train 세션이 아님 (이름을 바꿨거나 val로 옮김)")
    return problems


# ---------- B2: 오프라인 증강 ----------
def skin_bgr(rng):
    hsv = np.uint8([[[rng.integers(5, 20), rng.integers(60, 150), rng.integers(120, 230)]]])
    return [int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]]


def hand_occlusion(img, boxes_px, rng, frac=(0.15, 0.45)):
    """박스 하나를 골라 한쪽 가장자리에서 들어오는 살색 둥근 사각형으로 일부를 가린다. (바꾼 그림, 설명)"""
    if not boxes_px:
        return img, ""
    H, W = img.shape[:2]
    k = int(rng.integers(len(boxes_px)))
    _, x1, y1, x2, y2 = boxes_px[k]
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 8:
        return img, ""
    side = ["left", "right", "top", "bottom"][int(rng.integers(4))]
    f = float(rng.uniform(*frac))
    if side in ("left", "right"):
        depth_in, span = f * bw, float(rng.uniform(0.5, 0.9)) * bh   # 들어온 깊이 x 손 폭
        cy = float(rng.uniform(y1 + span / 2, y2 - span / 2))
        ox1, ox2 = (x1 - 0.6 * depth_in, x1 + depth_in) if side == "left" else (x2 - depth_in, x2 + 0.6 * depth_in)
        oy1, oy2 = cy - span / 2, cy + span / 2
        inside = depth_in * span
    else:
        depth_in, span = f * bh, float(rng.uniform(0.5, 0.9)) * bw
        cx = float(rng.uniform(x1 + span / 2, x2 - span / 2))
        oy1, oy2 = (y1 - 0.6 * depth_in, y1 + depth_in) if side == "top" else (y2 - depth_in, y2 + 0.6 * depth_in)
        ox1, ox2 = cx - span / 2, cx + span / 2
        inside = depth_in * span
    mask = np.zeros((H, W), np.uint8)
    r = int(max(2, 0.35 * min(ox2 - ox1, oy2 - oy1)))
    p1 = (int(max(0, ox1)), int(max(0, oy1)))
    p2 = (int(min(W - 1, ox2)), int(min(H - 1, oy2)))
    cv2.rectangle(mask, (p1[0] + r, p1[1]), (p2[0] - r, p2[1]), 255, -1)
    cv2.rectangle(mask, (p1[0], p1[1] + r), (p2[0], p2[1] - r), 255, -1)
    for cx_, cy_ in ((p1[0] + r, p1[1] + r), (p2[0] - r, p1[1] + r), (p1[0] + r, p2[1] - r), (p2[0] - r, p2[1] - r)):
        cv2.circle(mask, (cx_, cy_), r, 255, -1)
    color = np.array(skin_bgr(rng), np.float32)
    tex = color + rng.normal(0, 6, img.shape).astype(np.float32)
    a = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32)[..., None] / 255.0
    out = (img.astype(np.float32) * (1 - a) + tex * a).clip(0, 255).astype(np.uint8)
    return out, f"손가림 박스{k} {side} {100 * inside / (bw * bh):.0f}%"


B2_P = {"occ": 0.5, "rot": 0.7, "bc": 0.8, "blur": 0.5, "noise": 0.4}
B2_RANGE = {"rot_deg": 15.0, "bright": (-0.2, 0.3), "contrast": 0.4, "gauss_k": (3, 7), "motion_k": (3, 11), "noise_std": (0.02, 0.08)}
MIN_VIS = 0.3  # 회전 뒤 박스가 화면 안에 이 비율보다 적게 남으면 뺌
ELLIPSE_CLASSES = ("mouse",)  # 윤곽이 타원에 가까운 클래스. 깊이 마스크가 없을 때만 ellipse, 나머지(tumbler·box)는 corners
AZ_CLASSES = ("box",)  # 옆으로 옮기면 보이는 옆면이 달라지는 네모 물체 → B3에서 재료 자리와 방위각이 비슷한 곳에만 붙임 (--az-classes 기본값)
SAT_HIGH = 0.3  # 박스 안 포화 비율이 이보다 크면 "포화 많은 장"으로 셈


def fallback_method(cls, names):
    n = names[cls] if 0 <= cls < len(names) else ""
    return "ellipse" if n in ELLIPSE_CLASSES else "corners"


def rotate_boxes(boxes_px, M, W, H, method, masks=None):
    """회전 행렬 M으로 박스를 돌린다. method는 하나 또는 박스마다:
    mask: 물체 마스크 픽셀(네 모서리)을 돌린 범위 + 라벨과 마스크 사이 여백, ellipse: 박스에 내접한 타원 점 36개, corners: 네 모서리.
    화면 안으로 자르고 남은 비율이 적으면 뺀다."""
    out = []
    t = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    for i, (c, x1, y1, x2, y2) in enumerate(boxes_px):
        m = method[i] if isinstance(method, (list, tuple)) else method
        pad = (0.0, 0.0, 0.0, 0.0)
        if m == "mask":
            X0, Y0, mk = masks[i]
            ys, xs = np.nonzero(mk)
            xs, ys = xs.astype(np.float64) + X0, ys.astype(np.float64) + Y0
            pts = np.concatenate([np.stack([xs + dx, ys + dy], axis=1) for dx in (0.0, 1.0) for dy in (0.0, 1.0)])
            # 라벨과 마스크 사이 여백 (사람 라벨의 여유, 마스크에서 빠진 바닥 5mm 등) → 돌린 뒤 같은 쪽에 다시 더한다
            pad = (max(0.0, xs.min() - x1), max(0.0, ys.min() - y1), max(0.0, x2 - (xs.max() + 1)), max(0.0, y2 - (ys.max() + 1)))
        elif m == "corners":
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float64)
        else:
            cx, cy, a, b = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2, (y2 - y1) / 2
            pts = np.stack([cx + a * np.cos(t), cy + b * np.sin(t)], axis=1)
        q = pts @ M[:, :2].T + M[:, 2]
        nx1, ny1, nx2, ny2 = q[:, 0].min() - pad[0], q[:, 1].min() - pad[1], q[:, 0].max() + pad[2], q[:, 1].max() + pad[3]
        full = max(1e-6, (nx2 - nx1) * (ny2 - ny1))
        cx1, cy1, cx2, cy2 = max(0.0, nx1), max(0.0, ny1), min(float(W), nx2), min(float(H), ny2)
        if cx2 - cx1 < 2 or cy2 - cy1 < 2 or (cx2 - cx1) * (cy2 - cy1) / full < MIN_VIS:
            continue
        out.append((c, cx1, cy1, cx2, cy2))
    return out


def motion_kernel(k, angle_deg):
    ker = np.zeros((k, k), np.float32)
    c = (k - 1) / 2
    dx, dy = np.cos(np.deg2rad(angle_deg)) * c, np.sin(np.deg2rad(angle_deg)) * c
    cv2.line(ker, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    return ker / ker.sum()


def augment_one(img, boxes_px, rng, rot_box="corners", masks=None):
    """B2 변형 1번. (그림, 박스 px 목록, 한 일 설명 목록, 회전으로 생긴 빈칸이 아닌 곳 bool 또는 None)"""
    H, W = img.shape[:2]
    done, valid = [], None
    if boxes_px and rng.random() < B2_P["occ"]:
        img, occ = hand_occlusion(img, boxes_px, rng)
        if occ:
            done.append(occ)
    if rng.random() < B2_P["rot"]:
        ang = float(rng.uniform(-B2_RANGE["rot_deg"], B2_RANGE["rot_deg"]))
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        valid = cv2.warpAffine(np.full((H, W), 255, np.uint8), M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        n0 = len(boxes_px)
        boxes_px = rotate_boxes(boxes_px, M, W, H, rot_box, masks)
        done.append(f"회전 {ang:+.1f}°" + (f" (박스 {n0 - len(boxes_px)}개 화면 밖)" if len(boxes_px) < n0 else ""))
    if rng.random() < B2_P["bc"]:
        b = float(rng.uniform(*B2_RANGE["bright"]))
        c = float(rng.uniform(-B2_RANGE["contrast"], B2_RANGE["contrast"]))
        f = img.astype(np.float32)
        m = float(f.mean())
        img = ((f - m) * (1 + c) + m + b * 255).clip(0, 255).astype(np.uint8)
        done.append(f"밝기 {b:+.2f} 대비 {c:+.2f}")
    if rng.random() < B2_P["blur"]:
        if rng.random() < 0.5:
            k = int(rng.choice(np.arange(B2_RANGE["gauss_k"][0], B2_RANGE["gauss_k"][1] + 1, 2)))
            img = cv2.GaussianBlur(img, (k, k), 0)
            done.append(f"흐림 k{k}")
        else:
            k = int(rng.choice(np.arange(B2_RANGE["motion_k"][0], B2_RANGE["motion_k"][1] + 1, 2)))
            ang = float(rng.uniform(0, 180))
            img = cv2.filter2D(img, -1, motion_kernel(k, ang))
            done.append(f"움직임흐림 k{k} {ang:.0f}°")
    if rng.random() < B2_P["noise"]:
        s = float(rng.uniform(*B2_RANGE["noise_std"])) * 255
        img = (img.astype(np.float32) + rng.normal(0, s, img.shape)).clip(0, 255).astype(np.uint8)
        done.append(f"노이즈 σ{s:.0f}")
    return img, boxes_px, done, valid


def sat_frac(img, boxes_px, valid=None):
    """박스 안(회전으로 생긴 검은 빈칸은 뺌) 픽셀 중 회색값이 0~1 또는 254~255로 잘린 비율. 박스가 없으면 None."""
    H, W = img.shape[:2]
    reg = np.zeros((H, W), bool)
    for _, x1, y1, x2, y2 in boxes_px:
        X1, Y1, X2, Y2 = int_box(x1, y1, x2, y2, W, H)
        reg[Y1:Y2, X1:X2] = True
    if valid is not None:
        reg &= valid
    if not reg.any():
        return None
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(((g <= 1) | (g >= 254))[reg].mean())


def box_mask(above, X1, Y1, X2, Y2, pad=6):
    """박스 안의 높은 점 → 정리한 물체 마스크 (박스 크기 uint8): 닫기·열기, 가장 큰 덩어리, 안쪽 구멍 메우기.
    닫기·열기는 박스 둘레 pad픽셀까지 실제 값을 넣고 한 뒤 박스로 자른다. 박스만 잘라서 하면 OpenCV가 박스 변을 벽처럼 다뤄
    물체와 변 사이의 좁은 틈(타원이 변에 닿는 곳 둘레)이 물체로 메워진다. 화면 밖은 배경으로 둔다."""
    H, W = above.shape
    m = np.zeros((Y2 - Y1 + 2 * pad, X2 - X1 + 2 * pad), np.uint8)
    y1, y2, x1, x2 = max(0, Y1 - pad), min(H, Y2 + pad), max(0, X1 - pad), min(W, X2 + pad)
    m[y1 - (Y1 - pad):y2 - (Y1 - pad), x1 - (X1 - pad):x2 - (X1 - pad)] = np.where(above[y1:y2, x1:x2], 255, 0)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return largest_filled(np.ascontiguousarray(m[pad:-pad, pad:-pad]))


def object_masks(z, intr, boxes_px, rng, args, persons=None):
    """B2 회전 박스용 물체 마스크. 박스마다 (X1, Y1, 마스크) 또는 None (평면 못 찾음, 너무 작음, 박스를 덜 채움)."""
    H, W = z.shape
    pl = frame_plane(z, intr, boxes_px, rng, persons=persons)
    if pl is None or pl[2] < 0.5:
        return [None] * len(boxes_px)
    above = np.nan_to_num(height_map(z, intr, pl), nan=0.0) >= args.plane_mm
    out = []
    for _, x1, y1, x2, y2 in boxes_px:
        X1, Y1, X2, Y2 = int_box(x1, y1, x2, y2, W, H)
        if X2 - X1 < 8 or Y2 - Y1 < 8:
            out.append(None)
            continue
        m = box_mask(above, X1, Y1, X2, Y2)
        ys, xs = np.nonzero(m)
        if len(xs) == 0 or (m > 0).mean() < args.min_fill or (xs.max() + 1 - xs.min()) < args.mask_span * (X2 - X1) \
                or (ys.max() + 1 - ys.min()) < args.mask_span * (Y2 - Y1):
            out.append(None)  # 마스크가 박스를 덜 채움 (반사로 깊이 빠짐 등) → 클래스별 방식으로
            continue
        out.append((X1, Y1, m))
    return out


def rot_methods(frames, fr, boxes_px, names, metas, rng, args):
    """박스마다 회전 박스 방식과 마스크. auto: 마스크가 있으면 mask, 없으면 클래스별."""
    if args.rot_box != "auto":
        return [args.rot_box] * len(boxes_px), [None] * len(boxes_px)
    s = fr["session"]
    if s not in metas:
        metas[s] = load_meta(frames, s)
    meta = metas[s]
    masks = [None] * len(boxes_px)
    if boxes_px and fr["depth"] is not None and meta and "color_intrinsics" in meta:
        z = depth_mm(fr["depth"], meta)
        H, W = z.shape
        persons = read_persons(frames, s, fr["stem"], W, H)
        masks = object_masks(z, meta["color_intrinsics"], boxes_px, rng, args, persons=persons)
    return ["mask" if m is not None else fallback_method(b[0], names) for b, m in zip(boxes_px, masks)], masks


def out_stem(fr):
    """출력 파일 이름의 몸통. 프레임 이름이 세션 이름으로 시작하지 않으면 세션을 앞에 붙인다 (두 세션의 같은 이름이 덮어쓰지 않게)."""
    return fr["stem"] if fr["stem"].startswith(fr["session"]) else f"{fr['session']}__{fr['stem']}"


def run_b2(frames, out, train_frames, n_aug, names, args, log):
    rng = np.random.default_rng(args.seed)
    prng = np.random.default_rng(args.seed + 2)  # 회전 박스 마스크의 평면 맞추기용 (증강 난수와 따로)
    os.makedirs(os.path.join(out, "aug", "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "aug", "labels"), exist_ok=True)
    rows, dropped, metas, meth_n = [], 0, {}, {}
    seen = {}
    for fr in train_frames:  # 출력 이름이 겹치면 쓰기 전에 멈춘다 (덮어쓰고 나서 1:1 검사에서 걸리는 것보다 먼저)
        o = seen.setdefault(out_stem(fr), fr)
        if o is not fr:
            raise GuardError(f"aug 출력 이름이 겹칩니다: {o['session']}/{o['stem']} ↔ {fr['session']}/{fr['stem']} → {out_stem(fr)}")
    for fr in train_frames:
        img = imread(fr["image"])
        H, W = img.shape[:2]
        labs = read_labels(fr["label"])
        boxes = [yolo_to_px(lb, W, H) for lb in labs]
        methods, masks = rot_methods(frames, fr, boxes, names, metas, prng, args)
        s_src = sat_frac(img, boxes)
        for k in range(n_aug):
            new_img, nb, done, valid = augment_one(img, boxes, rng, methods, masks)
            dropped += len(boxes) - len(nb)
            rotated = valid is not None
            if rotated:
                for m in methods:
                    meth_n[m] = meth_n.get(m, 0) + 1
            s_new = sat_frac(new_img, nb, valid)
            name = f"{out_stem(fr)}_a{k + 1}"
            imwrite(os.path.join(out, "aug", "images", name + ".jpg"), new_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            write_labels(os.path.join(out, "aug", "labels", name + ".txt"), [px_to_yolo(*b, W, H) for b in nb])
            rows.append({"image": f"aug/images/{name}.jpg", "src_session": fr["session"], "src_image": os.path.basename(fr["image"]),
                         "k": k + 1, "transforms": " | ".join(done) or "(없음)", "boxes_in": len(boxes), "boxes_out": len(nb),
                         "rot_box": "/".join(methods) if rotated else "",
                         "sat_box": "" if s_new is None else round(s_new, 4), "sat_src": "" if s_src is None else round(s_src, 4),
                         "black_frac": round(1.0 - float(valid.mean()), 4) if rotated else 0.0})
    write_csv(os.path.join(out, "aug_sources.csv"), rows)
    n = max(1, len(rows))
    sat_hi = sum(1 for r in rows if r["sat_box"] != "" and r["sat_box"] > SAT_HIGH)
    src_hi = len({(r["src_session"], r["src_image"]) for r in rows if r["sat_src"] != "" and r["sat_src"] > SAT_HIGH})
    black = [r["black_frac"] for r in rows if r["rot_box"]]
    log(f"B2 증강: 실제 train {len(train_frames)}장 x {n_aug} = {len(rows)}장, 회전으로 화면 밖에 나가 뺀 박스 {dropped}개")
    log(f"B2 회전 박스 방식 (돌린 박스 수): {dict(sorted(meth_n.items()))} (--rot-box {args.rot_box})")
    log(f"B2 포화: 박스 안 픽셀의 {100 * SAT_HIGH:.0f}% 넘게 0·255로 잘린 장 {sat_hi}/{len(rows)} ({100 * sat_hi / n:.1f}%), "
        f"원본에서 이미 넘은 프레임 {src_hi}장")
    log(f"B2 검은 모서리 (회전한 장): {len(black)}/{len(rows)}장, 화면의 평균 {100 * float(np.mean(black)) if black else 0:.1f}% "
        f"(가장 큰 {100 * max(black) if black else 0:.1f}%)")
    return rows


# ---------- B3: 깊이로 잘라 붙이는 합성 ----------
def depth_mm(path, meta):
    raw = imread(path, cv2.IMREAD_UNCHANGED)
    return raw.astype(np.float32) * float(meta.get("depth_scale", 0.001)) * 1000.0


def backproject(z, intr, us, vs):
    return np.stack([(us - intr["ppx"]) * z / intr["fx"], (vs - intr["ppy"]) * z / intr["fy"], z], axis=-1)


def fit_plane(P, rng, iters=200, thr=5.0):
    """3D 점 P(Nx3, mm)에 평면 n·p + d = 0을 RANSAC으로 맞춘다. 카메라(원점) 쪽이 + (높이). (n, d, 안쪽 비율)"""
    best, best_n = None, -1
    N = len(P)
    if N < 50:
        return None
    for _ in range(iters):
        p0, p1, p2 = P[rng.choice(N, 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        L = np.linalg.norm(n)
        if L < 1e-6:
            continue
        n = n / L
        d = -float(n @ p0)
        cnt = int((np.abs(P @ n + d) < thr).sum())
        if cnt > best_n:
            best, best_n = (n, d), cnt
    if best is None:  # 고른 세 점이 매번 한 줄에 놓임 (점이 한 줄뿐인 깊이 등)
        return None
    n, d = best
    inl = P[np.abs(P @ n + d) < thr]
    c = inl.mean(axis=0)
    n = np.linalg.svd(inl - c, full_matrices=False)[2][-1]  # full_matrices면 N x N 행렬을 만들어 수 GB가 됨
    d = -float(n @ c)
    if d < 0:  # 카메라(원점)가 + 쪽이 되게
        n, d = -n, -d
    return n, d, len(inl) / N


def height_map(z, intr, plane):
    H, W = z.shape
    vs, us = np.mgrid[0:H, 0:W].astype(np.float32)
    P = backproject(z, intr, us, vs)
    h = P @ plane[0] + plane[1]
    h[z <= 0] = np.nan
    return h


def frame_plane(z, intr, boxes_px, rng, margin=15, stride=4, persons=None):
    H, W = z.shape
    keep = z > 0
    for _, x1, y1, x2, y2 in boxes_px:
        keep[max(0, int(y1) - margin):int(y2) + margin, max(0, int(x1) - margin):int(x2) + margin] = False
    if persons:
        keep_p = keep.copy()
        for x1, y1, x2, y2 in persons:
            keep_p[max(0, int(y1)):min(H, int(y2)), max(0, int(x1)):min(W, int(x2))] = False
        if int(keep_p[::stride, ::stride].sum()) >= 50:
            keep = keep_p
    vs, us = np.nonzero(keep[::stride, ::stride])
    vs, us = vs * stride, us * stride
    if len(vs) > 20000:
        sel = rng.choice(len(vs), 20000, replace=False)
        vs, us = vs[sel], us[sel]
    P = backproject(z[vs, us], intr, us.astype(np.float32), vs.astype(np.float32))
    return fit_plane(P, rng)


def largest_filled(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return np.zeros_like(mask)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = np.where(lab == k, 255, 0).astype(np.uint8)
    # 안쪽 구멍 메우기. 1픽셀 검은 테두리를 두르고 (0,0)에서 채워야 가장자리와 이어진 배경이 모두 배경으로 남는다.
    # (테두리 없이 한 모서리에서만 채우면, 물체가 박스 네 변에 닿을 때 나머지 모서리 배경을 "구멍"으로 보고 물체로 채운다)
    pad = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = cv2.bitwise_not(pad)
    cv2.floodFill(ff, np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8), (0, 0), 0)
    return cv2.bitwise_or(pad, ff)[1:-1, 1:-1]


def cut_materials(frames, fr_list, args, rng, log):
    """train 프레임의 라벨 박스마다 물체 조각을 만든다. (쓸 재료 목록, 재료 표 줄)"""
    mats, rows, metas, planes = [], [], {}, {}
    top_gap_max = getattr(args, "top_gap_max", 0.10)
    excl = getattr(args, "mat_exclude_set", None) or set()  # 눈 확인에서 이름으로 뺀 재료 (실제 프레임·바탕으로는 그대로 씀)
    for fr in fr_list:
        s = fr["session"]
        if s not in metas:
            metas[s] = load_meta(frames, s)
        meta = metas[s]
        img = imread(fr["image"])
        H, W = img.shape[:2]
        labs = read_labels(fr["label"])
        boxes = [yolo_to_px(lb, W, H) for lb in labs]
        persons = read_persons(frames, s, fr["stem"], W, H)
        po = ["?" if persons is None else int(any(boxes_touch(b[1:], p) for p in persons)) for b in boxes]
        base = {"session": s, "image": os.path.basename(fr["image"])}
        if fr["depth"] is None or meta is None:
            for i, b in enumerate(boxes):
                rows.append({**base, "box": i, "cls": b[0], "use": 0, "person_overlap": po[i], "why": "깊이 또는 meta.json 없음"})
            continue
        z = depth_mm(fr["depth"], meta)
        intr = meta["color_intrinsics"]
        pl = frame_plane(z, intr, boxes, rng, persons=persons)
        if pl is None or pl[2] < 0.5:
            for i, b in enumerate(boxes):
                rows.append({**base, "box": i, "cls": b[0], "use": 0, "person_overlap": po[i], "why": "작업대 평면을 못 찾음"})
            continue
        planes[(s, fr["stem"])] = pl  # 사람과 겹친 프레임도 바탕으로는 쓴다
        h = height_map(z, intr, pl)
        above = np.nan_to_num(h, nan=0.0) >= args.plane_mm
        for i, (c, x1, y1, x2, y2) in enumerate(boxes):
            r = {**base, "box": i, "cls": c, "use": 0, "person_overlap": po[i]}
            X1, Y1, X2, Y2 = int_box(x1, y1, x2, y2, W, H)
            bw, bh = X2 - X1, Y2 - Y1
            if bw < 12 or bh < 12:
                rows.append({**r, "why": "박스가 너무 작음"})
                continue
            if X1 <= 2 or Y1 <= 2 or X2 >= W - 2 or Y2 >= H - 2:
                rows.append({**r, "why": "화면 끝에 닿음 (잘린 물체)"})
                continue
            if po[i] == 1:
                rows.append({**r, "why": "사람·손 박스와 겹침"})
                continue
            if po[i] == "?":  # 겹쳤는지 모르면 안 쓴다 (손가락이 섞인 재료가 복제되는 것을 막음)
                rows.append({**r, "why": "persons 파일 없음"})
                continue
            g = max(6, int(0.08 * max(bw, bh)))  # 바깥 띠: 손·팔이 박스 밖으로 이어지면 여기에 높은 점이 있다
            ring = np.zeros((H, W), bool)
            ring[max(0, Y1 - g):min(H, Y2 + g), max(0, X1 - g):min(W, X2 + g)] = True
            ring[Y1:Y2, X1:X2] = False
            for j, (_, a1, b1, a2, b2) in enumerate(boxes):  # 옆 물체 박스는 띠에서 뺀다
                if j != i:
                    ring[max(0, int(b1)):int(b2) + 1, max(0, int(a1)):int(a2) + 1] = False
            valid_ring = ring & (z > 0)
            ring_above = float((above & valid_ring).sum()) / max(1, int(valid_ring.sum()))
            if ring_above > args.ring_max:
                rows.append({**r, "why": f"박스 밖으로 높은 것이 이어짐 {100 * ring_above:.0f}% (손·팔)", "ring_above": round(ring_above, 3)})
                continue
            m = box_mask(above, X1, Y1, X2, Y2)
            fill = float((m > 0).mean())
            if fill < args.min_fill:
                rows.append({**r, "why": f"마스크가 박스의 {100 * fill:.0f}%뿐", "fill": round(fill, 3)})
                continue
            ys, xs = np.nonzero(m)
            mx1, my1, mx2, my2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            top_gap = float(my1) / bh  # 마스크 위 끝이 라벨 위변보다 얼마나 아래인지 (박스 높이 대비)
            frag = mask_fragment(m)  # 몸통에 가늘게 붙은 조각 (흰 테두리 옆 깊이 튐 등) 픽셀 수
            extra = {"top_gap": round(top_gap, 3), "frag_px": frag, "frag_pct": round(100.0 * frag / max(1, int((m > 0).sum())), 1)}
            if top_gap_max > 0 and top_gap > top_gap_max:
                rows.append({**r, "why": f"마스크 위 끝이 박스 위변보다 낮음 {100 * top_gap:.0f}% (위가 잘린 재료)", "fill": round(fill, 3), **extra})
                continue
            if fr["stem"] in excl:
                rows.append({**r, "why": "눈 확인에서 뺌 (--mat-exclude)", "fill": round(fill, 3), "ring_above": round(ring_above, 3), **extra})
                continue
            m = m[my1:my2, mx1:mx2]
            patch = img[Y1 + my1:Y1 + my2, X1 + mx1:X1 + mx2].copy()
            zb = z[Y1 + my1:Y1 + my2, X1 + mx1:X1 + mx2][-max(2, (my2 - my1) // 10):]  # 아래쪽 10% 줄 = 작업대에 닿는 쪽
            zb = float(np.median(zb[zb > 0])) if (zb > 0).any() else float(np.median(z[z > 0]))
            top = top_offset(m, X1 + mx1, Y1 + my1, z, intr, pl)
            az = pixel_az(X1 + (mx1 + mx2) / 2, intr)  # 재료 자리 방위각 atan(X/Z): 아래 가운데 열로 정해짐
            mats.append({"cls": c, "patch": patch, "mask": m, "z_bottom": zb, "top": top, "az": az,
                         "x0": int(X1 + mx1), "y0": int(Y1 + my1), "session": s, "image": base["image"], "stem": fr["stem"]})
            rows.append({**r, "use": 1, "why": "", "fill": round(fill, 3), "ring_above": round(ring_above, 3),
                         "w": int(mx2 - mx1), "h": int(my2 - my1), "z_bottom": round(zb, 1), "az_deg": round(az, 1),
                         "top_mm": "" if top is None else "/".join(f"{v:.0f}" for v in top[0]), **extra})
    return mats, rows, planes, metas


def read_exclude(path):
    """--mat-exclude 파일: 한 줄에 프레임 이름 하나 (확장자는 떼고 읽음, 빈 줄과 #으로 시작하는 줄은 건너뜀)."""
    out = set()
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.add(os.path.splitext(os.path.basename(s))[0])
    return out


def mask_fragment(m, k=21):
    """물체 마스크에서 몸통(지름 k픽셀로 열어 남는 가장 큰 덩어리를 같은 크기로 되불린 것) 밖에 남는 픽셀 수.
    흰 테두리 옆에서 깊이가 튀어 물체에 가늘게 이어 붙은 배경 조각의 크기를 본다 (기록만, 재료를 빼지는 않음)."""
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    pad = cv2.copyMakeBorder(m, k, k, k, k, cv2.BORDER_CONSTANT, value=0)
    core = largest_filled(cv2.morphologyEx(pad, cv2.MORPH_OPEN, ker))
    if not core.any():
        return 0  # 몸통이 k보다 가는 물체: 조각을 가릴 수 없음
    body = cv2.dilate(core, ker) & pad
    return int(((pad > 0) & (body == 0)).sum())


# ---------- 세로 원근: 물체 위 끝을 3D로 옮겨 다시 비춘다 ----------
def table_axes(plane):
    """작업대 좌표축 (옆, 앞 = 카메라에서 멀어지는 쪽, 위 = 평면 법선)."""
    n = np.asarray(plane[0], np.float64)
    f = np.array([0.0, 0.0, 1.0]) - n[2] * n
    f /= np.linalg.norm(f)
    return np.cross(n, f), f, n


def ray_plane(u, v, intr, plane):
    d = np.array([(u - intr["ppx"]) / intr["fx"], (v - intr["ppy"]) / intr["fy"], 1.0])
    return -float(plane[1]) / float(np.asarray(plane[0]) @ d) * d


def project_v(P, intr):
    return intr["fy"] * P[1] / P[2] + intr["ppy"]


def pixel_az(u, intr):
    """화면 열 u에 보이는 점의 방위각 atan(X/Z) (도). 카메라 좌표에서 X/Z = (u - ppx) / fx라 열로만 정해진다."""
    return float(np.degrees(np.arctan((np.asarray(u, np.float64) - intr["ppx"]) / intr["fx"])))


def top_offset(m, ox, oy, z, intr, plane):
    """재료의 위 끝 = 마스크 맨 위 3줄 깊이 점의 3D 중앙값, 아래 끝 = 마스크 아래 가장자리 가운데에서 작업대와 만나는 점.
    (위 - 아래를 작업대 좌표로 (옆, 앞, 높이) mm, 그 자리에서 비춘 세로 픽셀) 또는 None (위쪽 깊이 없음)."""
    ys, xs = np.nonzero(m)
    sel = ys < ys.min() + 3
    tu, tv = xs[sel] + ox, ys[sel] + oy
    tz = z[tv, tu]
    ok = tz > 0
    if ok.sum() < 3:
        return None
    T = np.median(backproject(tz[ok], intr, tu[ok].astype(np.float64), tv[ok].astype(np.float64)), axis=0)
    vb = oy + m.shape[0]
    B = ray_plane(ox + m.shape[1] / 2, vb, intr, plane)
    h_px = vb - project_v(T, intr)
    if h_px <= 0:
        return None
    ax = table_axes(plane)
    D = T - B
    return tuple(float(D @ a) for a in ax), float(h_px)


def vertical_scale(mat, ub, vb, intr, plane):
    """붙일 자리 (ub, vb)에 같은 물체를 놓았을 때 세로 픽셀 / 재료 자리의 세로 픽셀. 못 구하면 None."""
    if mat["top"] is None:
        return None
    (ds, df, dn), h_old = mat["top"]
    Bn = ray_plane(ub, vb, intr, plane)
    s_, f_, n_ = table_axes(plane)
    Tn = Bn + ds * s_ + df * f_ + dn * n_
    if Tn[2] <= 1:
        return None
    h_new = vb - project_v(Tn, intr)
    return h_new / h_old if h_new > 0 else None


def free_table(z, intr, plane, boxes_px, plane_mm, margin=10, persons=None, paste_z=None, erode_px=0):
    """붙일 수 있는 자리: 깊이 있음, 작업대 평면 위(높이 ±plane_mm 안), 선택 깊이 범위·안쪽 침식, 기존 박스(+여유)·사람 박스 밖."""
    h = height_map(z, intr, plane)
    ok = np.abs(np.nan_to_num(h, nan=1e9)) < plane_mm
    if paste_z is not None:
        ok &= (z >= paste_z[0]) & (z <= paste_z[1])
    if erode_px > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        ok = cv2.erode(ok.astype(np.uint8) * 255, ker) > 0
    H, W = z.shape
    for _, x1, y1, x2, y2 in boxes_px:
        ok[max(0, int(y1) - margin):min(H, int(y2) + margin), max(0, int(x1) - margin):min(W, int(x2) + margin)] = False
    for x1, y1, x2, y2 in (persons or []):
        ok[max(0, int(y1) - 5):min(H, int(y2) + 5), max(0, int(x1) - 5):min(W, int(x2) + 5)] = False
    return ok


def paste_depth(z, v, u, r=2):
    """붙일 자리 깊이 = (v, u) 둘레 5x5 안 깊이 있는 점의 중앙값 (반사로 튀는 한 점에 덜 흔들림)."""
    win = z[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
    win = win[win > 0]
    return float(np.median(win)) if win.size else float(z[v, u])


def overlaps(b, others, margin=5):
    x1, y1, x2, y2 = b
    return any(not (x2 + margin <= o[0] or o[2] + margin <= x1 or y2 + margin <= o[1] or o[3] + margin <= y1) for o in others)


def paste(base, mat, ub, vb, s, sy=None):
    """mat를 가로 s배·세로 sy배(없으면 s)로 줄이거나 키워 아래 가운데가 (ub, vb)에 오게 붙인다. (새 그림, 붙인 픽셀 박스) 또는 None."""
    H, W = base.shape[:2]
    h, w = mat["mask"].shape
    nw, nh = max(4, int(round(w * s))), max(4, int(round(h * (s if sy is None else sy))))
    x1, y1 = int(round(ub - nw / 2)), int(round(vb - nh))
    if x1 < 1 or y1 < 1 or x1 + nw > W - 1 or y1 + nh > H - 1:
        return None
    p = cv2.resize(mat["patch"], (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    a = cv2.resize(mat["mask"], (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    a = cv2.GaussianBlur(a, (3, 3), 0)[..., None]  # 가장자리 1~2픽셀만 부드럽게
    out = base.copy()
    roi = out[y1:y1 + nh, x1:x1 + nw].astype(np.float32)
    out[y1:y1 + nh, x1:x1 + nw] = (roi * (1 - a) + p * a).clip(0, 255).astype(np.uint8)
    ys, xs = np.nonzero(a[..., 0] > 0.5)
    if len(xs) == 0:
        return None
    return out, (x1 + xs.min(), y1 + ys.min(), x1 + xs.max() + 1, y1 + ys.max() + 1)


def run_b3(frames, out, train_frames, ratio, names, args, log):
    rng = np.random.default_rng(args.seed + 1)
    ex_p = getattr(args, "mat_exclude", None)
    excl = read_exclude(ex_p) if ex_p else set()
    args.mat_exclude_set = excl
    mats, mrows, planes, metas = cut_materials(frames, train_frames, args, rng, log)
    write_csv(os.path.join(out, "materials.csv"), mrows)
    by_cls = {}
    for m in mats:
        by_cls.setdefault(m["cls"], []).append(m)
    n_target = int(round(ratio * len(train_frames)))
    log(f"B3 재료: 박스 {len(mrows)}개 중 {len(mats)}개 씀 (클래스별 {dict(sorted((c, len(v)) for c, v in by_cls.items()))}), 버린 까닭 "
        + str(count_by(re.sub(r"\s*[\d.%(].*$", "", r["why"]) for r in mrows if not r["use"])))
    by_ses = {}
    for m in mats:
        k = f"{names[m['cls']] if 0 <= m['cls'] < len(names) else m['cls']}@{m['session']}"
        by_ses[k] = by_ses.get(k, 0) + 1
    log(f"B3 재료 (물체@세션별): {dict(sorted(by_ses.items()))}")
    top_gap_max = getattr(args, "top_gap_max", 0.10)
    gap_cls = {}
    for r in mrows:
        if r["why"].startswith("마스크 위 끝이 박스 위변보다 낮음"):
            k = names[r["cls"]] if 0 <= r["cls"] < len(names) else r["cls"]
            gap_cls[k] = gap_cls.get(k, 0) + 1
    log(f"B3 위 틈 검사 (--top-gap-max {top_gap_max}): 위가 잘려 뺀 재료 {sum(gap_cls.values())}개, 물체별 {dict(sorted(gap_cls.items()))}"
        if top_gap_max > 0 else "B3 위 틈 검사: 끔")
    if ex_p:
        ex_cls, ex_other = {}, set()
        for r in mrows:
            st = os.path.splitext(r["image"])[0]
            if r["why"].startswith("눈 확인에서 뺌"):
                k = names[r["cls"]] if 0 <= r["cls"] < len(names) else r["cls"]
                ex_cls[k] = ex_cls.get(k, 0) + 1
            elif st in excl:
                ex_other.add(st)
        missing = excl - {fr["stem"] for fr in train_frames}
        log(f"B3 이름으로 뺀 재료 (--mat-exclude {os.path.basename(ex_p)} sha1 {hashlib.sha1(open(ex_p, 'rb').read()).hexdigest()[:10]}): "
            f"목록 {len(excl)}개 중 재료에서 뺀 것 {sum(ex_cls.values())}개 (물체별 {dict(sorted(ex_cls.items()))}), "
            f"다른 까닭으로 이미 빠진 것 {len(ex_other)}개, train에 없는 이름 {len(missing)}개")
    no_plane = len({(r["session"], r["image"]) for r in mrows if r["why"] == "작업대 평면을 못 찾음"})
    log(f"B3 평면 못 찾음 {no_plane}장 / 재료 후보 프레임 {len({(r['session'], r['image']) for r in mrows})}장 "
        f"(안쪽 비율 < 0.5. 재료·바탕에서 빠질 뿐 멈추지 않음. RANSAC 난수에 따라 경계 프레임이 드나든다)")
    n_po = sum(1 for r in mrows if r["person_overlap"] == 1)
    n_unk = sum(1 for r in mrows if r["person_overlap"] == "?")
    log(f"B3 사람·손 박스와 겹친 재료 박스 {n_po}/{len(mrows)}개 ({100 * n_po / max(1, len(mrows)):.1f}%, 재료에서 뺌), "
        f"persons 파일이 없어 겹침을 모르는 박스 {n_unk}개 (재료에서 뺌)")
    if n_target == 0:
        log("B3: --synth 0이라 합성 안 함")
        return []
    if not mats:
        raise GuardError(f"B3: --synth {ratio}(목표 {n_target}장)이지만 쓸 재료가 0개입니다 (materials.csv를 확인하세요)")
    bases = [fr for fr in train_frames if (fr["session"], fr["stem"]) in planes]
    for d in ("images", "labels", "preview"):
        os.makedirs(os.path.join(out, "synth", d), exist_ok=True)
    rows, tries, made, az_skip = [], 0, 0, 0
    classes = sorted(by_cls)
    lo, hi = args.scale_clip
    paste_z = getattr(args, "paste_z", None)
    erode_px = getattr(args, "table_erode", 0)
    while made < n_target and tries < n_target * 20:
        tries += 1
        fr = bases[int(rng.integers(len(bases)))]
        img = imread(fr["image"])
        H, W = img.shape[:2]
        labs = read_labels(fr["label"])
        boxes = [yolo_to_px(lb, W, H) for lb in labs]
        persons = read_persons(frames, fr["session"], fr["stem"], W, H) or []
        meta = metas[fr["session"]]
        z = depth_mm(fr["depth"], meta)
        intr = meta["color_intrinsics"]
        free = free_table(z, intr, planes[(fr["session"], fr["stem"])], boxes, args.plane_mm,
                          persons=persons, paste_z=paste_z, erode_px=erode_px)
        fv, fu = np.nonzero(free)
        if len(fu) < 100:
            continue
        taken = [b[1:] for b in boxes] + list(persons)
        new_labs, info, n_clip, az_diffs = list(labs), [], 0, []
        free_az = np.degrees(np.arctan((fu - intr["ppx"]) / intr["fx"]))  # 빈 자리마다 방위각 atan(X/Z)
        n_paste = int(rng.integers(args.paste[0], args.paste[1] + 1))
        for _ in range(n_paste):
            mat, idx = None, None
            for _ in range(5):  # 방위각이 맞는 자리가 없으면 다른 재료를 고른다
                c = classes[int(rng.integers(len(classes)))]  # 클래스를 먼저 고름 (상자·마우스 재료가 적어도 고르게)
                cands = [m for m in by_cls[c] if not (m["session"] == fr["session"] and m["stem"] == fr["stem"])]
                if not cands:
                    continue
                cand = cands[int(rng.integers(len(cands)))]
                idx = np.arange(len(fu))
                if args.az_max > 0 and (names[c] if 0 <= c < len(names) else "") in args.az_classes:
                    idx = np.nonzero(np.abs(free_az - cand["az"]) <= args.az_max)[0]
                    if len(idx) == 0:
                        az_skip += 1
                        continue
                mat = cand
                break
            if mat is None:
                continue
            for _ in range(30):
                j = int(idx[int(rng.integers(len(idx)))])
                ub, vb = float(fu[j]), float(fv[j])
                px = py = 1.0
                if args.persp:  # 가로 = 깊이 비, 세로 = 위 끝을 3D로 옮겨 다시 비춘 높이 비 (가까울수록 위에서 내려다봐 세로가 덜 커짐)
                    px = mat["z_bottom"] / paste_depth(z, int(vb), int(ub))
                    py = vertical_scale(mat, ub, vb, intr, planes[(fr["session"], fr["stem"])]) or px
                sr = float(rng.uniform(*args.scale))
                sx, sy = min(max(px * sr, lo), hi), min(max(py * sr, lo), hi)  # 최종 배율 자르기 (먼 재료를 아주 가까이 붙이는 등)
                res = paste(img, mat, ub, vb, sx, sy)
                if res is None or overlaps(res[1], taken):
                    continue
                img, b = res
                taken.append(b)
                new_labs.append(px_to_yolo(c, *b, W, H))
                clipped = sx != px * sr or sy != py * sr
                n_clip += clipped
                daz = pixel_az(ub, intr) - mat["az"]
                az_diffs.append(daz)
                info.append(f"{c}@{mat['session']}/{mat['image']} s={sr:.2f} 원근={px:.2f}x{py:.2f} 최종={sx:.2f}x{sy:.2f}"
                            f"{'(잘림)' if clipped else ''} 방위차={daz:+.1f}° 박스={','.join(str(int(v)) for v in b)}")
                break
        if not info:
            continue
        made += 1
        name = f"s{made:05d}_{out_stem(fr)}"
        imwrite(os.path.join(out, "synth", "images", name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        write_labels(os.path.join(out, "synth", "labels", name + ".txt"), new_labs)
        rows.append({"image": f"synth/images/{name}.jpg", "base_session": fr["session"], "base_image": os.path.basename(fr["image"]),
                     "base_boxes": len(labs), "pasted": len(info), "clipped": n_clip,
                     "az_diff_deg": "/".join(f"{v:+.1f}" for v in az_diffs), "pastes": " | ".join(info)})
        if made <= args.preview:
            pv = img.copy()
            for k, lb in enumerate(new_labs):
                _, x1, y1, x2, y2 = yolo_to_px(lb, W, H)
                cv2.rectangle(pv, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0) if k < len(labs) else (0, 0, 255), 2)
            imwrite(os.path.join(out, "synth", "preview", name + ".jpg"), pv)
    if made == 0:
        raise GuardError(f"B3: --synth {ratio}(목표 {n_target}장)이지만 합성한 장이 0장입니다 (시도 {tries}번)")
    write_csv(os.path.join(out, "synth_sources.csv"), rows)
    n_p = sum(r["pasted"] for r in rows)
    log(f"B3 합성: 목표 {n_target}장 (실제 train {len(train_frames)} x {ratio}), 만든 것 {made}장, 시도 {tries}번, "
        f"붙인 물체 {n_p}개, 최종 배율을 {lo}~{hi}로 자른 것 {sum(r['clipped'] for r in rows)}개")
    log(f"B3 방위각: {'·'.join(args.az_classes)} 클래스는 재료 자리 ±{args.az_max}° 안에만 붙임, 맞는 자리가 없어 다른 재료로 바꾼 것 {az_skip}번"
        if args.az_max > 0 and args.az_classes else "B3 방위각: 제한 끔")
    if paste_z is not None or erode_px > 0:
        log(f"B3 바탕 자리 제한: 깊이 {f'{paste_z[0]:.0f}~{paste_z[1]:.0f}mm' if paste_z is not None else '없음'}, 테두리 침식 {erode_px}px")
    return rows


# ---------- 공통 ----------
def count_by(it):
    d = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return d


def write_csv(path, rows):
    if not rows:
        open(path, "w", encoding="utf-8").close()
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # 엑셀에서 한글이 안 깨지게 BOM
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def write_yaml(frames, out, train, val, names, bags, log):
    def lst(items):
        return "\n".join(f"  - {json.dumps(os.path.abspath(p).replace(os.sep, '/'), ensure_ascii=False)}" for p in items)

    def bag_line(s):
        return f"#   {s}: " + "; ".join(f"{os.path.basename(str(b.get('path', '')).replace(chr(92), '/'))} sha1 {str(b.get('sha1', ''))[:10]} "
                                       f"녹화 {b.get('recorded_at', '')}" for b in bags[s])
    real = [os.path.join(frames, s, "images") for s in train]
    vals = [os.path.join(frames, s, "images") for s in val]
    aug, syn = os.path.join(out, "aug", "images"), os.path.join(out, "synth", "images")
    steps = {"B1": real}
    if os.path.isdir(aug):
        steps["B2"] = real + [aug]
        if os.path.isdir(syn):
            steps["B3"] = real + [aug, syn]
    head = "# 세션별 원본 녹화 (train과 val이 같은 녹화가 아님을 확인함):\n" + "\n".join(bag_line(s) for s in train + val) + "\n"
    for st, tr in steps.items():
        with open(os.path.join(out, f"data_{st}.yaml"), "w", encoding="utf-8") as f:
            f.write(f"# 사다리 {st} 학습 목록 (augment_frames.py). val은 val_ 실제 프레임만\n" + head)
            f.write(f"train:\n{lst(tr)}\nval:\n{lst(vals)}\nnames:\n")
            f.write("".join(f"  {i}: {json.dumps(n, ensure_ascii=False)}\n" for i, n in enumerate(names)))
    log(f"yaml: {', '.join('data_' + s + '.yaml' for s in steps)} (train 실제 세션 {len(train)}개, val 세션 {len(val)}개)"
        + ("" if len(steps) == 3 else " — aug·synth 폴더가 없는 단계는 안 씀"))


def run(args, frames, out, log):
    log(f"python {sys.version.split()[0]}, numpy {np.__version__}, cv2 {cv2.__version__} ({os.path.dirname(cv2.__file__)})")
    train, val, other = list_sessions(frames)
    names_p = os.path.join(frames, "classes.txt")
    names = [l.strip() for l in open(names_p, encoding="utf-8") if l.strip()] if os.path.exists(names_p) else []
    log(f"입력 {frames}: train 세션 {train}, val 세션 {val} (증강·합성 안 함), 건너뛴 세션 {other}")
    bags = check_sources(frames, train, val)
    log(f"원본 녹화 검사: train {len(train)}개·val {len(val)}개 세션의 source_bags가 겹치지 않음")
    if args.clean:
        clean_out(out, log)
    elif args.aug > 0 or args.synth > 0:
        busy = [p + "/" for p in ("aug", "synth") if has_files(os.path.join(out, p))]
        if busy:
            raise GuardError(f"--out에 예전 결과가 있습니다 ({', '.join(busy)}). 다른 --out을 쓰거나 --clean으로 지우고 다시 만드세요")
    train_frames = [fr for s in train for fr in list_frames(frames, s)]
    log(f"실제 train 프레임 {len(train_frames)}장 (깊이 있는 것 {sum(1 for f in train_frames if f['depth'])}장), seed {args.seed}")
    aug_rows = run_b2(frames, out, train_frames, args.aug, names, args, log) if args.aug > 0 else []
    syn_rows = run_b3(frames, out, train_frames, args.synth, names, args, log) if args.synth > 0 else []
    bad = [r for r in aug_rows if not r["src_session"].startswith("train_")] + \
          [r for r in syn_rows if not r["base_session"].startswith("train_") or "@val_" in r["pastes"]]
    if bad:
        raise GuardError(f"val 보호 위반 {len(bad)}줄 (버그)")
    problems = verify_outputs(out, train)
    if problems:
        raise GuardError("출력 폴더 검사: " + " / ".join(problems))
    log("출력 폴더 검사: aug·synth 파일 전체가 출처 csv와 1:1, 출처 세션은 모두 지금 train 세션")
    if args.yaml:
        write_yaml(frames, out, train, val, names, bags, log)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="프레임 뽑기 결과 폴더 (세션 폴더들 + classes.txt)")
    ap.add_argument("--out", required=True, help="늘린 이미지를 둘 폴더 (frames 자체나 그 안의 세션 폴더가 아니어야 함)")
    ap.add_argument("--clean", action="store_true", help="--out의 예전 결과(aug/, synth/, csv, yaml, summary)를 지우고 다시 만듦")
    ap.add_argument("--aug", type=int, default=0, help="B2: 실제 train 1장마다 변형 몇 장 (0 = 끔, 사다리 B2는 2)")
    ap.add_argument("--rot-box", choices=("auto", "ellipse", "corners"), default="auto",
                    help="회전 뒤 박스: auto = 깊이 마스크를 같이 돌림, 마스크가 없으면 mouse는 ellipse·나머지는 corners")
    ap.add_argument("--mask-span", type=float, default=0.8, help="회전 박스용 마스크가 박스 가로·세로의 이 비율보다 짧으면 마스크를 안 씀")
    ap.add_argument("--synth", type=float, default=0.0, help="B3: 실제 train 장수의 몇 배를 합성 (0 = 끔, 사다리 B3는 2.0)")
    ap.add_argument("--paste", type=int, nargs=2, default=(1, 2), help="합성 1장에 붙일 물체 수 범위")
    ap.add_argument("--scale", type=float, nargs=2, default=(0.8, 1.2), help="붙일 때 무작위 크기 배율")
    ap.add_argument("--scale-clip", type=float, nargs=2, default=(0.5, 1.6), help="최종 배율(원근 x 무작위)을 이 범위로 자름")
    ap.add_argument("--no-persp", dest="persp", action="store_false", help="원근(깊이 비) 크기 맞춤 끄기")
    ap.add_argument("--az-max", type=float, default=10.0,
                    help="--az-classes의 클래스는 재료 자리와 방위각 atan(X/Z) 차이가 이 각도(도) 안인 자리에만 붙임 (0 = 끔)")
    ap.add_argument("--az-classes", nargs="*", default=list(AZ_CLASSES),
                    help="방위각 제한을 거는 클래스 이름 (기본 box. 예: --az-classes box tumbler)")
    ap.add_argument("--plane-mm", type=float, default=5.0, help="작업대 평면보다 이만큼 높은 점만 물체")
    ap.add_argument("--ring-max", type=float, default=0.08, help="박스 바깥 띠의 높은 점 비율이 이보다 크면 재료에서 뺌 (손·팔)")
    ap.add_argument("--min-fill", type=float, default=0.25, help="마스크가 박스의 이 비율보다 작으면 재료에서 뺌")
    ap.add_argument("--top-gap-max", type=float, default=0.10,
                    help="재료 마스크 위 끝이 라벨 박스 위변보다 박스 높이의 이 비율 넘게 아래면 재료에서 뺌 (위가 잘린 재료. 0 = 끔)")
    ap.add_argument("--mat-exclude", default=None, metavar="FILE",
                    help="B3 재료로 쓰지 않을 프레임 이름 목록 (한 줄에 하나. 눈 확인에서 뺀 재료. 실제 프레임·바탕으로는 그대로 씀)")
    ap.add_argument("--paste-z", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="B3 바탕에서 붙일 수 있는 작업대 깊이 범위 mm (예: 410 690, 기본 없음)")
    ap.add_argument("--table-erode", type=int, default=0,
                    help="B3 바탕 빈 작업대 마스크를 안쪽으로 줄이는 반지름 px (책상 끝 너머 붙임 막기, 기본 0)")
    ap.add_argument("--preview", type=int, default=20, help="합성 미리 보기 장수 (박스 표시)")
    ap.add_argument("--yaml", action="store_true", help="data_B1·B2·B3.yaml 쓰기")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    frames, out = os.path.abspath(args.frames), os.path.abspath(args.out)
    if out == frames or (out.startswith(frames + os.sep) and os.path.relpath(out, frames).split(os.sep)[0].lower().startswith(("train", "val"))):
        sys.exit("--out이 --frames 자체이거나 세션 폴더 안입니다. 다른 곳을 고르세요")
    os.makedirs(out, exist_ok=True)
    lines = []

    def log(s):
        print(s)
        lines.append(s)

    try:
        run(args, frames, out, log)
    except GuardError as e:
        sys.exit(f"멈춤: {e}")
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(" ".join(sys.argv) + "\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

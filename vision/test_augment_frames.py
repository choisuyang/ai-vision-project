"""augment_frames.py 시험 (PC, 가짜 장면 — 실제 프레임은 12-07 프레임 뽑기 3-b 뒤에).

  python test_augment_frames.py

가짜 장면: 카메라가 작업대 위 530mm에서 50° 내려다봄 (fx=fy=600, 640x480). 물체는 박스 모양 영역을 높이 150/60/35mm로 띄운 판,
깊이는 광선과 평면의 교점으로 만든다 (정렬 깊이 uint16 mm). 임시 폴더 이름에 한글을 넣어 Windows 한글 경로도 같이 본다.
원근 시험(11)만 실제 3D 상자(60x60x120mm)를 광선으로 그려 깊이마다 보이는 크기가 다르게 한다.
수정 1회차(검증·비평 P1)에서 더한 시험: 2(대소문자 세션, 예외), 3(네모 15° IoU), 4(사람 겹침 재료), 7(회전 IoU), 11~14.
수정 2회차(개발총괄 P1)에서 더한 시험: 15·16(물체가 박스 네 변에 닿을 때 마스크 — 타원·기울어진 상자·원기둥, 예전 함수와 나란히),
17(상자 방위각 ±10°), 18(persons 없는 재료), 19(두 세션의 같은 프레임 이름), 20(source_bags 빈 항목), 21(밝기 범위), 22(평면 못 찾음).
"""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import augment_frames as af  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):  # Windows 기본 콘솔(cp949)에서 '—' 같은 글자를 찍다 멈추지 않게 (검증 P3-2)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

INTR = {"fx": 600.0, "fy": 600.0, "ppx": 320.0, "ppy": 240.0}
TILT, CAM_H = np.deg2rad(50), 530.0
N_UP = np.array([0.0, -np.cos(TILT), -np.sin(TILT)])
X_T = np.array([1.0, 0.0, 0.0])                       # 작업대 좌표: 옆
Y_T = np.cross(N_UP, X_T)                             # 작업대 좌표: 앞 (카메라에서 멀어지는 쪽)
COLORS = {0: (60, 170, 40), 1: (200, 80, 30), 2: (40, 40, 160)}
H_OBJ = {0: 150.0, 1: 60.0, 2: 35.0}
SIZE = {0: (70, 120), 1: (60, 50), 2: (50, 35)}
NAMES = ["tumbler", "box", "mouse"]
_v, _u = np.mgrid[0:480, 0:640].astype(np.float64)
RAYS = np.stack([(_u - 320) / 600, (_v - 240) / 600, np.ones_like(_u)], -1)
NR = RAYS @ N_UP
ARGS = types.SimpleNamespace(plane_mm=5.0, min_fill=0.25, mask_span=0.8, rot_box="auto", ring_max=0.08)

results = []
_bag_time = {}


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))


def z_at(h):
    return (h - CAM_H) / NR


def bag_entry(bag):
    if bag not in _bag_time:
        _bag_time[bag] = f"2026-12-07T{10 + len(_bag_time) // 6:02d}:{(len(_bag_time) % 6) * 10:02d}:00"
    return {"path": f"/home/user/vision/bags/{bag}.db3", "sha1": hashlib.sha1(bag.encode()).hexdigest(), "recorded_at": _bag_time[bag]}


def write_meta(root, name, bags):
    with open(os.path.join(root, name, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"color_intrinsics": INTR, "depth_scale": 0.001, "source_bags": [bag_entry(b) for b in bags]}, f)


def make_frame(rng, cls, box, hand=False):
    x1, y1, x2, y2 = box
    img = (np.array([150, 150, 140], np.float32) + rng.normal(0, 6, (480, 640, 3))).clip(0, 255).astype(np.uint8)
    z = z_at(0.0)
    z[y1:y2, x1:x2] = z_at(H_OBJ[cls])[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = (np.array(COLORS[cls], np.float32) + rng.normal(0, 6, (y2 - y1, x2 - x1, 3))).clip(0, 255).astype(np.uint8)
    if hand:  # 박스 오른쪽에서 들어오는 팔 (높이 80mm, 박스 안 15px까지)
        cy = (y1 + y2) // 2
        z[cy - 12:cy + 12, x2 - 15:min(640, x2 + 120)] = z_at(80.0)[cy - 12:cy + 12, x2 - 15:min(640, x2 + 120)]
        img[cy - 12:cy + 12, x2 - 15:min(640, x2 + 120)] = (190, 170, 230)
    return img, np.round(z).astype(np.uint16)


def write_session(root, name, cls, n, rng, special=None, persons=None, stem_fmt="{name}_f{i:05d}"):
    """persons: {프레임 번호: [(x1,y1,x2,y2) px 또는 "overlap"]} — 주면 모든 프레임에 persons 파일 (없는 번호는 빈 파일)."""
    special = special or {}
    for d in ("images", "labels", "depth") + (("persons",) if persons is not None else ()):
        os.makedirs(os.path.join(root, name, d), exist_ok=True)
    write_meta(root, name, [name])
    boxes = {}
    for i in range(n):
        w, h = SIZE[cls]
        if special.get(i) == "border":
            x1, y1 = 0, int(rng.integers(150, 300))
        else:
            x1, y1 = int(rng.integers(120, 460 - w)), int(rng.integers(120, 400 - h))
        box = (x1, y1, x1 + w, y1 + h)
        img, dep = make_frame(rng, cls, box, hand=special.get(i) == "hand")
        stem = stem_fmt.format(name=name, i=i)
        af.imwrite(os.path.join(root, name, "images", stem + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        af.imwrite(os.path.join(root, name, "depth", stem + ".png"), dep)
        af.write_labels(os.path.join(root, name, "labels", stem + ".txt"), [af.px_to_yolo(cls, *box, 640, 480)])
        if persons is not None:
            with open(os.path.join(root, name, "persons", stem + ".txt"), "w", encoding="utf-8") as f:
                for pb in persons.get(i, []):
                    if pb == "overlap":  # 박스 오른쪽 위를 덮는 사람 박스
                        pb = (box[2] - 10, 0, 640, box[1] + 10)
                    f.write("{:.6f} {:.6f} {:.6f} {:.6f} 0.80\n".format(*af.px_to_yolo(0, *pb, 640, 480)[1:]))
        boxes[stem] = (cls, box)
    return boxes


def tree_hash(d):
    h = hashlib.sha1()
    for base, _, files in sorted(os.walk(d)):
        for f in sorted(files):
            p = os.path.join(base, f)
            h.update(os.path.relpath(p, d).encode())
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


def read_csv(p):
    return af.read_csv(p)


def run(frames, out, *extra):
    cmd = [sys.executable, os.path.join(HERE, "augment_frames.py"), "--frames", frames, "--out", out, *extra]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def color_mask(img, cls, tol=60):
    return np.linalg.norm(img.astype(np.float32) - np.array(COLORS[int(cls)], np.float32), axis=2) < tol


def mask_bbox(m):
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else None


def truth_rotated(img, cls, ang):
    """정답: 물체 색 픽셀을 그림과 같이 돌린 뒤의 박스 (코드의 박스 계산과 따로)."""
    m = color_mask(img, cls).astype(np.uint8) * 255
    M = cv2.getRotationMatrix2D((320, 240), ang, 1.0)
    return mask_bbox(cv2.warpAffine(m, M, (640, 480), flags=cv2.INTER_NEAREST) > 0)


# ----- 수정 2회차 회귀 시험용 -----
def old_largest_filled(mask):
    """수정 1회차(2c34e708a7)의 구멍 메우기: 테두리 없이 (0,0)에서만 채움. 새 시험이 이 버그를 잡는지 보려고 남긴 사본."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return np.zeros_like(mask)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = np.where(lab == k, 255, 0).astype(np.uint8)
    ff = cv2.bitwise_not(m)
    cv2.floodFill(ff, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 0)
    return cv2.bitwise_or(m, ff)


def old_box_mask(above, X1, Y1, X2, Y2):
    """수정 1회차의 박스 마스크 (박스만 잘라 닫기·열기 + 예전 구멍 메우기)."""
    m = np.where(above[Y1:Y2, X1:X2], 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return old_largest_filled(m)


def shape_ellipse(cx, cy, a, b, deg=0.0):
    t = np.deg2rad(deg)
    x, y = _u - cx, _v - cy
    return ((x * np.cos(t) + y * np.sin(t)) / a) ** 2 + ((-x * np.sin(t) + y * np.cos(t)) / b) ** 2 <= 1.0


PASTE_RE = re.compile(r"^(\d+)@([^/]+)/(\S+) .*방위차=([+-][\d.]+)° 박스=(\d+),(\d+),(\d+),(\d+)$")


def parse_pastes(row):
    """synth_sources.csv 한 줄의 붙인 물체들: (클래스, 재료 세션, 재료 이미지, 방위각 차이°, x1, y1, x2, y2)."""
    out = []
    for p in row["pastes"].split(" | "):
        m = PASTE_RE.match(p)
        out.append((int(m.group(1)), m.group(2), m.group(3), float(m.group(4)), *map(int, m.groups()[4:])))
    return out


def shape_rect(cx, cy, w, h, deg):
    t = np.deg2rad(deg)
    x, y = _u - cx, _v - cy
    return (np.abs(x * np.cos(t) + y * np.sin(t)) <= w / 2) & (np.abs(-x * np.sin(t) + y * np.cos(t)) <= h / 2)


def make_shape_frame(rng, cls, shape):
    """화면에서 본 모양(shape, bool)대로 높이 H_OBJ[cls]에 띄운 판. (그림, 깊이 uint16)"""
    img = (np.array([150, 150, 140], np.float32) + rng.normal(0, 6, (480, 640, 3))).clip(0, 255).astype(np.uint8)
    z = z_at(0.0)
    z[shape] = z_at(H_OBJ[cls])[shape]
    img[shape] = (np.array(COLORS[cls], np.float32) + rng.normal(0, 6, (int(shape.sum()), 3))).clip(0, 255).astype(np.uint8)
    return img, np.round(z).astype(np.uint16)


def blob_bbox(shape):
    """깊이 덩어리로 잡은 타이트 박스 (자동 라벨이 만드는 박스): 3x3 열기로 1픽셀 끝을 다듬은 덩어리의 박스."""
    return mask_bbox(cv2.morphologyEx(shape.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0)


def write_frames(root, name, items, ext=".png"):
    """items: [(그림, 깊이 uint16, [(cls, x1, y1, x2, y2)])] → 세션 폴더 (persons는 빈 파일, 이름은 <세션>_f00000)."""
    for d in ("images", "labels", "depth", "persons"):
        os.makedirs(os.path.join(root, name, d), exist_ok=True)
    write_meta(root, name, [name])
    with open(os.path.join(root, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(NAMES) + "\n")
    for i, (img, dep, boxes) in enumerate(items):
        stem = f"{name}_f{i:05d}"
        af.imwrite(os.path.join(root, name, "images", stem + ext), img)
        af.imwrite(os.path.join(root, name, "depth", stem + ".png"), dep)
        af.write_labels(os.path.join(root, name, "labels", stem + ".txt"), [af.px_to_yolo(*b, 640, 480) for b in boxes])
        open(os.path.join(root, name, "persons", stem + ".txt"), "w").close()


def tight_metrics(ft, session, shapes):
    """네 변에 닿는 물체 세션에서 {프레임: B3 재료의 배경 비율}, {프레임: 물체를 덮은 비율}, {프레임: B2 15° 회전 박스 IoU}."""
    frs = af.list_frames(ft, session)
    mats = af.cut_materials(ft, frs, ARGS, np.random.default_rng(1), lambda s: None)[0]
    bg, cover = {}, {}
    for m in mats:
        h, w = m["mask"].shape
        t = shapes[m["stem"]][m["y0"]:m["y0"] + h, m["x0"]:m["x0"] + w]
        mk = m["mask"] > 0
        bg[m["stem"]] = float((mk & ~t).sum()) / float(mk.sum())
        cover[m["stem"]] = float((mk & t).sum()) / float(shapes[m["stem"]].sum())
    M15 = cv2.getRotationMatrix2D((320, 240), 15, 1.0)
    ious = {}
    for fr in frs:
        bx = [af.yolo_to_px(lb, 640, 480) for lb in af.read_labels(fr["label"])]
        masks = af.object_masks(af.depth_mm(fr["depth"], {"depth_scale": 0.001}), INTR, bx, np.random.default_rng(0), ARGS)
        tr = mask_bbox(cv2.warpAffine(shapes[fr["stem"]].astype(np.uint8) * 255, M15, (640, 480), flags=cv2.INTER_NEAREST) > 0)
        ious[fr["stem"]] = iou(af.rotate_boxes(bx, M15, 640, 480, "mask", masks)[0][1:], tr) if masks[0] is not None else 0.0
    return bg, cover, ious


def top_metrics(f3, sessions):
    """3D 물체 세션에서 (재료 수, 위 끝 높이 오차 목록, 다른 자리 세로 높이 예측 오차 목록).
    높이 = top_offset의 작업대 높이 성분 vs 실제 물체 높이. 예측 = 재료 i의 세로 픽셀 x vertical_scale(j 자리) vs j의 실제 세로 픽셀."""
    n, herr, perr = 0, [], []
    for session, hz in sessions:
        mats, _, planes, _ = af.cut_materials(f3, af.list_frames(f3, session), ARGS, np.random.default_rng(1), lambda s: None)
        n += len(mats)
        for a in mats:
            if a["top"] is None:
                herr.append(1.0)
                continue
            herr.append(abs(a["top"][0][2] - hz) / hz)
            for b in mats:
                if b is a:
                    continue
                hb, wb = b["mask"].shape
                sy = af.vertical_scale(a, b["x0"] + wb / 2, b["y0"] + hb, INTR, planes[(session, b["stem"])])
                perr.append(abs(a["mask"].shape[0] * sy - hb) / hb if sy else 1.0)
    return n, herr, perr


# ----- 원근 시험용: 실제 3D 상자·원기둥을 광선으로 그림 -----
def render_box(ax, by, wx=60.0, wy=60.0, hz=120.0, yaw=0.0):
    """작업대 좌표 (옆 ax, 앞 by)에 놓은 상자, yaw°만큼 작업대 위에서 돌림. (그림, 깊이 uint16, 물체 마스크)"""
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    dx, dy = RAYS @ X_T, RAYS @ Y_T
    o = (-(ax * c + by * s), ax * s - by * c, CAM_H)  # 상자 좌표(중심 기준, 돌린 축)로 본 카메라 자리
    ds = [dx * c + dy * s, -dx * s + dy * c, RAYS @ N_UP]
    lo_hi = [(-wx / 2, wx / 2), (-wy / 2, wy / 2), (0.0, hz)]
    tmin, tmax = np.full(_u.shape, -np.inf), np.full(_u.shape, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        for oi, d, (lo, hi) in zip(o, ds, lo_hi):
            d = np.where(np.abs(d) < 1e-12, 1e-12, d)
            t1, t2 = (lo - oi) / d, (hi - oi) / d
            tmin, tmax = np.maximum(tmin, np.minimum(t1, t2)), np.minimum(tmax, np.maximum(t1, t2))
    hit = (tmin <= tmax) & (tmax > 0)
    z = np.where(hit, tmin, z_at(0.0))
    img = np.full((480, 640, 3), (150, 150, 140), np.uint8)
    img[hit] = COLORS[0]
    return img, np.round(z).astype(np.uint16), hit


def render_cyl(ax, by, r=35.0, hz=120.0):
    """작업대 좌표 (ax, by)에 세운 원기둥 (반지름 r, 높이 hz). (그림, 깊이 uint16, 물체 마스크)"""
    dx, dy, dz = RAYS @ X_T, RAYS @ Y_T, RAYS @ N_UP
    a, b, c = dx ** 2 + dy ** 2, -2 * (dx * ax + dy * by), ax ** 2 + by ** 2 - r ** 2
    disc = b ** 2 - 4 * a * c
    with np.errstate(invalid="ignore", divide="ignore"):
        t_side = (-b - np.sqrt(disc)) / (2 * a)
        zs = CAM_H + t_side * dz
        side = (disc >= 0) & (t_side > 0) & (zs >= 0) & (zs <= hz)
        t_top = (hz - CAM_H) / dz
        top = (t_top > 0) & ((t_top * dx - ax) ** 2 + (t_top * dy - by) ** 2 <= r ** 2)
    t = np.where(top, t_top, np.inf)
    t = np.where(side, np.minimum(t, np.where(side, t_side, np.inf)), t)
    hit = side | top
    img = np.full((480, 640, 3), (150, 150, 140), np.uint8)
    img[hit] = COLORS[0]
    return img, np.round(np.where(hit, t, z_at(0.0))).astype(np.uint16), hit


def table_point(u, v):
    t = -CAM_H / float(RAYS[int(v), int(u)] @ N_UP)
    p = t * RAYS[int(v), int(u)]
    return float(p @ X_T), float(p @ Y_T)


def main():
    tmp = tempfile.mkdtemp(prefix="증강시험_")
    frames = os.path.join(tmp, "frames")
    rng = np.random.default_rng(7)
    truth = {}
    truth.update(write_session(frames, "train_tumbler_s1", 0, 6, rng, persons={}))  # persons: 사람 없는 빈 파일
    truth.update(write_session(frames, "train_box_s1", 1, 6, rng, {0: "hand", 1: "border"}, persons={}))
    truth.update(write_session(frames, "train_mouse_s1", 2, 6, rng, persons={2: ["overlap"], 3: [(560, 0, 640, 90)]}))
    write_session(frames, "val_tumbler", 0, 3, rng)
    write_session(frames, "test_misc", 0, 2, rng)  # train_도 val_도 아닌 세션 → 건너뜀
    with open(os.path.join(frames, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(NAMES) + "\n")
    val_hash = tree_hash(os.path.join(frames, "val_tumbler"))
    print("임시 폴더:", tmp)

    # 1. 작업대 평면 맞추기
    fr = af.list_frames(frames, "train_tumbler_s1")[0]
    z = af.depth_mm(fr["depth"], {"depth_scale": 0.001})
    boxes = [af.yolo_to_px(lb, 640, 480) for lb in af.read_labels(fr["label"])]
    n, d, inl = af.frame_plane(z, INTR, boxes, np.random.default_rng(0))
    ang = np.degrees(np.arccos(min(1.0, float(n @ N_UP))))
    check("1 평면: 법선 각도 1° 안, 거리 2mm 안", ang < 1.0 and abs(d - CAM_H) < 2.0, f"{ang:.3f}°, d={d:.1f}mm, 안쪽 {inl:.2f}")

    # 2. val_ 잠금
    try:
        af.list_frames(frames, "val_tumbler")
        check("2 val_ 세션은 list_frames가 거부 (assert가 아닌 예외)", False)
    except af.GuardError:
        check("2 val_ 세션은 list_frames가 거부 (assert가 아닌 예외)", True)
    r = run(frames, os.path.join(frames, "val_tumbler", "out"), "--aug", "1")
    check("2 --out이 세션 폴더 안이면 멈춤", r.returncode != 0 and "세션 폴더 안" in (r.stderr + r.stdout))
    fcase = os.path.join(tmp, "frames_case")
    shutil.copytree(frames, fcase)
    os.rename(os.path.join(fcase, "val_tumbler"), os.path.join(fcase, "Val_tumbler"))
    r = run(fcase, os.path.join(tmp, "case_out"), "--aug", "1")
    check("2 Val_처럼 대소문자가 다른 세션은 멈춤", r.returncode != 0 and "규칙" in r.stderr and "Val_tumbler" in r.stderr, r.stderr.strip()[-90:])

    # 3. 회전 박스 계산
    M0 = cv2.getRotationMatrix2D((320, 240), 0, 1.0)
    M90 = cv2.getRotationMatrix2D((320, 240), 90, 1.0)
    b = (0, 300.0, 200.0, 340.0, 280.0)
    ok0 = all(np.allclose(af.rotate_boxes([b], M0, 640, 480, m)[0][1:], b[1:], atol=1e-6) for m in ("ellipse", "corners"))
    r90 = [af.rotate_boxes([b], M90, 640, 480, m)[0] for m in ("ellipse", "corners")]
    ok90 = all(np.isclose(x[3] - x[1], 80, atol=0.5) and np.isclose(x[4] - x[2], 40, atol=0.5) for x in r90)
    check("3 회전 0°는 그대로, 90°는 가로세로가 바뀜 (ellipse·corners)", ok0 and ok90)
    # 네모 물체 (미니 상자 60x50, 깊이 있음) 15°: 깊이 마스크를 돌린 박스 vs 정답
    box_fr = [f for f in af.list_frames(frames, "train_box_s1") if f["stem"].endswith("f00002")][0]
    img_b = af.imread(box_fr["image"])
    bb = [af.yolo_to_px(lb, 640, 480) for lb in af.read_labels(box_fr["label"])]
    zb = af.depth_mm(box_fr["depth"], {"depth_scale": 0.001})
    masks = af.object_masks(zb, INTR, bb, np.random.default_rng(0), ARGS)
    M15 = cv2.getRotationMatrix2D((320, 240), 15, 1.0)
    tr15 = truth_rotated(img_b, 1, 15)
    ious = {m: iou(af.rotate_boxes(bb, M15, 640, 480, m, masks)[0][1:], tr15) for m in ("mask", "corners", "ellipse")}
    check("3 네모(상자) 15°: 깊이 마스크로 돌린 박스와 정답 IoU 0.9 이상", masks[0] is not None and ious["mask"] >= 0.9,
          f"IoU mask {ious['mask']:.3f}, corners {ious['corners']:.3f}, ellipse {ious['ellipse']:.3f}")
    meth = [af.fallback_method(c, NAMES) for c in (0, 1, 2)]
    check("3 마스크가 없으면 클래스별: tumbler·box = corners, mouse = ellipse, 상자 15° corners IoU 0.9 이상",
          meth == ["corners", "corners", "ellipse"] and ious["corners"] >= 0.9, f"{meth}")
    # 라벨이 마스크보다 3px 넉넉할 때: 0°면 원래 라벨 그대로, 15°에서도 정답(마스크 박스 + 여백)과 IoU 0.9 이상
    loose = [(1, bb[0][1] - 3, bb[0][2] - 3, bb[0][3] + 3, bb[0][4] + 3)]
    m_loose = af.object_masks(zb, INTR, loose, np.random.default_rng(0), ARGS)
    keep0 = np.allclose(af.rotate_boxes(loose, M0, 640, 480, "mask", m_loose)[0][1:], loose[0][1:], atol=1e-6)
    tl = (tr15[0] - 3, tr15[1] - 3, tr15[2] + 3, tr15[3] + 3)
    iou_l = iou(af.rotate_boxes(loose, M15, 640, 480, "mask", m_loose)[0][1:], tl)
    check("3 라벨 여백은 회전 뒤에도 남음 (0°면 원래 라벨 그대로)", keep0 and iou_l >= 0.9, f"15° IoU {iou_l:.3f}")

    # 4. B2 + B3 실행
    out = os.path.join(tmp, "늘림")
    r = run(frames, out, "--aug", "2", "--synth", "2.0", "--yaml", "--seed", "0", "--preview", "5")
    print(r.stdout[-3500:])
    if r.returncode != 0:
        print(r.stderr[-3000:])
    check("4 실행 끝 (exit 0)", r.returncode == 0)
    main_log = r.stdout
    check("4 실행 로그 맨 위에 cv2 버전과 경로", r.stdout.startswith("python ") and f"cv2 {cv2.__version__}" in r.stdout.splitlines()[0])
    aug = read_csv(os.path.join(out, "aug_sources.csv"))
    syn = read_csv(os.path.join(out, "synth_sources.csv"))
    mats = read_csv(os.path.join(out, "materials.csv"))
    check("4 B2 장수 = train 18 x 2", len(aug) == 36 and len(os.listdir(os.path.join(out, "aug", "images"))) == 36, f"{len(aug)}")
    check("4 B3 장수 = round(18 x 2.0)", len(syn) == 36 and len(os.listdir(os.path.join(out, "synth", "images"))) == 36, f"{len(syn)}")
    check("4 test_ 세션은 건너뜀", all("test_misc" not in x["src_session"] for x in aug) and "test_misc" in r.stdout)
    used = [m for m in mats if m["use"] == "1"]
    hand = [m for m in mats if m["image"].startswith("train_box_s1_f00000")]
    border = [m for m in mats if m["image"].startswith("train_box_s1_f00001")]
    pover = [m for m in mats if m["image"].startswith("train_mouse_s1_f00002")]
    pfar = [m for m in mats if m["image"].startswith("train_mouse_s1_f00003")]
    check("4 재료: 손이 박스 밖으로 이어진 박스는 버림", hand and hand[0]["use"] == "0" and "손·팔" in hand[0]["why"], hand[0]["why"] if hand else "")
    check("4 재료: 화면 끝에 닿은 박스는 버림", border and border[0]["use"] == "0" and "화면 끝" in border[0]["why"])
    check("4 재료: 사람 박스와 겹친 박스는 버림, 안 겹친 사람 박스는 그대로 씀",
          pover and pover[0]["use"] == "0" and "사람" in pover[0]["why"] and pover[0]["person_overlap"] == "1"
          and pfar and pfar[0]["use"] == "1" and pfar[0]["person_overlap"] == "0")
    check("4 재료: 모든 train 프레임에 persons 파일이 있으면 겹침 '?' 없음", all(m["person_overlap"] in ("0", "1") for m in mats))
    check("4 재료: 나머지 15개는 씀", len(used) == 15, f"{len(used)}")
    bases = {x["base_session"] + "/" + x["base_image"] for x in syn}
    check("4 사람과 겹친 프레임도 바탕으로는 쓸 수 있음 (바탕 후보에서 안 빠짐)", "B3 사람·손 박스와 겹친 재료 박스 1/" in r.stdout,
          f"바탕으로 쓰인 프레임 {len(bases)}개")

    # 5. val 보호
    srcs = [x["src_session"] for x in aug] + [x["base_session"] for x in syn]
    check("5 늘린 이미지의 원본·바탕은 모두 train_", all(s.startswith("train_") for s in srcs))
    check("5 붙인 재료에 val_ 없음", all("@val_" not in x["pastes"] for x in syn))
    check("5 val_ 폴더는 그대로 (해시 같음)", tree_hash(os.path.join(frames, "val_tumbler")) == val_hash)

    # 6. 합성 라벨이 붙인 픽셀과 맞음, 원래 박스는 그대로, 겹침 없음
    worst, overlap_bad, base_bad, n_paste = 0.0, 0, 0, 0
    for x in syn:
        name = os.path.splitext(os.path.basename(x["image"]))[0]
        img = af.imread(os.path.join(out, "synth", "images", name + ".jpg"))
        labs = af.read_labels(os.path.join(out, "synth", "labels", name + ".txt"))
        base_stem = os.path.splitext(x["base_image"])[0]
        nb = int(x["base_boxes"])
        orig = af.read_labels(os.path.join(frames, x["base_session"], "labels", base_stem + ".txt"))
        if [tuple(round(v, 5) for v in a) for a in labs[:nb]] != [tuple(round(v, 5) for v in a) for a in orig]:
            base_bad += 1
        bx = [af.yolo_to_px(lb, 640, 480) for lb in labs]
        for k in range(nb, len(labs)):
            n_paste += 1
            c, x1, y1, x2, y2 = bx[k]
            X1, Y1, X2, Y2 = int(max(0, x1 - 4)), int(max(0, y1 - 4)), int(min(640, x2 + 4)), int(min(480, y2 + 4))
            got = mask_bbox(color_mask(img[Y1:Y2, X1:X2], c, 45))
            if got is None:
                worst = 999
                continue
            got = (X1 + got[0], Y1 + got[1], X1 + got[2], Y1 + got[3])
            worst = max(worst, max(abs(got[0] - x1), abs(got[1] - y1), abs(got[2] - x2), abs(got[3] - y2)))
            for j in range(len(bx)):
                if j != k and not (x2 <= bx[j][1] or bx[j][3] <= x1 or y2 <= bx[j][2] or bx[j][4] <= y1):
                    overlap_bad += 1
    check("6 붙인 물체 라벨 = 붙인 색 픽셀 박스 (3px 안)", worst <= 3, f"붙인 물체 {n_paste}개, 가장 큰 차이 {worst:.1f}px")
    check("6 바탕 프레임의 원래 라벨은 그대로", base_bad == 0, f"다른 것 {base_bad}")
    check("6 붙인 박스가 다른 박스와 안 겹침", overlap_bad == 0, f"겹침 {overlap_bad}")

    # 7. B2 라벨: 0~1 안, 회전 안 한 장은 원래 박스와 같음, 회전한 장은 정답(원본 물체 픽셀을 같은 각도로 돌린 박스)과 IoU
    rng_bad, same_bad, ious7, meth7 = 0, 0, [], set()
    for x in aug:
        name = os.path.splitext(os.path.basename(x["image"]))[0]
        labs = af.read_labels(os.path.join(out, "aug", "labels", name + ".txt"))
        if any(not (0 <= v <= 1) for lb in labs for v in lb[1:]):
            rng_bad += 1
        src_stem = os.path.splitext(x["src_image"])[0]
        orig = af.read_labels(os.path.join(frames, x["src_session"], "labels", src_stem + ".txt"))
        mm = re.search(r"회전 ([+-][\d.]+)°", x["transforms"])
        if not mm:
            if [tuple(round(v, 5) for v in a) for a in labs] != [tuple(round(v, 5) for v in a) for a in orig]:
                same_bad += 1
        elif labs:
            meth7.add(x["rot_box"])
            src = af.imread(os.path.join(frames, x["src_session"], "images", x["src_image"]))
            tr = truth_rotated(src, labs[0][0], float(mm.group(1)))
            tr = (max(0, tr[0]), max(0, tr[1]), min(640, tr[2]), min(480, tr[3]))
            ious7.append(iou(af.yolo_to_px(labs[0], 640, 480)[1:], tr))
    check("7 B2 라벨 값이 모두 0~1", rng_bad == 0)
    check("7 회전 안 한 B2 라벨은 원래와 같음", same_bad == 0, f"다른 것 {same_bad}")
    check("7 회전한 B2 라벨과 정답 IoU 모두 0.9 이상 (깊이 마스크 방식)", ious7 and min(ious7) >= 0.9 and meth7 == {"mask"},
          f"{len(ious7)}장, 가장 낮은 IoU {min(ious7):.3f}, 방식 {meth7}")
    check("7 aug_sources.csv에 포화 비율·검은 모서리 열, 로그에 요약",
          all(k in aug[0] for k in ("sat_box", "sat_src", "black_frac", "rot_box")) and "B2 포화" in r.stdout and "B2 검은 모서리" in r.stdout)

    # 8. yaml
    def body(p):  # 맨 위 주석 줄은 빼고 본다 (주석에 "val_" 글자가 있음)
        return "".join(l for l in open(p, encoding="utf-8") if not l.startswith("#"))
    y1_ = body(os.path.join(out, "data_B1.yaml"))
    y3_ = body(os.path.join(out, "data_B3.yaml"))
    tr3 = y3_.split("val:")[0]
    va3 = y3_.split("val:")[1].split("names:")[0]
    check("8 yaml: B1 train = 실제 3세션, B3 = 실제 + aug + synth, val = val_만",
          y1_.split("val:")[0].count("  - ") == 3 and tr3.count("  - ") == 5 and va3.count("  - ") == 1 and "val_tumbler" in va3
          and "val_" not in tr3 and "/aug/" in tr3 and "/synth/" in tr3)
    head = open(os.path.join(out, "data_B3.yaml"), encoding="utf-8").read().split("train:")[0]
    check("8 yaml 맨 위 주석에 세션별 원본 녹화", all(f"#   {s}: {s}.db3 sha1" in head for s in ("train_tumbler_s1", "val_tumbler")))

    # 9. 같은 seed면 같은 결과
    out2 = os.path.join(tmp, "늘림2")
    r2 = run(frames, out2, "--aug", "2", "--synth", "2.0", "--seed", "0", "--preview", "0")
    same = r2.returncode == 0 and all(
        open(os.path.join(out, f), encoding="utf-8-sig").read() == open(os.path.join(out2, f), encoding="utf-8-sig").read()
        for f in ("aug_sources.csv", "synth_sources.csv", "materials.csv"))
    same = same and tree_hash(os.path.join(out, "synth", "labels")) == tree_hash(os.path.join(out2, "synth", "labels")) \
        and tree_hash(os.path.join(out, "aug", "labels")) == tree_hash(os.path.join(out2, "aug", "labels"))
    check("9 같은 seed → 출처 csv·라벨 같음", same)
    r3 = run(frames, os.path.join(tmp, "늘림3"), "--synth", "2.0", "--seed", "1", "--preview", "0")
    diff = r3.returncode == 0 and open(os.path.join(out, "synth_sources.csv"), encoding="utf-8-sig").read() != \
        open(os.path.join(tmp, "늘림3", "synth_sources.csv"), encoding="utf-8-sig").read()
    check("9 seed가 다르면 다른 합성", diff)

    # 10. B2만 / B3만 따로
    r4 = run(frames, os.path.join(tmp, "B2만"), "--aug", "2", "--seed", "0")
    r5 = run(frames, os.path.join(tmp, "B3만"), "--synth", "1.0", "--seed", "0")
    check("10 --aug만 켜면 synth 폴더 없음", r4.returncode == 0 and not os.path.exists(os.path.join(tmp, "B2만", "synth")))
    check("10 --synth만 켜면 aug 폴더 없음, 18장", r5.returncode == 0 and not os.path.exists(os.path.join(tmp, "B3만", "aug"))
          and len(read_csv(os.path.join(tmp, "B3만", "synth_sources.csv"))) == 18)

    # 11. 원근 크기: 3D 상자(60x60x120mm)를 여러 거리에 그린 세션 → 붙인 박스 높이 vs 그 자리에 실제로 놓았을 때 높이
    fp = os.path.join(tmp, "frames_persp")
    s = "train_persp_s1"
    for dd in ("images", "labels", "depth", "persons"):
        os.makedirs(os.path.join(fp, s, dd), exist_ok=True)
    write_meta(fp, s, [s])
    with open(os.path.join(fp, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(NAMES) + "\n")
    for i, (ax, by) in enumerate([(-120, 330), (0, 330), (120, 330), (-120, 470), (120, 470), (-120, 620), (0, 620), (120, 620)]):
        img, dep, hit = render_box(ax, by)
        stem = f"{s}_f{i:05d}"
        af.imwrite(os.path.join(fp, s, "images", stem + ".png"), img)
        af.imwrite(os.path.join(fp, s, "depth", stem + ".png"), dep)
        af.write_labels(os.path.join(fp, s, "labels", stem + ".txt"), [af.px_to_yolo(0, *mask_bbox(hit), 640, 480)])
        open(os.path.join(fp, s, "persons", stem + ".txt"), "w").close()
    outp = os.path.join(tmp, "원근")
    r = run(fp, outp, "--synth", "3.0", "--scale", "1", "1", "--paste", "1", "1", "--seed", "0", "--preview", "0")
    if r.returncode != 0:
        print(r.stderr[-2000:])
    errs, werr, zr = [], [], []
    for x in read_csv(os.path.join(outp, "synth_sources.csv")):
        m = re.search(r"원근=([\d.]+)x([\d.]+).*박스=(\d+),(\d+),(\d+),(\d+)", x["pastes"])
        persp, x1, y1, x2, y2 = float(m.group(1)), *map(int, m.groups()[2:])
        u, v = (x1 + x2) / 2, min(479, y2)
        tx, ty = table_point(u, v)
        th = mask_bbox(render_box(tx, ty + 30.0)[2])  # 앞쪽 아래 모서리가 그 자리에 오게 놓은 상자 (깊이 60mm의 절반)
        errs.append(abs((y2 - y1) - (th[3] - th[1])) / (th[3] - th[1]))
        werr.append(abs((x2 - x1) - (th[2] - th[0])) / (th[2] - th[0]))
        zr.append(persp)
    check("11 원근: 다른 깊이에 붙인 박스 높이가 그 자리 정답 높이의 10% 안", r.returncode == 0 and errs and max(errs) <= 0.10,
          f"{len(errs)}개, 높이 오차 중앙값 {100 * np.median(errs):.1f}%·가장 큰 {100 * max(errs):.1f}%, "
          f"너비 오차 가장 큰 {100 * max(werr):.1f}%, 깊이 비 {min(zr):.2f}~{max(zr):.2f}")
    check("11 synth_sources.csv에 배율 자른 횟수 열, 로그에 합계", "clipped" in read_csv(os.path.join(outp, "synth_sources.csv"))[0]
          and "로 자른 것" in r.stdout)

    # 12. train·val이 같은 녹화 → 멈춤, source_bags 없음 → 멈춤
    fl = os.path.join(tmp, "frames_leak")
    shutil.copytree(frames, fl)
    write_meta(fl, "val_tumbler", ["val_tumbler", "train_tumbler_s1"])  # val이 train 녹화를 같이 씀
    r = run(fl, os.path.join(tmp, "leak_out"), "--yaml")
    check("12 train·val이 같은 녹화(source_bags)면 멈춤", r.returncode != 0 and "같은 녹화" in r.stderr
          and not os.path.exists(os.path.join(tmp, "leak_out", "data_B1.yaml")), r.stderr.strip()[-120:])
    write_meta(fl, "val_tumbler", ["val_tumbler"])
    with open(os.path.join(fl, "train_box_s1", "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"color_intrinsics": INTR, "depth_scale": 0.001}, f)
    r = run(fl, os.path.join(tmp, "leak_out2"), "--aug", "1")
    check("12 source_bags 없는 세션이 있으면 멈춤", r.returncode != 0 and "source_bags" in r.stderr and "train_box_s1" in r.stderr)

    # 13. 같은 출력 폴더에 두 번
    r = run(frames, out, "--aug", "2", "--synth", "2.0", "--seed", "1")
    check("13 같은 --out에 다시 돌리면 멈춤 (예전 파일 그대로)", r.returncode != 0 and "예전 결과" in r.stderr
          and len(os.listdir(os.path.join(out, "synth", "images"))) == 36)
    shutil.copy(os.path.join(out, "aug", "images", os.listdir(os.path.join(out, "aug", "images"))[0]),
                os.path.join(out, "aug", "images", "zz_남은파일.jpg"))
    r = run(frames, out, "--yaml")
    check("13 출처 csv에 없는 파일이 aug/에 있으면 멈춤 (1:1 검사)", r.returncode != 0 and "1:1" in r.stderr, r.stderr.strip()[-120:])
    r = run(frames, out, "--aug", "2", "--synth", "2.0", "--yaml", "--seed", "1", "--clean")
    n_ai, n_si = len(os.listdir(os.path.join(out, "aug", "images"))), len(os.listdir(os.path.join(out, "synth", "images")))
    check("13 --clean이면 지우고 다시 만듦, 파일 = 출처 csv (36·36)", r.returncode == 0 and n_ai == 36 and n_si == 36
          and len(read_csv(os.path.join(out, "aug_sources.csv"))) == 36 and len(read_csv(os.path.join(out, "synth_sources.csv"))) == 36
          and "1:1" in r.stdout, f"aug {n_ai}, synth {n_si}")

    # 14. 세션 이름을 바꿔(train → val) 같은 --out에 다시
    fr_ = os.path.join(tmp, "frames_ren")
    shutil.copytree(frames, fr_)
    out_r = os.path.join(tmp, "늘림_ren")
    r0 = run(fr_, out_r, "--aug", "2", "--synth", "2.0", "--seed", "0")
    os.rename(os.path.join(fr_, "train_tumbler_s1"), os.path.join(fr_, "val_tumbler_s1"))
    ra = run(fr_, out_r, "--aug", "2", "--synth", "2.0", "--seed", "0")
    rb = run(fr_, out_r, "--yaml")
    check("14 이름 바꾼 뒤 같은 --out: 다시 만들기는 멈춤, yaml만 써도 멈춤 (출처 세션이 이제 val)",
          r0.returncode == 0 and ra.returncode != 0 and "예전 결과" in ra.stderr and rb.returncode != 0
          and "train_tumbler_s1" in rb.stderr and not os.path.exists(os.path.join(out_r, "data_B2.yaml")), rb.stderr.strip()[-120:])
    rc = run(fr_, out_r, "--aug", "2", "--synth", "2.0", "--yaml", "--seed", "0", "--clean")
    a_r, s_r = read_csv(os.path.join(out_r, "aug_sources.csv")), read_csv(os.path.join(out_r, "synth_sources.csv"))
    m_r = read_csv(os.path.join(out_r, "materials.csv"))
    leak = [x for x in a_r if "tumbler_s1" in x["src_session"]] + [x for x in s_r if "tumbler_s1" in x["base_session"] + x["pastes"]] \
        + [x for x in m_r if "tumbler_s1" in x["session"]]
    y2_ = open(os.path.join(out_r, "data_B2.yaml"), encoding="utf-8").read().split("names:")[0]
    check("14 --clean으로 다시: 옮긴 세션은 aug·synth·재료 어디에도 없음, yaml val에만",
          rc.returncode == 0 and len(a_r) == 24 and not leak and "val_tumbler_s1" in y2_.split("val:")[1]
          and "tumbler_s1" not in y2_.split("val:")[0].split("train:")[1], f"aug {len(a_r)}, 섞인 줄 {len(leak)}")

    # 15. (수정 2회차 P1) 물체가 박스 네 변에 닿을 때의 마스크: 타원·기울어진 네모를 화면 모양대로 띄운 판, 라벨 = 타이트 박스
    shapes_def = [("타원 90x60", 2, shape_ellipse(250, 200, 45, 30)), ("타원 70x120", 0, shape_ellipse(420, 260, 35, 60)),
                  ("타원 60x40", 2, shape_ellipse(150, 150, 30, 20)), ("기운 타원 60x40 35°", 2, shape_ellipse(100, 380, 30, 20, 35)),
                  ("네모 80x50 30°", 1, shape_rect(300, 250, 80, 50, 30)), ("네모 60x60 45°", 1, shape_rect(200, 300, 60, 60, 45)),
                  ("네모 100x40 -20°", 1, shape_rect(400, 150, 100, 40, -20))]
    st = "train_tight_s1"
    shapes = {f"{st}_f{i:05d}": sh for i, (_, _, sh) in enumerate(shapes_def)}
    new_fns = (af.box_mask, af.largest_filled)
    res15 = {}
    for kind, box_of in (("덩어리 타이트", blob_bbox), ("모양 타이트", mask_bbox)):  # 자동 라벨이 만드는 박스 / 모양에 딱 맞춘 박스
        ft = os.path.join(tmp, "frames_tight_" + ("blob" if box_of is blob_bbox else "shape"))
        rng_t = np.random.default_rng(3)
        items = []
        for _, cls, sh in shapes_def:
            img, dep = make_shape_frame(rng_t, cls, sh)
            items.append((img, dep, [(cls, *box_of(sh))]))
        write_frames(ft, st, items)
        res15[kind] = tight_metrics(ft, st, shapes)
        af.box_mask, af.largest_filled = old_box_mask, old_largest_filled
        res15[kind + " (예전)"] = tight_metrics(ft, st, shapes)
        af.box_mask, af.largest_filled = new_fns
    new15 = [res15[k] for k in ("덩어리 타이트", "모양 타이트")]
    old15 = [res15[k + " (예전)"] for k in ("덩어리 타이트", "모양 타이트")]
    bg_new = [v for bg, _, _ in new15 for v in bg.values()]
    cov_new = [v for _, cv_, _ in new15 for v in cv_.values()]
    bg_old = [v for bg, _, _ in old15 for v in bg.values()]
    iou_old = [v for _, _, io in old15 for v in io.values()]
    check("15 B3 재료의 배경 비율 2% 이하 (타이트 박스 타원 4·기울어진 네모 3, 라벨 2가지 = 14개 모두 재료로 씀)",
          len(bg_new) == 14 and max(bg_new) <= 0.02 and min(cov_new) >= 0.98,
          f"배경 가장 큰 {100 * max(bg_new):.1f}%, 물체 덮은 비율 가장 낮은 {100 * min(cov_new):.1f}% | 예전 함수 배경 {100 * min(bg_old):.0f}~{100 * max(bg_old):.0f}%")
    io_b, io_s = list(res15["덩어리 타이트"][2].values()), list(res15["모양 타이트"][2].values())
    check("15 B2 15° 회전 박스와 정답 IoU 0.9 이상 (같은 14개, 깊이 마스크 방식)", min(io_b + io_s) >= 0.9,
          f"덩어리 타이트 {min(io_b):.3f}~{max(io_b):.3f}, 모양 타이트 {min(io_s):.3f}~{max(io_s):.3f} | 예전 함수 {min(iou_old):.3f}~{max(iou_old):.3f}")
    check("15 예전 함수(2c34e708a7)는 같은 시험에서 떨어짐 (시험이 이 버그를 잡음)", max(bg_old) > 0.10 and min(iou_old) < 0.9,
          f"예전: 배경 가장 큰 {100 * max(bg_old):.0f}%, IoU 가장 낮은 {min(iou_old):.3f}")
    ft = os.path.join(tmp, "frames_tight_blob")
    out_t = os.path.join(tmp, "타이트")
    r = run(ft, out_t, "--aug", "6", "--seed", "0")
    ious15, meth15 = [], set()
    for x in (read_csv(os.path.join(out_t, "aug_sources.csv")) if r.returncode == 0 else []):
        mm = re.search(r"회전 ([+-][\d.]+)°", x["transforms"])
        labs = af.read_labels(os.path.join(out_t, "aug", "labels", os.path.splitext(os.path.basename(x["image"]))[0] + ".txt"))
        if mm and labs:
            meth15.add(x["rot_box"])
            Mr = cv2.getRotationMatrix2D((320, 240), float(mm.group(1)), 1.0)
            sh = shapes[os.path.splitext(x["src_image"])[0]].astype(np.uint8) * 255
            ious15.append(iou(af.yolo_to_px(labs[0], 640, 480)[1:], mask_bbox(cv2.warpAffine(sh, Mr, (640, 480), flags=cv2.INTER_NEAREST) > 0)))
    check("15 스크립트로 돌린 B2 (타이트 박스 7장 x 6): 회전한 장 라벨과 정답 IoU 모두 0.9 이상", r.returncode == 0 and ious15
          and min(ious15) >= 0.9 and meth15 == {"mask"}, f"{len(ious15)}장, 가장 낮은 IoU {min(ious15) if ious15 else 0:.3f}, 방식 {meth15}")
    # 참고 (통과 기준 아님): 아주 작은 물체는 1px 차이가 IoU에 크게 잡힌다
    small = {f"{st}_f00000": shape_ellipse(500, 120, 20, 14)}
    for kind, box_of in (("덩어리 타이트", blob_bbox), ("모양 타이트", mask_bbox)):
        fs = os.path.join(tmp, "frames_small_" + ("blob" if box_of is blob_bbox else "shape"))
        img, dep = make_shape_frame(np.random.default_rng(3), 2, small[f"{st}_f00000"])
        write_frames(fs, st, [(img, dep, [(2, *box_of(small[f"{st}_f00000"]))])])
        bg_s, _, io_sm = tight_metrics(fs, st, small)
        print(f"참고 아주 작은 타원 40x28 ({kind} 박스): 배경 {100 * list(bg_s.values())[0]:.1f}%, 15° IoU {list(io_sm.values())[0]:.3f}")

    # 16. (수정 2회차 P1) 위 끝 높이(top_offset)와 세로 원근: 실제 3D 원기둥·30° 돌린 상자 (타이트 박스 네 모서리가 배경)
    pos = [(-120, 330), (0, 330), (120, 330), (-120, 470), (120, 470), (-120, 620), (0, 620), (120, 620)]
    f3 = os.path.join(tmp, "frames_3d")
    write_frames(f3, "train_cyl_s1", [(im, dp, [(0, *mask_bbox(h))]) for im, dp, h in (render_cyl(a, b) for a, b in pos)])
    write_frames(f3, "train_tilt_s1", [(im, dp, [(1, *mask_bbox(h))]) for im, dp, h in (render_box(a, b, yaw=30.0) for a, b in pos)])
    ses3 = [("train_cyl_s1", 120.0), ("train_tilt_s1", 120.0)]
    n3, herr, perr = top_metrics(f3, ses3)
    af.box_mask, af.largest_filled = old_box_mask, old_largest_filled
    _, herr_o, perr_o = top_metrics(f3, ses3)
    af.box_mask, af.largest_filled = new_fns
    check("16 top_offset 높이: 3D 원기둥 8·30° 돌린 상자 8, 위 끝 높이(120mm) 오차 5% 안", n3 == 16 and max(herr) <= 0.05,
          f"재료 {n3}개, 가장 큰 {100 * max(herr):.1f}% | 예전 함수 {100 * max(herr_o):.0f}%")
    check("16 세로 원근: 한 자리의 재료로 다른 자리 세로 픽셀을 예측한 오차 10% 안 (같은 물체 8자리 서로, 112쌍)",
          len(perr) == 112 and max(perr) <= 0.10,
          f"가장 큰 {100 * max(perr):.1f}%, 중앙값 {100 * np.median(perr):.1f}% | 예전 함수 가장 큰 {100 * max(perr_o):.0f}%")
    check("16 예전 함수는 같은 시험에서 떨어짐", max(herr_o) > 0.10 and max(perr_o) > 0.10)
    def cyl_pastes(out_dir):
        """붙인 3D 원기둥마다 (방위각 차이°, 높이 오차, 너비 오차): 정답 = 앞쪽 바닥 끝이 그 자리에 오게 세운 원기둥 (반지름 35mm)."""
        got = []
        for x in read_csv(os.path.join(out_dir, "synth_sources.csv")):
            for c, ses, im, daz, x1, y1, x2, y2 in parse_pastes(x):
                if c == 0:
                    th = mask_bbox(render_cyl(*np.add(table_point((x1 + x2) / 2, min(479, y2)), (0.0, 35.0)))[2])
                    got.append((abs(daz), abs((y2 - y1) - (th[3] - th[1])) / (th[3] - th[1]), abs((x2 - x1) - (th[2] - th[0])) / (th[2] - th[0])))
        return got
    opt3 = ("--synth", "3.0", "--scale", "1", "1", "--paste", "1", "1", "--seed", "0", "--preview", "0")
    out3, out3b = os.path.join(tmp, "원근3d"), os.path.join(tmp, "원근3d_방위각")
    r = run(f3, out3, *opt3)
    cy = cyl_pastes(out3) if r.returncode == 0 else []
    in10 = [w for d, _, w in cy if d <= 10.0]
    check("16 스크립트로 붙인 3D 원기둥: 박스 높이가 그 자리에 실제로 세웠을 때의 10% 안", cy and max(h for _, h, _ in cy) <= 0.10,
          f"원기둥 {len(cy)}개, 높이 오차 가장 큰 {100 * max(h for _, h, _ in cy) if cy else 0:.1f}% | 너비 오차(기준 아님, 옆으로 옮기면 기울어 보이는 만큼): "
          f"가장 큰 {100 * max(w for _, _, w in cy) if cy else 0:.1f}%, 방위차 10° 안 {len(in10)}개 가장 큰 {100 * max(in10) if in10 else 0:.1f}%")
    r = run(f3, out3b, *opt3, "--az-classes", "box", "tumbler")
    cy2 = cyl_pastes(out3b) if r.returncode == 0 else []
    check("16 --az-classes에 tumbler를 더하면 원기둥도 방위각 ±10° 안에만 붙음", cy2 and max(d for d, _, _ in cy2) <= 10.05,
          f"원기둥 {len(cy2)}개, 방위차 가장 큰 {max(d for d, _, _ in cy2) if cy2 else 0:.1f}°, 높이 오차 가장 큰 "
          f"{100 * max(h for _, h, _ in cy2) if cy2 else 0:.1f}%, 너비 오차 가장 큰 {100 * max(w for _, _, w in cy2) if cy2 else 0:.1f}%")

    # 17. B3 상자 방위각: 재료 자리와 atan(X/Z) ±10° 안에만 붙임 (4번 실행 결과로 봄)
    az_mat = {(m["session"], m["image"]): float(m["az_deg"]) for m in mats if m["use"] == "1"}
    box_d, box_i, other_d, n_col = [], [], [], 0
    for x in syn:
        ps = parse_pastes(x)
        n_col += len(x["az_diff_deg"].split("/")) == len(ps) == int(x["pasted"])
        for c, ses, im, daz, x1, y1, x2, y2 in ps:
            (box_d if c == 1 else other_d).append(abs(daz))
            if c == 1:  # 붙인 박스 가운데 열로 다시 계산 (스크립트가 적은 값과 따로)
                box_i.append(abs(float(np.degrees(np.arctan(((x1 + x2) / 2 - 320) / 600))) - az_mat[(ses, im)]))
    check("17 상자(box)는 재료 자리와 방위각 ±10° 안에만 붙음 (csv에 적힌 값, 붙인 박스로 다시 계산한 값)",
          box_d and max(box_d) <= 10.05 and max(box_i) <= 10.5,
          f"상자 {len(box_d)}개 가장 큰 {max(box_d):.1f}° (다시 계산 {max(box_i):.1f}°), 다른 클래스 {len(other_d)}개 가장 큰 {max(other_d):.1f}°")
    check("17 synth_sources.csv에 방위각 차이 열 (붙인 물체마다 1개), materials.csv에 재료 방위각, 로그에 요약",
          n_col == len(syn) and "B3 방위각" in main_log and all(m["az_deg"] != "" for m in mats if m["use"] == "1"))
    # 맞는 자리가 없으면 다른 재료: 상자 재료는 화면 왼쪽(약 −22°) 1장뿐, 텀블러 프레임은 왼쪽에 깊이가 없어 붙일 자리가 없음
    fa = os.path.join(tmp, "frames_az")
    rng_a = np.random.default_rng(11)
    img, dep = make_frame(rng_a, 1, (50, 200, 110, 250))
    write_frames(fa, "train_box_s1", [(img, dep, [(1, 50, 200, 110, 250)])], ext=".jpg")
    items = []
    for i in range(4):
        bx_ = (300 + 60 * i, 150 + 40 * i, 370 + 60 * i, 270 + 40 * i)
        img, dep = make_frame(rng_a, 0, bx_)
        dep[:, :260] = 0
        items.append((img, dep, [(0, *bx_)]))
    write_frames(fa, "train_tumbler_s1", items, ext=".jpg")
    r = run(fa, os.path.join(tmp, "방위각"), "--synth", "2.0", "--paste", "1", "1", "--seed", "0", "--preview", "0")
    sa = read_csv(os.path.join(tmp, "방위각", "synth_sources.csv")) if r.returncode == 0 else []
    cls_a = [p[0] for x in sa for p in parse_pastes(x)]
    mm = re.search(r"다른 재료로 바꾼 것 (\d+)번", r.stdout)
    r0 = run(fa, os.path.join(tmp, "방위각0"), "--synth", "2.0", "--paste", "1", "1", "--seed", "0", "--preview", "0", "--az-max", "0")
    cls_0 = [p[0] for x in (read_csv(os.path.join(tmp, "방위각0", "synth_sources.csv")) if r0.returncode == 0 else []) for p in parse_pastes(x)]
    check("17 방위각이 맞는 자리가 없으면 다른 재료를 붙임 (상자 0개, 장수는 그대로 10), --az-max 0이면 상자도 붙음",
          r.returncode == 0 and len(sa) == 10 and cls_a.count(1) == 0 and mm and int(mm.group(1)) > 0 and cls_0.count(1) > 0,
          f"±10°: 상자 {cls_a.count(1)}·텀블러 {cls_a.count(0)}개, 바꾼 것 {mm.group(1) if mm else '?'}번 | 끔: 상자 {cls_0.count(1)}개")

    # 18. persons 파일이 없는 프레임의 박스는 재료로 안 씀
    fn = os.path.join(tmp, "frames_nop")
    shutil.copytree(frames, fn)
    shutil.rmtree(os.path.join(fn, "train_box_s1", "persons"))
    os.remove(os.path.join(fn, "train_tumbler_s1", "persons", "train_tumbler_s1_f00004.txt"))
    r = run(fn, os.path.join(tmp, "사람모름"), "--synth", "2.0", "--seed", "0", "--preview", "0")
    mn = read_csv(os.path.join(tmp, "사람모름", "materials.csv")) if r.returncode == 0 else []
    sn = read_csv(os.path.join(tmp, "사람모름", "synth_sources.csv")) if r.returncode == 0 else []
    unk = [m for m in mn if m["person_overlap"] == "?"]
    used_n = {(m["session"], m["image"]) for m in mn if m["use"] == "1"}
    pasted_n = {(p[1], p[2]) for x in sn for p in parse_pastes(x)}
    check("18 persons 파일 없는 프레임(상자 세션 전체 6 + 텀블러 1장)의 박스는 '?'로 적고 재료로 안 씀",
          r.returncode == 0 and len(unk) == 7 and all(m["use"] == "0" for m in unk)
          and sum("persons 파일 없음" in m["why"] for m in unk) == 6 and not any(s == "train_box_s1" for s, _ in pasted_n)
          and ("train_tumbler_s1", "train_tumbler_s1_f00004.jpg") not in pasted_n and pasted_n <= used_n
          and "모르는 박스 7개 (재료에서 뺌)" in r.stdout and len(sn) == 36,
          f"'?' {len(unk)}개, 쓴 재료 {len(used_n)}개, 합성 {len(sn)}장에 붙인 재료 종류 {len(pasted_n)}개")

    # 19. 두 train 세션에 같은 프레임 이름 → 출력 이름에 세션을 붙여 덮어쓰지 않음
    fd = os.path.join(tmp, "frames_dup")
    rng_d = np.random.default_rng(5)
    for sname in ("train_tumbler_s1", "train_tumbler_s2"):
        write_session(fd, sname, 0, 3, rng_d, persons={}, stem_fmt="f{i:05d}")
    write_session(fd, "val_tumbler", 0, 2, rng_d)
    with open(os.path.join(fd, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(NAMES) + "\n")
    out_d = os.path.join(tmp, "같은이름")
    r = run(fd, out_d, "--aug", "2", "--synth", "1.0", "--yaml", "--seed", "0", "--preview", "0")
    ad = read_csv(os.path.join(out_d, "aug_sources.csv")) if r.returncode == 0 else []
    names_d = [os.path.basename(x["image"]) for x in ad]
    wrong = 0
    for x in ad:  # 회전 안 한 장의 라벨 = 그 세션 원본 라벨 (다른 세션 것과 섞이지 않았는지)
        if "회전" not in x["transforms"]:
            got = af.read_labels(os.path.join(out_d, "aug", "labels", os.path.splitext(os.path.basename(x["image"]))[0] + ".txt"))
            orig = af.read_labels(os.path.join(fd, x["src_session"], "labels", os.path.splitext(x["src_image"])[0] + ".txt"))
            wrong += [tuple(round(v, 5) for v in a) for a in got] != [tuple(round(v, 5) for v in a) for a in orig]
    check("19 두 세션의 프레임 이름이 같아도(f00000…) 끝까지 돌고 12장 모두 다른 이름 (<세션>__ 접두어), 1:1 검사 통과",
          r.returncode == 0 and len(ad) == 12 and len(set(names_d)) == 12 and len(os.listdir(os.path.join(out_d, "aug", "images"))) == 12
          and all(n.startswith(x["src_session"] + "__f") for n, x in zip(names_d, ad)) and wrong == 0 and "1:1" in r.stdout,
          f"{len(ad)}장, 예: {names_d[0] if names_d else ''}, 라벨이 다른 세션 것인 장 {wrong}")
    check("19 프레임 이름이 세션 이름으로 시작하면 예전 이름 그대로", os.path.basename(aug[0]["image"]) == "train_box_s1_f00000_a1.jpg",
          os.path.basename(aug[0]["image"]))

    # 20. source_bags에 빈 항목 → 멈춤
    fb = os.path.join(tmp, "frames_bags")
    shutil.copytree(frames, fb)
    stops = {}
    for k, v in {"[{}]": [{}], "[]": [], '["x"]': ["x"], '[{"note": "x"}]': [{"note": "x"}], '"bag.db3"': "bag.db3"}.items():
        with open(os.path.join(fb, "val_tumbler", "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"color_intrinsics": INTR, "depth_scale": 0.001, "source_bags": v}, f)
        r = run(fb, os.path.join(tmp, "bags_out"), "--aug", "1")
        stops[k] = r.returncode != 0 and "source_bags" in r.stderr and "val_tumbler" in r.stderr \
            and not os.path.exists(os.path.join(tmp, "bags_out", "aug"))
    check("20 source_bags가 [{}]·[]·문자열 목록·열쇠 없는 항목·문자열이면 멈춤 (aug 폴더 안 만듦)", all(stops.values()), f"{stops}")

    # 21. 밝기 −0.2~+0.3, 대비 ±0.4
    rng_b = np.random.default_rng(3)
    grey = np.full((48, 64, 3), 128, np.uint8)
    bs, cs = [], []
    for _ in range(800):
        for d in af.augment_one(grey, [], rng_b)[2]:
            mm = re.match(r"밝기 ([+-][\d.]+) 대비 ([+-][\d.]+)", d)
            if mm:
                bs.append(float(mm.group(1)))
                cs.append(float(mm.group(2)))
    check("21 B2 밝기는 −0.2~+0.3, 대비는 ±0.4 안 (800번 뽑음)", af.B2_RANGE["bright"] == (-0.2, 0.3) and bs and min(bs) >= -0.2
          and max(bs) <= 0.3 and min(bs) < -0.18 and max(bs) > 0.28 and max(abs(c) for c in cs) <= 0.4,
          f"{len(bs)}번, 밝기 {min(bs):+.2f}~{max(bs):+.2f}, 대비 {min(cs):+.2f}~{max(cs):+.2f}")

    # 22. 평면을 못 찾는 깊이 (점이 한 줄뿐) → 예외 없이 None
    t_ = np.linspace(0, 100, 200)
    try:
        res = af.fit_plane(np.stack([t_, 2 * t_, 3 * t_ + 500], axis=1), np.random.default_rng(0))
        ok22, why22 = res is None, f"{res}"
    except Exception as e:  # noqa: BLE001
        ok22, why22 = False, repr(e)
    check("22 fit_plane: 점이 모두 한 줄이면 예외 없이 None", ok22, why22)

    # 23. --synth > 0인데 재료 0개(예: 모든 세션 persons 없음) → GuardError로 멈추고 data_B3.yaml 안 만듦 (검증 P3-1 / 3-c 인계)
    fn0 = os.path.join(tmp, "frames_nop_all")
    shutil.copytree(frames, fn0)
    for s in ("train_box_s1", "train_mouse_s1", "train_tumbler_s1"):
        shutil.rmtree(os.path.join(fn0, s, "persons"))
    out_n0 = os.path.join(tmp, "재료0")
    r = run(fn0, out_n0, "--aug", "1", "--synth", "1.0", "--yaml", "--seed", "0", "--preview", "0")
    check("23 --synth > 0인데 재료가 0개면 멈춤 (exit!=0, data_B3.yaml 없음, materials.csv는 남음)",
          r.returncode != 0 and "재료가 0개" in r.stderr and not os.path.exists(os.path.join(out_n0, "data_B3.yaml"))
          and os.path.exists(os.path.join(out_n0, "materials.csv")),
          f"exit={r.returncode}, stderr={r.stderr.strip()[:90]}")

    # 24. frame_plane에 persons 박스가 큰 프레임 → persons 제외 시 평면 안쪽 비율 >= 0.5 회복
    img_p, dep_p = make_frame(np.random.default_rng(7), 1, (100, 220, 160, 270))
    # 화면 오른쪽 58%가 울퉁불퉁한 사람 몸통(높이 160~260mm) → 작업대 점 비율 < 0.5
    body_h = 210.0 + 50.0 * np.sin(np.linspace(0, 8, 640 - 260))[None, :] + 30.0 * np.cos(np.linspace(0, 6, 480))[:, None]
    dep_p[:, 260:] = np.round((body_h - CAM_H) / NR[:, 260:]).astype(np.uint16)
    boxes_p = [(1, 100.0, 220.0, 160.0, 270.0)]
    persons_p = [(255.0, 0.0, 640.0, 480.0)]
    pl_no_excl = af.frame_plane(dep_p.astype(np.float32), INTR, boxes_p, np.random.default_rng(0))
    pl_excl = af.frame_plane(dep_p.astype(np.float32), INTR, boxes_p, np.random.default_rng(0), persons=persons_p)
    ang24 = float(np.degrees(np.arccos(np.clip(abs(float(pl_excl[0] @ N_UP)), 0, 1)))) if pl_excl else 99.0
    check("24 frame_plane: 화면 큰 사람 영역 → persons 제외 없으면 안쪽<0.5, persons 제외 시 >=0.5·법선 1°·거리 2mm 안",
          (pl_no_excl is None or pl_no_excl[2] < 0.5) and pl_excl is not None and pl_excl[2] >= 0.5
          and ang24 < 1.0 and abs(pl_excl[1] - CAM_H) < 2.0,
          f"제외 전={pl_no_excl[2] if pl_no_excl else None:.3f}, 제외 후={pl_excl[2] if pl_excl else None:.3f}, "
          f"법선차={ang24:.3f}°, d={pl_excl[1] if pl_excl else 0:.1f}mm")

    # 25. B3 바탕 프레임의 persons 박스와 붙인 물체 박스가 겹치지 않음 (4번 실행 결과의 train_mouse_s1 2·3번)
    p_hit = 0
    for x in syn:
        bp = af.read_persons(frames, x["base_session"], os.path.splitext(x["base_image"])[0], 640, 480) or []
        if not bp:
            continue
        for _, _, _, _, x1, y1, x2, y2 in parse_pastes(x):
            if any(af.boxes_touch((x1, y1, x2, y2), pb) for pb in bp):
                p_hit += 1
    check("25 B3 바탕 프레임의 persons 박스와 붙인 물체 박스가 겹치지 않음", p_hit == 0, f"겹침 {p_hit}건")

    # 26. --paste-z와 --table-erode 적용 시 붙인 바닥 깊이가 범위 안이고, 테두리 침식이 동작함
    out_ze = os.path.join(tmp, "깊이침식")
    r = run(frames, out_ze, "--synth", "1.0", "--paste-z", "620", "760", "--table-erode", "15", "--seed", "0", "--preview", "0")
    sze = read_csv(os.path.join(out_ze, "synth_sources.csv")) if r.returncode == 0 else []
    z_out_rng = 0
    z_seen = []
    for x in sze:
        zmap = af.depth_mm(os.path.join(frames, x["base_session"], "depth", os.path.splitext(x["base_image"])[0] + ".png"),
                           af.load_meta(frames, x["base_session"]))
        for _, _, _, _, x1, y1, x2, y2 in parse_pastes(x):
            zp = af.paste_depth(zmap, min(479, int(y2)), int((x1 + x2) // 2))
            z_seen.append(zp)
            if not (610.0 <= zp <= 770.0):
                z_out_rng += 1
    check("26 --paste-z 620 760 --table-erode 15: 정상 종료, 모든 붙인 바닥 깊이가 지정 범위 안",
          r.returncode == 0 and len(sze) == 18 and len(z_seen) > 0 and z_out_rng == 0 and "바탕 자리 제한" in r.stdout,
          f"{len(sze)}장, 붙임 {len(z_seen)}개, 깊이 {min(z_seen) if z_seen else 0:.0f}~{max(z_seen) if z_seen else 0:.0f}mm, 범위 밖 {z_out_rng}")

    # 27. (3-c 수정 1회차, 비평 P2-2·P2-3) B3 로그에 물체@세션별 재료 수와 "평면 못 찾음 n장"이 남고, 재료 수 합이 materials.csv와 같다
    mze = read_csv(os.path.join(out_ze, "materials.csv")) if r.returncode == 0 else []
    m_line = re.search(r"B3 재료 \(물체@세션별\): (\{.*\})", r.stdout)
    by_ses = eval(m_line.group(1)) if m_line else {}
    p_line = re.search(r"B3 평면 못 찾음 (\d+)장 / 재료 후보 프레임 (\d+)장", r.stdout)
    n_use = sum(1 for x in mze if x["use"] == "1")
    n_np = len({(x["session"], x["image"]) for x in mze if x["why"] == "작업대 평면을 못 찾음"})
    check("27 B3 로그: 물체@세션별 재료 수 합 = materials.csv의 쓴 재료 수, 키는 <물체>@train_ 세션, 평면 못 찾음 장수 = materials.csv",
          bool(by_ses) and sum(by_ses.values()) == n_use and all("@train_" in k for k in by_ses)
          and p_line is not None and int(p_line.group(1)) == n_np,
          f"{by_ses}, 쓴 재료 {n_use}, 평면 못 찾음 {p_line.group(1) if p_line else '?'}장 (csv {n_np})")

    # 28. (3-c 수정 2회차, 기획봇 결정) 위 틈 검사: 라벨 위변이 마스크 위 끝보다 박스 높이의 10% 넘게 위면 그 재료를 뺀다
    fg = os.path.join(tmp, "위틈")
    shutil.copytree(frames, fg)
    tall = sorted(os.listdir(os.path.join(fg, "train_tumbler_s1", "labels")))[:2]
    grown = []
    for k, nm in enumerate(tall):  # 0번: 위로 25% 늘림 (빠져야 함), 1번: 위로 6% 늘림 (남아야 함)
        lp = os.path.join(fg, "train_tumbler_s1", "labels", nm)
        c, x1, y1, x2, y2 = af.yolo_to_px(af.read_labels(lp)[0], 640, 480)
        y1n = y1 - (0.34 if k == 0 else 0.065) * (y2 - y1)  # 늘린 뒤 높이 기준 약 25%, 6%
        af.write_labels(lp, [af.px_to_yolo(c, x1, y1n, x2, y2, 640, 480)])
        grown.append(os.path.splitext(nm)[0])
    out_g = os.path.join(tmp, "위틈_늘림")
    rg = run(fg, out_g, "--synth", "1.0", "--seed", "0", "--preview", "0")
    mg = {os.path.splitext(x["image"])[0]: x for x in read_csv(os.path.join(out_g, "materials.csv"))} if rg.returncode == 0 else {}
    g0, g1 = mg.get(grown[0], {}), mg.get(grown[1], {})
    g_line = re.search(r"B3 위 틈 검사 \(--top-gap-max 0.1\): 위가 잘려 뺀 재료 (\d+)개, 물체별 (\{.*?\})", rg.stdout)
    used_g = set(os.path.splitext(u)[0] for u in re.findall(r"@train_tumbler_s1/(\S+)", " ".join(x["pastes"] for x in read_csv(os.path.join(out_g, "synth_sources.csv"))))) if mg else set()
    out_g0 = os.path.join(tmp, "위틈_끔")
    rg0 = run(fg, out_g0, "--synth", "1.0", "--seed", "0", "--preview", "0", "--top-gap-max", "0")
    mg0 = {os.path.splitext(x["image"])[0]: x for x in read_csv(os.path.join(out_g0, "materials.csv"))} if rg0.returncode == 0 else {}
    check("28 위 틈 검사: 위로 25% 늘린 라벨의 재료는 빠지고(까닭·로그·붙인 물체에 없음), 6% 늘린 것은 남음, --top-gap-max 0이면 둘 다 씀",
          rg.returncode == 0 and g0.get("use") == "0" and g0.get("why", "").startswith("마스크 위 끝이 박스 위변보다 낮음")
          and g1.get("use") == "1" and g_line is not None and int(g_line.group(1)) == 1 and "tumbler" in g_line.group(2)
          and grown[0] not in used_g and "위 틈 검사: 끔" in rg0.stdout and mg0.get(grown[0], {}).get("use") == "1",
          f"25%: use={g0.get('use')} top_gap={g0.get('top_gap')} ({g0.get('why')}), 6%: use={g1.get('use')} top_gap={g1.get('top_gap')}, 로그 {g_line.group(0) if g_line else None}, 끔: use={mg0.get(grown[0], {}).get('use')}")

    # 29. (비평 P2-8·검증 P3-1) 조각 면적: 몸통에 가늘게 붙은 조각만 센다
    body = np.zeros((120, 160), np.uint8)
    cv2.rectangle(body, (20, 20), (99, 109), 255, -1)
    arm = body.copy()
    cv2.rectangle(arm, (100, 60), (139, 64), 255, -1)   # 5px 굵기 40px 길이의 가는 다리
    cv2.rectangle(arm, (140, 50), (155, 75), 255, -1)   # 그 끝의 16x26 조각
    ell = np.zeros((120, 160), np.uint8)
    cv2.ellipse(ell, (80, 60), (50, 35), 20, 0, 360, 255, -1)
    f_body, f_arm, f_ell = af.mask_fragment(body), af.mask_fragment(arm), af.mask_fragment(ell)
    want = 40 * 5 + 16 * 26
    row_ok = all(k in next(iter(mze), {}) for k in ("top_gap", "frag_px", "frag_pct")) if mze else False
    check("29 조각 면적: 깨끗한 네모·타원은 0에 가깝고(2% 안), 가는 다리로 붙은 조각은 넓이대로 셈 (±10%), materials.csv에 top_gap·frag_px·frag_pct 칸",
          f_body <= 0.02 * int((body > 0).sum()) and f_ell <= 0.02 * int((ell > 0).sum()) and abs(f_arm - f_body - want) <= 0.1 * want and row_ok,
          f"네모 {f_body}px, 타원 {f_ell}px, 다리+조각 {f_arm}px (실제 {want}px), 칸 있음 {row_ok}")

    # 30. (기획봇 결정 2026-12-07) --mat-exclude: 이름으로 뺀 프레임은 B3 재료로만 안 쓰고, 나머지 재료와 바탕은 그대로
    out_e0 = os.path.join(tmp, "빼기_없음")
    re0 = run(frames, out_e0, "--synth", "1.0", "--seed", "0", "--preview", "0")
    me0 = {os.path.splitext(x["image"])[0]: x for x in read_csv(os.path.join(out_e0, "materials.csv"))} if re0.returncode == 0 else {}
    used0 = sorted(k for k, x in me0.items() if x["use"] == "1")
    gone0 = sorted(k for k, x in me0.items() if x["use"] == "0")
    pick = used0[:2] + gone0[:1]
    ex_file = os.path.join(tmp, "빼는_목록.txt")
    with open(ex_file, "w", encoding="utf-8") as f:
        f.write("# 눈 확인에서 뺀 재료\n" + "\n".join([pick[0], pick[1] + ".jpg"] + gone0[:1] + ["train_none_s9_f99999"]) + "\n\n")
    out_e = os.path.join(tmp, "빼기_있음")
    ree = run(frames, out_e, "--synth", "1.0", "--seed", "0", "--preview", "0", "--mat-exclude", ex_file)
    mee = {os.path.splitext(x["image"])[0]: x for x in read_csv(os.path.join(out_e, "materials.csv"))} if ree.returncode == 0 else {}
    e_line = re.search(r"B3 이름으로 뺀 재료 \(--mat-exclude \S+ sha1 [0-9a-f]{10}\): 목록 (\d+)개 중 재료에서 뺀 것 (\d+)개 \(물체별 (\{.*?\})\), 다른 까닭으로 이미 빠진 것 (\d+)개, train에 없는 이름 (\d+)개", ree.stdout)
    pasted_e = set(os.path.splitext(u)[0] for u in re.findall(r"@\S+?/(\S+)", " ".join(x["pastes"] for x in read_csv(os.path.join(out_e, "synth_sources.csv"))))) if mee else set()
    bases_e = set(os.path.splitext(x["base_image"])[0] for x in read_csv(os.path.join(out_e, "synth_sources.csv"))) if mee else set()
    bases_0 = set(os.path.splitext(x["base_image"])[0] for x in read_csv(os.path.join(out_e0, "synth_sources.csv"))) if me0 else set()
    same_rest = bool(mee) and all(mee[k] == me0[k] for k in me0 if k not in pick[:2])
    check("30 --mat-exclude: 목록의 재료 2개는 빠지고(까닭·로그·붙인 물체에 없음), 나머지 재료 줄은 그대로, 이미 빠진 1개·없는 이름 1개는 로그에 셈, 옵션 없으면 로그 줄 없음",
          len(pick) == 3 and ree.returncode == 0 and all(mee.get(k, {}).get("use") == "0" and mee[k]["why"].startswith("눈 확인에서 뺌") for k in pick[:2])
          and same_rest and e_line is not None and [int(e_line.group(i)) for i in (1, 2, 4, 5)] == [4, 2, 1, 1]
          and not (set(pick[:2]) & pasted_e) and len(pasted_e) > 0 and "이름으로 뺀 재료" not in re0.stdout
          and sum(x["use"] == "1" for x in mee.values()) == len(used0) - 2 and (len(bases_0) == 0 or len(bases_e) > 0),
          f"뺀 것 {[(k, mee.get(k, {}).get('use'), mee.get(k, {}).get('why')) for k in pick[:2]]}, 나머지 같음 {same_rest}, 로그 {e_line.group(0) if e_line else None}, 쓴 재료 {len(used0)} → {sum(x['use'] == '1' for x in mee.values())}")

    n_ok = sum(ok for _, ok in results)
    print(f"\n{n_ok}/{len(results)} 통과. 미리 보기: {os.path.join(out, 'synth', 'preview')}")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

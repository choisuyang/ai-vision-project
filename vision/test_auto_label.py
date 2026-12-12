"""auto_label.py 가짜 장면 시험: 3D 상자·원기둥을 그린 프레임에서 라벨 박스가 실제 물체 테두리와 맞는지."""
import json, os, shutil, subprocess, sys
import cv2, numpy as np
import test_augment_frames as T
import augment_frames as af

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_frames")
shutil.rmtree(root, ignore_errors=True)
truth = {}
for s, fn, kw in (("train_box_s1", T.render_box, [dict(ax=x, by=y, yaw=a) for x, y, a in ((-80, 260, 0), (0, 300, 30), (90, 340, 60), (40, 240, 15), (-40, 380, 45))]),
                  ("val_tumbler", T.render_cyl, [dict(ax=x, by=y) for x, y in ((-90, 250), (0, 300), (80, 350), (30, 260))])):
    for d in ("images", "depth", "persons", "coco", "hands"):
        os.makedirs(os.path.join(root, s, d))
    json.dump({"color_intrinsics": T.INTR, "depth_scale": 0.001, "source_bags": [{"path": s + ".db3", "sha1": "0" * 39 + s[-1], "recorded_at": "2026-12-06T00:00:0" + s[-1]}]},
              open(os.path.join(root, s, "meta.json"), "w"))
    for i, k in enumerate(kw):
        img, z, hit = fn(**k)
        name = f"{s}_f{i * 7:05d}"
        ys, xs = np.nonzero(hit)
        tb = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        truth[name] = tb
        af.imwrite(os.path.join(root, s, "images", name + ".jpg"), img)
        af.imwrite(os.path.join(root, s, "depth", name + ".png"), z)
        open(os.path.join(root, s, "persons", name + ".txt"), "w").close()
        open(os.path.join(root, s, "hands", name + ".txt"), "w").close()
        with open(os.path.join(root, s, "coco", name + ".txt"), "w") as f:
            if i != 2:  # 한 장은 힌트 없이
                x1, y1, x2, y2 = tb[0] - 6, tb[1] + 5, tb[2] + 8, tb[3] - 4  # 조금 어긋난 COCO 박스
                f.write(f"cup {(x1 + x2) / 2 / 640:.6f} {(y1 + y2) / 2 / 480:.6f} {(x2 - x1) / 640:.6f} {(y2 - y1) / 480:.6f} 0.80\n")
def run(tag, extra, val_every=1):
    """라벨을 다시 만들고 실제 테두리와의 차이를 본다. 돌려주는 값 = 어긋난 장 수. (가짜 val은 4장뿐이라 전부 확정 세트로)"""
    extra = extra + ["--val-every", str(val_every)]
    for s in ("train_box_s1", "val_tumbler"):
        shutil.rmtree(os.path.join(root, s, "labels"), ignore_errors=True)
    r = subprocess.run([sys.executable, "auto_label.py", "--frames", root, "--sheets", os.path.join(root, "_sheets_" + tag), "--write"] + extra, capture_output=True, text=True, encoding="utf-8")
    print(r.stdout[-400:], r.stderr[-1500:])
    bad = 0
    for name, tb in truth.items():
        s = name[:name.rindex("_f")]
        p = os.path.join(root, s, "labels", name + ".txt")
        if not os.path.exists(p):
            print("라벨 없음", name); bad += 1; continue
        c, cx, cy, w, h = map(float, open(p).read().split())
        lb = ((cx - w / 2) * 640, (cy - h / 2) * 480, (cx + w / 2) * 640, (cy + h / 2) * 480)
        err = max(abs(a - b) for a, b in zip(lb, tb))
        ok = err <= 3.5 and int(c) == (1 if "box" in s else 0)
        bad += not ok
        print(tag, name, "cls", int(c), "실제", tuple(int(v) for v in tb), "라벨", tuple(round(v) for v in lb), "최대 오차 px", round(err, 1), "OK" if ok else "FAIL")
    print(tag, "가짜 장면", len(truth), "장 중 어긋난 것", bad)
    return bad


# 1) 띠 없는 이상적인 깊이: 띠 보정을 끄면 테두리와 맞아야 한다
bad1 = run("띠없음", ["--occl-mm", "0"])
# 1-b) val 확정 세트: 간격 2면 val 4장 중 위치 0·2만 라벨 파일이 있고 나머지는 "확인 안 함"
for s in ("train_box_s1", "val_tumbler"):
    shutil.rmtree(os.path.join(root, s, "labels"), ignore_errors=True)
subprocess.run([sys.executable, "auto_label.py", "--frames", root, "--write", "--occl-mm", "0", "--val-every", "2", "--val-min-occl", "0", "--sample", "2"], capture_output=True, text=True, encoding="utf-8")
import csv
rows = list(csv.DictReader(open(os.path.join(root, "labels_check.csv"), encoding="utf-8-sig")))
vl = sorted(os.listdir(os.path.join(root, "val_tumbler", "labels")))
vs = [(r["pos"], r["set"], r["status"]) for r in rows if r["session"] == "val_tumbler"]
tr = [r for r in rows if r["session"] == "train_box_s1"]
ok_val = vl == ["val_tumbler_f00000.txt", "val_tumbler_f00014.txt"] and [v[1] for v in vs] == ["val 확정", "val 확인 안 함"] * 2 and [v[2] for v in vs][1::2] == ["확인 안 함"] * 2
ok_tr = len(os.listdir(os.path.join(root, "train_box_s1", "labels"))) == 5 and sum(r["review"] == "표본" for r in tr) == 2 and all(r["set"] == "train" for r in tr)
print("val 확정 세트 시험:", "OK" if ok_val else "FAIL", vl, vs)
print("train 표본 시험:", "OK" if ok_tr else "FAIL", [(r["pos"], r["review"]) for r in tr])
# 2) 왼쪽 가림 띠를 물체 깊이로 채운 깊이: 식 너비를 다 자르면(비율 1) 테두리로 돌아와야 한다
pl_n, pl_d = None, None
for s in ("train_box_s1", "val_tumbler"):
    for name in [n for n in truth if n.startswith(s)]:
        zp = os.path.join(root, s, "depth", name + ".png")
        z = cv2.imread(zp, cv2.IMREAD_UNCHANGED) if zp.isascii() else af.imread(zp, cv2.IMREAD_UNCHANGED)
        z2 = z.copy()
        zf = z.astype(np.float32)
        bg = np.median(zf, axis=1)  # 줄마다 작업대 깊이 (물체가 줄의 절반을 안 넘음)
        for y in range(z.shape[0]):
            fg = np.nonzero(zf[y] < bg[y] - 8)[0]
            if not len(fg):
                continue
            xl = int(fg[0])
            w = int(round(50.0 * T.INTR["fx"] * (1.0 / zf[y, xl] - 1.0 / bg[y])))
            if w > 0:
                z2[y, max(0, xl - w):xl] = z[y, xl]
        af.imwrite(zp, z2)
bad2 = run("띠채움", ["--occl-frac", "1.0"])
print("끝: 띠없음", bad1, "띠채움", bad2, "val 세트", "OK" if ok_val else "FAIL", "표본", "OK" if ok_tr else "FAIL")

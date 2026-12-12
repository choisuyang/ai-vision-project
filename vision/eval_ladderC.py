#!/usr/bin/env python3
"""사다리 C 정확도: PyTorch(.pt)와 TensorRT 엔진을 사다리 B와 같은 법으로 잰다 (Jetson에서 실행).

eval_ladderB.py(30837e59ee)와 같은 것: val 확정 90장, mAP는 conf 0.001과 0.4 둘 다, 놓침은 conf 0.4로 한 장씩 추론해
"정답과 같은 클래스이고 IoU 0.5 이상인 박스"가 없으면 놓침, 문턱에 걸친 장(점수 0.4±0.05, IoU 0.5±0.02) 세기.
다른 것: 모델을 이름=경로로 받고, 엔진은 입력이 640x640 고정이라 batch 1·rect 끔으로 잰다.
  같은 조건 비교를 위해 .pt도 두 가지로 잰다: PC와 같은 설정(batch 16, rect) / 엔진과 같은 설정(batch 1, 640x640 고정).

쓰기: python3 eval_ladderC.py OUT_DIR 이름=경로[@fixed] ...      (@fixed = 640x640 고정)
"""
import csv, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FR = f"{HERE}/data/frames_20261206_confirmed"
DATA = f"{HERE}/data_B1_jetson.yaml"
NAMES = ["tumbler", "box", "mouse"]
CONF, IOU_HIT = 0.4, 0.5
D_CONF, D_IOU = 0.05, 0.02


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main():
    from ultralytics import YOLO
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    rows = list(csv.DictReader(open(f"{FR}/val_list.csv", encoding="utf-8-sig")))
    assert len(rows) == 90 and sum(r["occluded30"] == "1" for r in rows) == 30
    summ = []
    for spec in sys.argv[2:]:
        name, w = spec.split("=", 1)
        fixed = w.endswith("@fixed") or w.endswith(".engine")
        w = w.replace("@fixed", "")
        model = YOLO(w, task="detect")
        s = {"run": name, "weights": os.path.relpath(w, HERE), "sha1": sha1(w), "input": "640x640 fixed, batch 1" if fixed else "rect, batch 16"}
        vkw = dict(batch=1, rect=False) if fixed else dict(batch=16)
        pkw = dict(rect=False) if fixed and w.endswith(".pt") else {}
        for tag, conf in (("", 0.001), ("_conf04", CONF)):
            m = model.val(data=DATA, split="val", imgsz=640, conf=conf, workers=0, plots=False, verbose=False, device=0,
                          project=f"{out}/val", name=f"{name}{tag}", exist_ok=True, **vkw)
            b = m.box
            s[f"mAP50{tag}"] = float(b.map50)
            s[f"mAP50_95{tag}"] = float(b.map)
            s[f"P{tag}"], s[f"R{tag}"] = float(b.mp), float(b.mr)
            for k, ci in enumerate(b.ap_class_index):
                s[f"AP50_{NAMES[ci]}{tag}"] = float(b.ap50[k])
                s[f"AP50_95_{NAMES[ci]}{tag}"] = float(b.ap[k])
        per = []
        for r in rows:
            gt = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
            ci = NAMES.index(r["class"])
            img = f"{FR}/{r['session']}/images/{r['name']}.jpg"
            bx = model.predict(img, imgsz=640, conf=CONF, verbose=False, device=0, **pkw)[0].boxes
            best_iou, best_conf, n_same, n_other = 0.0, 0.0, 0, 0
            for xyxy, c, cf in zip(bx.xyxy.tolist(), bx.cls.tolist(), bx.conf.tolist()):
                if int(c) != ci:
                    n_other += 1
                    continue
                n_same += 1
                v = iou(gt, xyxy)
                if v > best_iou:
                    best_iou, best_conf = v, cf
            hit = int(best_iou >= IOU_HIT)
            lo = model.predict(img, imgsz=640, conf=0.3, verbose=False, device=0, **pkw)[0].boxes
            same = [(iou(gt, b), cf) for b, c, cf in zip(lo.xyxy.tolist(), lo.cls.tolist(), lo.conf.tolist()) if int(c) == ci]
            hit_lo = int(any(v >= IOU_HIT - D_IOU and cf >= CONF - D_CONF for v, cf in same))
            hit_hi = int(any(v >= IOU_HIT + D_IOU and cf >= CONF + D_CONF for v, cf in same))
            per.append({"session": r["session"], "name": r["name"], "class": r["class"], "occluded30": r["occluded30"],
                        "hit": hit, "best_iou": round(best_iou, 3), "best_conf": round(best_conf, 3),
                        "n_same_class": n_same, "n_other_class": n_other,
                        "hit_loose": hit_lo, "hit_strict": hit_hi, "near": int(hit_lo != hit_hi),
                        "same_class_conf03": " ".join(f"{cf:.3f}@{v:.3f}" for v, cf in sorted(same, key=lambda x: -x[1]))})
        with open(f"{out}/ladderC_{name}_per_frame.csv", "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=list(per[0].keys()))
            wr.writeheader()
            wr.writerows(per)
        s["miss90"] = sum(1 - p["hit"] for p in per)
        s["miss_occ30"] = sum(1 - p["hit"] for p in per if p["occluded30"] == "1")
        for c in NAMES:
            s[f"miss90_{c}"] = sum(1 - p["hit"] for p in per if p["class"] == c)
            s[f"miss_occ30_{c}"] = sum(1 - p["hit"] for p in per if p["class"] == c and p["occluded30"] == "1")
        s["near90"] = sum(p["near"] for p in per)
        s["near_occ30"] = sum(p["near"] for p in per if p["occluded30"] == "1")
        s["missed_names"] = " ".join(p["name"] for p in per if not p["hit"])
        s["other_class_boxes90"] = sum(p["n_other_class"] for p in per)
        s["extra_same_class90"] = sum(max(0, p["n_same_class"] - 1) for p in per)
        summ.append(s)
        print(json.dumps(s, ensure_ascii=False), flush=True)
    keys = []
    for s in summ:
        keys += [k for k in s if k not in keys]
    with open(f"{out}/ladderC_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(summ)


if __name__ == "__main__":
    main()

"""사다리 B 평가: 세 판 last.pt를 같은 조건으로 잰다.

1) val 확정 90장 mAP50, mAP50-95 (전체·물체별). Ultralytics val 기본(conf 0.001)과 conf 0.4 둘 다.
2) 놓침: conf 0.4, imgsz 640으로 한 장씩 추론해서 "정답과 같은 클래스이고 IoU 0.5 이상인 박스"가
   하나도 없으면 놓침. val 90장 전체와 학습 전에 고정한 손 가림 30장(val_list.csv의 occluded30=1)을 센다.

3) 12-08 더함 — 문턱에 걸친 장: conf 0.3으로 한 번 더 추론해서, 느슨한 문턱(점수 0.35, IoU 0.48)과
   빡빡한 문턱(점수 0.45, IoU 0.52)에서 맞음/놓침이 갈리는 장을 near=1로 적는다 (점수 0.4±0.05, IoU 0.5±0.02).
   1)·2)의 숫자는 그대로다.

쓰기: python eval_ladderB.py OUT_DIR [B1 B2 B3 ...]   (환경 변수 LADDERB_DEVICE=cpu면 CPU로)
"""
import csv, hashlib, json, os, sys

FR = "D:/AI 비전 프로젝트/datasets/frames_20261206_confirmed"
DATA = "D:/AI 비전 프로젝트/datasets/frames_20261206_confirmed_more_excl22"
PROJECT = "D:/AI 비전 프로젝트/runs/ladderB"
NAMES = ["tumbler", "box", "mouse"]
CONF, IOU_HIT = 0.4, 0.5
D_CONF, D_IOU = 0.05, 0.02
DEV = os.environ.get("LADDERB_DEVICE") or None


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
    runs = sys.argv[2:] or ["B1", "B2", "B3"]
    os.makedirs(out, exist_ok=True)
    rows = list(csv.DictReader(open(f"{FR}/val_list.csv", encoding="utf-8-sig")))
    assert len(rows) == 90 and sum(r["occluded30"] == "1" for r in rows) == 30
    summ = []
    for name in runs:
        w = f"{PROJECT}/{name}/weights/last.pt"
        model = YOLO(w)
        s = {"run": name, "last_sha1": sha1(w)}
        for tag, conf in (("", 0.001), ("_conf04", CONF)):
            m = model.val(data=f"{DATA}/data_B1.yaml", split="val", imgsz=640, batch=16, conf=conf,
                          workers=0, plots=False, verbose=False, device=DEV, project=f"{PROJECT}/eval", name=f"{name}{tag}", exist_ok=True)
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
            res = model.predict(f"{FR}/{r['session']}/images/{r['name']}.jpg", imgsz=640, conf=CONF, verbose=False, device=DEV)[0]
            bx = res.boxes
            best_iou, best_conf, n_same, n_other, hit = 0.0, 0.0, 0, 0, 0
            for xyxy, c, cf in zip(bx.xyxy.tolist(), bx.cls.tolist(), bx.conf.tolist()):
                if int(c) != ci:
                    n_other += 1
                    continue
                n_same += 1
                v = iou(gt, xyxy)
                if v > best_iou:
                    best_iou, best_conf = v, cf
            hit = int(best_iou >= IOU_HIT)
            lo = model.predict(f"{FR}/{r['session']}/images/{r['name']}.jpg", imgsz=640, conf=0.3, verbose=False, device=DEV)[0].boxes
            same = [(iou(gt, b), cf) for b, c, cf in zip(lo.xyxy.tolist(), lo.cls.tolist(), lo.conf.tolist()) if int(c) == ci]
            hit_lo = int(any(v >= IOU_HIT - D_IOU and cf >= CONF - D_CONF for v, cf in same))
            hit_hi = int(any(v >= IOU_HIT + D_IOU and cf >= CONF + D_CONF for v, cf in same))
            hit_chk = int(any(v >= IOU_HIT and cf >= CONF for v, cf in same))
            assert hit_chk == hit, (r["name"], hit, same)
            per.append({"session": r["session"], "name": r["name"], "class": r["class"], "occluded30": r["occluded30"],
                        "hit": hit, "best_iou": round(best_iou, 3), "best_conf": round(best_conf, 3),
                        "n_same_class": n_same, "n_other_class": n_other,
                        "hit_loose": hit_lo, "hit_strict": hit_hi, "near": int(hit_lo != hit_hi),
                        "same_class_conf03": " ".join(f"{cf:.3f}@{v:.3f}" for v, cf in sorted(same, key=lambda x: -x[1]))})
        with open(f"{out}/ladderB_{name}_per_frame.csv", "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=list(per[0].keys()))
            wr.writeheader()
            wr.writerows(per)
        s["miss90"] = sum(1 - p["hit"] for p in per)
        s["miss_occ30"] = sum(1 - p["hit"] for p in per if p["occluded30"] == "1")
        for c in NAMES:
            s[f"miss90_{c}"] = sum(1 - p["hit"] for p in per if p["class"] == c)
            s[f"miss_occ30_{c}"] = sum(1 - p["hit"] for p in per if p["class"] == c and p["occluded30"] == "1")
            s[f"n_occ30_{c}"] = sum(1 for p in per if p["class"] == c and p["occluded30"] == "1")
        s["near90"] = sum(p["near"] for p in per)
        s["near_occ30"] = sum(p["near"] for p in per if p["occluded30"] == "1")
        s["miss_occ30_loose"] = sum(1 - p["hit_loose"] for p in per if p["occluded30"] == "1")
        s["miss_occ30_strict"] = sum(1 - p["hit_strict"] for p in per if p["occluded30"] == "1")
        s["miss90_loose"] = sum(1 - p["hit_loose"] for p in per)
        s["miss90_strict"] = sum(1 - p["hit_strict"] for p in per)
        s["other_class_boxes90"] = sum(p["n_other_class"] for p in per)
        s["extra_same_class90"] = sum(max(0, p["n_same_class"] - 1) for p in per)
        ti = f"{PROJECT}/{name}/train_info.json"
        if os.path.exists(ti):
            s["train_sec"] = json.load(open(ti, encoding="utf-8"))["train_sec"]
        summ.append(s)
        print(json.dumps(s, ensure_ascii=False), flush=True)
    keys = []
    for s in summ:
        keys += [k for k in s if k not in keys]
    with open(f"{out}/ladderB_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(summ)


if __name__ == "__main__":
    main()

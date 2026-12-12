#!/usr/bin/env python3
"""사다리 C: 확정 가중치(B1 seed 0 last.pt)로 TensorRT FP16·INT8 엔진을 만든다 (Jetson에서 실행).

- Ultralytics export(format=engine) 그대로. 다만 simplify=False (기본 True는 onnxslim·onnxruntime을 더 깔아야 해서 뺌).
- INT8 보정은 학습 이미지 518장만 (data_B1_calib.yaml: train·val 둘 다 학습 폴더, split=train). val 90장은 쓰지 않는다.
- 엔진은 새 폴더 fp16/, int8/ 에 만든다 (.pt 사본 옆에 생김). 있는 파일은 덮지 않는다.
쓰기: YOLO_AUTOINSTALL=false python3 export_engines.py fp16|int8
"""
import hashlib, json, os, shutil, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
FR = f"{HERE}/data/frames_20261206_confirmed"
TRAIN = ["train_box_s1", "train_box_s2", "train_mouse_s1", "train_mouse_s2", "train_tumbler_s1", "train_tumbler_s2"]
VAL = ["val_box", "val_mouse", "val_tumbler"]
NAMES = ["tumbler", "box", "mouse"]


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_yaml(path, train, val, head):
    if os.path.exists(path):
        return
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {head}\ntrain:\n" + "".join(f'  - "{FR}/{s}/images"\n' for s in train)
                + "val:\n" + "".join(f'  - "{FR}/{s}/images"\n' for s in val)
                + "names:\n" + "".join(f'  {i}: "{n}"\n' for i, n in enumerate(NAMES)))


def main():
    kind = sys.argv[1]
    write_yaml(f"{HERE}/data_B1_jetson.yaml", TRAIN, VAL, "사다리 C 평가용: PC data_B1.yaml과 같은 목록, 경로만 Jetson")
    write_yaml(f"{HERE}/data_B1_calib.yaml", TRAIN, TRAIN, "사다리 C INT8 보정용: train·val 둘 다 학습 이미지 518장 (val 90장 없음)")
    d = f"{HERE}/{kind}"
    os.makedirs(d, exist_ok=False)
    pt = f"{d}/B1_s0_last.pt"
    shutil.copyfile(f"{HERE}/weights/B1_s0_last.pt", pt)
    from ultralytics import YOLO
    kw = dict(format="engine", imgsz=640, device=0, simplify=False)
    if kind == "fp16":
        kw.update(half=True)
    else:
        kw.update(int8=True, data=f"{HERE}/data_B1_calib.yaml", split="train")
    t0 = time.time()
    out = YOLO(pt).export(**kw)
    info = {"kind": kind, "kwargs": {k: str(v) for k, v in kw.items()}, "engine": str(out), "build_sec": round(time.time() - t0, 1),
            "pt_sha1": sha1(pt), "engine_sha1": sha1(str(out)), "engine_bytes": os.path.getsize(str(out)),
            "files": {f: os.path.getsize(f"{d}/{f}") for f in sorted(os.listdir(d))}}
    json.dump(info, open(f"{d}/export_info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()

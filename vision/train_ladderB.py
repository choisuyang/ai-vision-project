"""사다리 B 학습 (B1 실제만 / B2 +증강 / B3 +합성). PC에서 돌린다.

공통 조건 (01 기획/개선 사다리.md): yolo11n, imgsz 640, epochs 100 고정, 같은 seed,
Ultralytics 기본 온라인 증강 그대로, 비교는 last.pt.
바꾸는 것은 data yaml 하나뿐이다.

12-08 더함: B3p = B1 + 합성(증강 없음), 이름 뒤 _s1은 seed 1 (예: B1_s1, B3p_s0).
이름에 _s가 없으면 seed 0이고 결과 폴더 이름도 그대로다 (B1, B2, B3은 12-07 판).

쓰기: python train_ladderB.py [B1 B2 B3 | B3p_s0 B1_s1 B3p_s1]
"""
import json, os, sys, time, hashlib

DATA = "D:/AI 비전 프로젝트/datasets/frames_20261206_confirmed_more_excl22"
WEIGHTS = "D:/AI 비전 프로젝트/models/yolo11n.pt"
PROJECT = "D:/AI 비전 프로젝트/runs/ladderB"
SEED = 0
EPOCHS = 100


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    from ultralytics import YOLO
    import ultralytics, torch
    runs = sys.argv[1:] or ["B1", "B2", "B3"]
    print("ultralytics", ultralytics.__version__, "torch", torch.__version__,
          torch.cuda.get_device_name(0), flush=True)
    print("weights sha1", sha1(WEIGHTS), flush=True)
    for name in runs:
        base, _, sd = name.partition("_s")
        seed = int(sd) if sd else SEED
        out = f"{PROJECT}/{name}"
        if os.path.exists(out):
            print(f"[{name}] 결과 폴더가 이미 있어 건너뜀: {out}", flush=True)
            continue
        t0 = time.time()
        print(f"[{name}] 시작 {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        model = YOLO(WEIGHTS)
        model.train(data=f"{DATA}/data_{base}.yaml", epochs=EPOCHS, imgsz=640, seed=seed,
                    deterministic=True, batch=16, workers=4, amp=False,
                    project=PROJECT, name=name, exist_ok=False, plots=False)
        dt = time.time() - t0
        last = f"{out}/weights/last.pt"
        info = {"run": name, "data": f"data_{base}.yaml", "epochs": EPOCHS, "seed": seed,
                "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
                "end": time.strftime("%Y-%m-%d %H:%M:%S"), "train_sec": round(dt, 1),
                "last_sha1": sha1(last), "best_sha1": sha1(f"{out}/weights/best.pt")}
        json.dump(info, open(f"{out}/train_info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[{name}] 끝 {info['end']} {dt/60:.1f}분 last {info['last_sha1']}", flush=True)
    open(f"{PROJECT}/ALL_DONE_{'_'.join(runs)}.txt", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()

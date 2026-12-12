#!/usr/bin/env python3
"""감싸 쥐기 수정 전후 비교용 재생 도구 (녹화 읽기만).

잠근 eval_f45.py의 eval_one()을 그대로 불러 쓴다. 다른 점은 둘뿐이다.
  - 녹화마다 그 녹화의 .json에 든 f0_plane을 평면으로 쓴다 (없으면 목록의 평면 파일, 그것도 없으면 eval_one 기본).
  - 프레임마다 손끝 다섯 개의 상태를 jsonl로 더 남긴다 (원인 확인용).

쓰기: python3 grip_run.py --lib <f45.py·eval_f45.py가 있는 폴더> --list list.txt --out <폴더>
list.txt 한 줄: <이름> <bag.db3> <대상 클래스> [평면.json]
"""
import argparse
import csv
import json
import os
import sys
import types

import numpy as np

DIAG = []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lib", required=True)
    p.add_argument("--list", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=os.path.expanduser("~/vision/ladderC/fp16/B1_s0_last.engine"))
    p.add_argument("--hand-every", type=int, default=2)
    p.add_argument("--realtime", action="store_true", help="실제 녹화 속도로 재생 (프레임을 버림, 실시간 흉내)")
    a = p.parse_args()

    sys.path.insert(0, os.path.abspath(a.lib))
    import eval_f45
    import f45
    import pos3d

    assert os.path.dirname(os.path.abspath(f45.__file__)) == os.path.abspath(a.lib), f45.__file__

    _orig_step = f45.F5StateMachine.step


    def _step(self, *args, **kw):
        out = _orig_step(self, *args, **kw)
        h = out["hand"]
        row = {"state": out["state"], "pend": (self.pend or {}).get("state"), "hand": None,
               "lift": out["obj_lift_mm"], "vis": out["obj_visible"]}
        if h:
            row["hand"] = {
                "pinch": h["pinch_mm"], "contact": h["contact"], "both_out": h["both_out"],
                "d3": h["d3_mm"], "idx_d3": h["index_d3_mm"], "thumb_3d": h["thumb_3d"], "index_3d": h["index_3d"],
                "tips": {str(k): [v["status"], int(v["in_box"]), int(v["in_reach"]), v["z_mm"], v["u"], v["v"]] for k, v in h["tips"].items()},
                "extra": {k: h[k] for k in h if k.startswith("wrap_")},
            }
        if self.ref:
            row["ref"] = [round(self.ref["z"], 1), round(self.ref["thick"], 1), round(self.ref["width"], 1)]
            row["box"] = [round(x, 1) for x in (self.track_box or self.ref["box"])]
        DIAG.append(row)
        return out


    f45.F5StateMachine.step = _step

    os.makedirs(a.out, exist_ok=True)
    args = types.SimpleNamespace(mode="E2", hand_every=a.hand_every, realtime=a.realtime, filters=False, imgsz=640, conf=0.4, complexity=0)

    from ultralytics import YOLO

    model = YOLO(a.model, task="detect")
    for _ in range(3):
        model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=640, conf=0.4, verbose=False)
    worker = f45.HandWorker(legacy_dir=os.path.join(os.path.expanduser("~/vision"), ".mp_legacy"), complexity=0)

    summ_all = []
    log = open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8")
    log.write(f"f45.py={pos3d.file_sha1(f45.__file__)} eval_f45.py={pos3d.file_sha1(eval_f45.__file__)} model={a.model} hand_every={a.hand_every}\n")
    try:
        for line in open(a.list, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            name, bag, cls = parts[0], os.path.expanduser(parts[1]), parts[2]
            cls = None if cls == "-" else cls
            plane, plane_src = None, "녹화 첫 0.5초로 맞춤"
            meta = os.path.splitext(bag)[0] + ".json"
            if len(parts) > 3:
                plane, plane_src = json.load(open(os.path.expanduser(parts[3]), encoding="utf-8")), parts[3]
            elif os.path.exists(meta):
                m = json.load(open(meta, encoding="utf-8"))
                if m.get("f0_plane"):
                    plane, plane_src = m["f0_plane"], "녹화 .json의 f0_plane"
            del DIAG[:]
            summ, frows, trans, evs, reacqs = eval_f45.eval_one(bag, cls, model, worker, plane, args, None)
            summ["name"], summ["plane_src"] = name, plane_src
            t0 = frows[0]["cam_ts_ms"] if frows else 0.0
            for tr in trans:
                tr["rel_s"] = round((tr["cam_ts_ms"] - t0) / 1000.0, 3)
                tr["confirm_rel_s"] = round((tr["confirm_cam_ts_ms"] - t0) / 1000.0, 3)
            summ_all.append(summ)
            with open(os.path.join(a.out, name + "_frames.csv"), "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(frows[0].keys()))
                w.writeheader()
                w.writerows(frows)
            json.dump({"transitions": trans, "events": evs, "reacquire": reacqs, "summary": summ},
                      open(os.path.join(a.out, name + "_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
            with open(os.path.join(a.out, name + "_diag.jsonl"), "w", encoding="utf-8") as f:
                for fr, d in zip(frows, DIAG):
                    d["frame"], d["rel_s"], d["hand_new"] = fr["frame"], round((fr["cam_ts_ms"] - t0) / 1000.0, 3), int(fr["hand_age"] == 0)
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
            seq = " ".join(f"{tr['to']}@{tr['rel_s']}" for tr in trans)
            txt = f"{name} cls={cls} frames={summ['frames']} hand={summ['hand_det_pct']}% ref={summ['ref_frames']} | {seq}"
            print(txt, flush=True)
            log.write(txt + "\n")
            log.flush()
    finally:
        worker.close()
    json.dump(summ_all, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""웹 화면에서 .db3 녹화를 켰을 때와 껐을 때 FPS·처리 시간 비교 (사다리 C rec_fps_test.py와 같은 순서, 녹화 이름만 인자).
순서: 끔 30초 → 녹화 30초(이름에 test) → 끔 30초.   쓰기: python3 rec_fps_test30.py OUT.csv NAME
"""
import csv, json, sys, time, urllib.request
U = "http://192.168.55.1:8080"
NAME = sys.argv[2]
assert "test" in NAME
def get():
    return json.load(urllib.request.urlopen(U + "/api/status", timeout=3))
def post(path, d):
    r = urllib.request.Request(U + path, json.dumps(d).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=5))
rows = []
def sample(phase, secs):
    t0 = time.time()
    while time.time() - t0 < secs:
        s = get(); p = s.get("perf") or {}
        rows.append({"t": round(time.time(), 2), "phase": phase, "fps": s.get("fps"), "recording": bool(s.get("recording")),
                     "proc_ms": p.get("proc_ms"), "yolo_ms": p.get("yolo_ms"), "latency_ms": p.get("latency_ms"), "last_frame_age_s": s.get("last_frame_age_s")})
        time.sleep(0.5)
s = get()
assert s["camera_open"] and not s["recording"], "카메라가 닫혀 있거나 이미 녹화 중"
print("status", json.dumps({"usb": s["camera"]["usb"], "cam_fps": s["camera"]["fps"], "fps": s["fps"], "model": s["model"], "runtime": s["runtime"], "step": s["step"], "power": s["power"]}, ensure_ascii=False))
sample("off_before", 30)
print(post("/api/record", {"name": NAME, "mode": "single", "seconds": 30, "countdown": 0,
                           "note": "test: 녹화 켜고/끄고 FPS 영향 확인 (클로드 프로그래머, 30fps 전환)"}))
t0 = time.time()
while not get().get("recording") and time.time() - t0 < 10:
    time.sleep(0.1)
sample("rec_on", 29)
t0 = time.time()
while get().get("recording") and time.time() - t0 < 30:
    time.sleep(0.5)
time.sleep(5)
sample("off_after", 30)
s = get()
print("last_recording", json.dumps(s.get("last_recording"), ensure_ascii=False)[:800])
with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import statistics as st
for ph in ("off_before", "rec_on", "off_after"):
    r = [x for x in rows if x["phase"] == ph and x["fps"] is not None]
    f = [x["fps"] for x in r]; pm = [x["proc_ms"] for x in r if x["proc_ms"] is not None]; lm = [x["latency_ms"] for x in r if x["latency_ms"] is not None]
    print(ph, "n", len(r), "rec flag true", sum(x["recording"] for x in r), "fps mean %.2f min %.2f max %.2f" % (st.mean(f), min(f), max(f)),
          "proc_ms median %.1f" % st.median(pm), "latency_ms median %.1f max %.1f" % (st.median(lm), max(lm)))

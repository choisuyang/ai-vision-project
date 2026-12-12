#!/usr/bin/env python3
"""사다리 D(잡는 방향) 촬영을 웹 화면 녹화로 차례대로 자동 진행한다 (PC나 Jetson에서 실행, 버튼을 누르지 않아도 됨).

  python shoot_d.py all            빈 작업대 → 상자 10번 → 세운 텀블러 (약 5분)
  python shoot_d.py empty|box|box2|tumbler|mouse [--takes 10]   한 묶음만 (다시 찍을 때. points 방식이라 다음 번호로 이어 붙는다)
  python shoot_d.py grasp [--objects box,mouse] [--takes 2]   잡기 녹화 (웹 화면 대본 grasp45, 45초 × 물체마다 2판)
  python shoot_d.py test           시험 (이름에 test, 2초씩 한 번 + 지점 방식 두 번)

주인이 할 일: 웹 화면(http://192.168.55.1:8080) 컬러 화면 오른쪽 위를 본다.
  주황 "REC starts in Ns" = 준비 시간 (물체를 놓거나 조금 돌리고 손을 화면 밖으로)  /  빨강 "REC" = 찍는 중 (가만히)
녹화: 15fps, 압축 켬 (웹 화면을 --fps 15 --rec-compress 로 띄운 상태여야 한다. 시작할 때 확인하고 아니면 멈춘다).
파일: bags/<날짜>_d_empty/d_empty.db3, bags/<날짜>_d_box/P01~P10.db3, bags/<날짜>_d_tumbler/d_tumbler.db3, (선택) bags/<날짜>_d_mouse/P01~P10.db3
"""
import argparse, csv, datetime as dt, json, os, sys, time, urllib.request

U = "http://192.168.55.1:8080"


def get():
    return json.load(urllib.request.urlopen(U + "/api/status", timeout=5))


def post(path, d):
    r = urllib.request.Request(U + path, json.dumps(dict(d, by="촬영 스크립트 shoot_d.py")).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=5))


def notice(text, seconds=40):
    """웹 화면 컬러 그림 위에 지금 할 일을 크게 띄운다 (옛 웹 화면이면 조용히 넘어감)."""
    try:
        post("/api/notice", {"text": text, "seconds": seconds})
    except Exception:
        pass


def say(t):
    print(f"[{dt.datetime.now():%H:%M:%S}] {t}", flush=True)


def take(name, mode, seconds, countdown, note, rows, label, script=None, retries=2):
    """한 판. 누가 멈춤을 눌러 끊기면 10초 쉬고 같은 판을 다시 찍는다 (retries번까지). 끊긴 파일은 그대로 남는다(지점 방식이면 번호를 하나 씀)."""
    for k in range(retries + 1):
        if take1(name, mode, seconds, countdown if k == 0 else max(countdown, 10), note + (f" (멈춤으로 끊겨 다시 찍음 {k}번째)" if k else ""), rows, label + (f" 다시 {k}" if k else ""), script):
            return True
        if k < retries:
            say(f"   → 10초 뒤 같은 판을 다시 찍습니다 ({k + 1}/{retries}). 웹 화면 버튼은 누르지 마세요")
            time.sleep(10)
    return False


def take1(name, mode, seconds, countdown, note, rows, label, script=None):
    """녹화 한 판. 끝나고 파일 확인까지 기다린다."""
    say(f"{label}: 준비 {countdown:.0f}초 → 녹화 {seconds:.0f}초")
    if countdown > 15:  # 웹 화면 카운트다운은 최대 15초 → 나머지는 먼저 기다린다
        time.sleep(countdown - 15); countdown = 15
    post("/api/record", {"name": name, "mode": mode, "seconds": seconds, "countdown": countdown, "note": note, "script": script})
    t0 = time.time(); seen = False; fn = None; gone = None
    while time.time() - t0 < countdown + seconds + 40:
        s = get(); r = s.get("recording")
        if r:
            seen = True; fn = r["file"]
            if r["phase"] == "countdown":
                print(f"\r   준비 {r['countdown_left']:.0f}초 남음   ", end="", flush=True)
            elif r["phase"] == "recording":
                print(f"\r   ● 찍는 중 {r['elapsed']:.1f}/{seconds:.0f}초   ", end="", flush=True)
        elif seen:
            lr = s.get("last_recording")
            mine = bool(lr) and lr.get("file") == fn
            if not mine:  # 아직 마지막 녹화가 안 바뀜: 5초까지 기다려 보고, 그래도 아니면 시작 전에 멈춘 것
                gone = gone or time.time()
                if time.time() - gone < 5:
                    time.sleep(0.25); continue
            if not mine or lr.get("stopped_by") != "길이 끝 (자동 종료)":  # 누가 멈춤을 눌렀거나 시작 전에 끝남
                print(); say(f"   중간에 멈췄습니다 (자동 종료가 아님). 웹 화면 알림: {s.get('message')} / 마지막 파일: {lr and lr.get('file')} {lr and lr.get('stopped_by')}")
                rows.append({"label": label + " (끊김, 쓰지 않음)", "file": fn if mine else None, "frames": lr.get("frames") if mine else None, "duration_s": lr.get("duration") if mine else None,
                             "size_mb": None, "stopped_by": (lr.get("stopped_by") if mine else "시작 전에 멈춤"), "at": dt.datetime.now().isoformat(timespec="seconds")})
                return False
            if lr and lr.get("frames") is not None:
                print()
                rows.append({"label": label, "file": lr["file"], "frames": lr["frames"], "duration_s": lr["duration"], "size_mb": lr.get("size_mb"),
                             "stopped_by": lr["stopped_by"], "at": dt.datetime.now().isoformat(timespec="seconds")})
                say(f"   끝: {lr['file']} {lr['frames']}프레임 {lr['duration']}초")
                return True
            if lr and lr.get("error"):
                print(); say(f"   파일 확인 실패: {lr['error']}"); return False
        time.sleep(0.25)
    print(); say(f"   시간 안에 끝나지 않음. 웹 화면 알림: {get().get('message')}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["all", "empty", "empty2", "box", "box2", "tumbler", "mouse", "grasp", "test"])
    ap.add_argument("--objects", default="box,mouse", help="grasp: 잡기 녹화할 물체 (쉼표)")
    ap.add_argument("--takes", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--first", type=float, default=15.0, help="묶음 첫 판의 준비 시간(초, 최대 15) + --swap 초를 먼저 기다림")
    ap.add_argument("--swap", type=float, default=15.0, help="물체를 바꿔 놓는 시간(초). 화면에 표시 없이 기다린 뒤 준비 카운트다운")
    ap.add_argument("--between", type=float, default=8.0, help="상자를 돌리는 준비 시간(초)")
    ap.add_argument("--log", default="shoot_d_log.csv")
    a = ap.parse_args()
    if a.what == "mouse":  # 12-08 주인 요청: 마우스 방향 묶음 앞의 바꾸는 시간을 40초 이상으로
        a.swap = max(a.swap, 40.0)
    s = get()
    cam = s.get("camera") or {}
    say(f"웹 화면: usb {cam.get('usb')}, 카메라 {cam.get('fps')}fps, 모델 {s.get('model')}, 압축 녹화 {s.get('rec_compress')}, 평면 {'있음' if s.get('plane') else '없음'}, 디스크 {s.get('disk_free_gb')}GB")
    if not s.get("camera_open") or s.get("recording"):
        sys.exit("카메라가 닫혀 있거나 이미 녹화 중입니다")
    if a.what != "test" and (cam.get("fps") != 15 or not s.get("rec_compress")):
        sys.exit("판정 녹화는 15fps·압축 켬입니다. 웹 화면을 ./start_dashboard.sh --fps 15 --rec-compress 로 다시 띄우세요")
    note = "사다리 D 각도 촬영 (12-08, 15fps 압축 켬, 각도기 없이 조금씩 돌림. 정답은 사람 표시)"
    rows = []; ok = True
    if a.what == "test":
        ok = take("test_shoot_d", "single", 2, 3, "test: shoot_d.py 시험", rows, "시험", retries=0)
        for k in (1, 2):
            ok = ok and take("test_shoot_d_pts", "points", 2, 3, "test: shoot_d.py 시험 (지점 방식)", rows, f"시험 지점 {k}/2")
    if a.what in ("all", "empty", "empty2") and ok:
        say("① 빈 작업대: 작업대 위 물건을 모두 치우고 손을 빼세요")
        notice("작업대 비우기 → 손 빼기", a.first + 5)
        ok = take("d_empty2" if a.what == "empty2" else "d_empty", "single", 3, a.first, note + " — 빈 작업대 (F0 평면)", rows, "빈 작업대")
    for obj, kor in (("box", "상자"), ("box2", "새 상자 (D3 독립 확인)"), ("mouse", "마우스")):
        if a.what in (("all", obj) if obj == "box" else (obj,)) and ok:
            say(f"② {kor}: 작업대 가운데에 놓고 손을 빼세요. 그다음부터는 준비 시간마다 약 18도(시계 5분 눈금 3칸)씩 같은 쪽으로 돌립니다")
            short = "마우스" if obj == "mouse" else "상자"
            notice(f"{short} 놓기 → 손 빼기", a.swap + a.first + 5)
            time.sleep(a.swap)
            for k in range(1, a.takes + 1):
                if k > 1:
                    notice(f"{short} 조금 돌리기 ({k}/{a.takes}) → 손 빼기", a.between + 5)
                ok = take(f"d_{obj}", "points", a.seconds, a.first if k == 1 else a.between, note + f" — {kor} {k}번째 방향", rows, f"{kor} {k}/{a.takes}")
                if not ok:
                    break
    if a.what == "grasp":  # 잡기 녹화: 웹 화면 대본 grasp45 (45초, 5번: 잡아 들기 4초 → 내려놓고 손 빼기 3초 → 손 밖 2초)
        gt = a.takes if "--takes" in sys.argv else 2
        for obj in a.objects.split(","):
            for k in range(1, gt + 1):
                if not ok:
                    break
                say(f"잡기 {obj} {k}/{gt}: 물체를 작업대 가운데에 놓고 손을 빼세요. 화면 지시문대로 5번 잡습니다")
                short = "마우스" if obj == "mouse" else "상자"
                notice(f"{short} 놓기 → 손 빼기 (잡기 {k}/{gt})", (a.swap if k == 1 else 0) + (a.first if k == 1 else a.between) + 5)
                if k == 1:
                    time.sleep(a.swap)
                ok = take(f"grasp_{obj}", "single", 45, a.first if k == 1 else a.between,
                          f"잡기 녹화 grasp45 (12-08, 15fps 압축 켬, F5 기준 맞추기용) — {obj} {k}번째 판", rows, f"잡기 {obj} {k}/{gt}", script="grasp45")
    if a.what in ("all", "tumbler") and ok:
        say("③ 세운 텀블러(대조군): 상자를 치우고 텀블러를 세워 놓은 뒤 손을 빼세요")
        notice("텀블러 세워 놓기 → 손 빼기", a.swap + a.first + 5)
        time.sleep(a.swap)
        ok = take("d_tumbler", "single", a.seconds, a.first, note + " — 세운 텀블러 대조군", rows, "세운 텀블러")
    if rows:
        new = not os.path.exists(a.log)
        with open(a.log, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
    say("모두 끝났습니다" if ok else "중간에 멈췄습니다. 위 줄을 보고 그 묶음만 다시 돌리세요")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

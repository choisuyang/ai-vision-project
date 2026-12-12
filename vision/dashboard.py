#!/usr/bin/env python3
"""Jetson 실시간 확인 웹 화면 — AI 비전 프로젝트.

PC 브라우저에서 http://192.168.55.1:8080 (USB 링크에만 열림, 와이파이 쪽에는 안 열림)

- 컬러(YOLO 박스·클래스·신뢰도·X/Y/Z mm)와 깊이(색 범위 조절·범례)를 MJPEG로 나란히 보여 준다
- 개선 사다리 A0~A3, A5 옵션을 화면에서 바로 바꾼다 (계산은 pos3d.py 함수를 그대로 씀)
- FPS, 단계별 ms(그리기 포함/제외), 지연, 깊이 유효(필터 전·후), 고른 물체의 최근 2초(카메라 fps × 2프레임) 중앙값·표준편차
- 녹화(record_bag.py와 같은 .db3 + .json, 같은 폴더 규칙)와 스냅샷, 저장 목록 내려받기, 남은 디스크
- 녹화 전 카운트다운(저장 안 함)과 녹화 종류별 대본(단계 지시문·남은 초). 지시문이 바뀐 시각은 녹화 .json의 cue_events에
- 검출된 사람만 화면과 저장 jpg에서 모자이크 (놓칠 수 있음. 녹화 파일은 원본). 켜고 끔은 dashboard_state.json에 남아 다시 켜도 유지
- 카메라는 한 프로그램만 열 수 있다 → "카메라 놓기"(누가·몇 분)를 누르면 pos3d.py / record_bag.py를 쓸 수 있고,
  시간이 지나면 자동으로 다시 잡는다. 봇은 /api/status만 읽는다 (설정은 모두가 같이 쓰는 하나뿐)

실행: ./start_dashboard.sh   정지: ./stop_dashboard.sh   (재부팅 뒤 자동 시작: crontab @reboot)
"""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import os
import queue
import re
import shutil
import signal
import socket
import sys
import threading
import time
import types

import cv2
import numpy as np
import pyrealsense2 as rs
from flask import Flask, Response, abort, jsonify, request, send_from_directory

import f023
import f45
import pos3d
import rawrec

HERE = os.path.dirname(os.path.abspath(__file__))
BAGS_DIR = os.path.join(HERE, "bags")
SNAP_DIR = os.path.join(HERE, "runs", "dashboard")

STEP_SETTINGS = {
    "A0": {"align": False, "roi_median": 0.0, "roi_trim_cm": 0.0, "filters": False, "ema": 0.0},
    "A1": {"align": True, "roi_median": 0.0, "roi_trim_cm": 0.0, "filters": False, "ema": 0.0},
    "A2": {"align": True, "roi_median": 30.0, "roi_trim_cm": 5.0, "filters": False, "ema": 0.0},
    "A3": {"align": True, "roi_median": 30.0, "roi_trim_cm": 5.0, "filters": True, "ema": 0.0},
    # 사다리 A 확정(12-06): A3 깊이 필터는 +45% ms로 기각 → 최종 A5는 A2 + EMA 0.3 (filters=False)
    "A5": {"align": True, "roi_median": 30.0, "roi_trim_cm": 5.0, "filters": False, "ema": 0.3},
}
CALC_KEYS = ("align", "roi_median", "roi_trim_cm", "filters", "ema", "roi_min_valid")
PERSON_CONF = 0.20
RETRY_S = 15          # 카메라를 못 열었을 때 다시 시도하는 간격
STALE_S = 2.0         # 이보다 오래된 프레임은 스냅샷하지 않는다
LOW_VALID_PCT = 30.0  # 깊이 유효가 이보다 낮으면 화면에 경고
WARMUP_S = 1.0        # 녹화 시작 때 저장하지 않고 버리는 시간 (자동 노출 안정). 12-08까지는 15프레임 (15fps에서 약 1초)
WINDOW_S = 2.0        # 화면 수치(FPS·ms·고른 물체 흔들림)를 내는 구간. 12-08까지는 30프레임 (15fps에서 2초)
EMA_REF_FPS = 15.0    # A5 EMA α는 15fps 한 프레임 기준 값. 앞 처리 프레임과의 카메라 시각 차이에 맞춰 바꿔 쓴다 (1/30초면 0.163)
AUTO_RANGE_S = (1.0, 10.0)  # 시작 뒤 이 시간 안에 깊이 색 범위를 물체에 한 번 맞춘다. 12-08까지는 15~150프레임
MAX_REC_S = 300       # 학습용(멈춤 누를 때까지) 녹화의 안전 상한 (640x480 30fps 압축 끔: 1초에 44MB, 5분 약 13GB)
LAST_REC_SHOW_S = 20  # "녹화 끝" 띠를 남겨 두는 시간
PLANE_FILE = os.path.join(HERE, "plane.json")  # F0 작업대 평면 (다시 켜도 유지. 카메라를 옮기면 다시 잡는다)
PLANE_S = 1.0         # F0: 평면을 잡을 때 모으는 깊이 시간 (기획서: 빈 작업대 뎁스 1초)
F3_D3_CLASSES = frozenset({"box"})  # 사다리 D 기획 검수 채택 범위: box = D3, 그 밖(tumbler·mouse 등) = D2
F3_POLICY = {"default": "D2", "by_class": {c: "D3" for c in sorted(F3_D3_CLASSES)}}


def f3_method_for(cls_name):
    """물체 클래스별 F3 파지 방향 계산 방식(D3/D2)을 돌려준다."""
    return "D3" if cls_name in F3_D3_CLASSES else "D2"


def default_classes_for_model(names):
    """모델 클래스 목록에 맞는 초기 classes 문자열을 돌려준다.
    COCO 기본 목록을 다 가진 모델은 pos3d.DEFAULT_CLASSES를 쓰고,
    커스텀 모델(예: tumbler·box·mouse)은 모델의 person 제외 전체 클래스를 쓴다."""
    default_want = [c.strip() for c in pos3d.DEFAULT_CLASSES.split(",") if c.strip()]
    model_cls = [names[k] for k in sorted(names)]
    if set(default_want).issubset(model_cls):
        return pos3d.DEFAULT_CLASSES
    non_person = [c for c in model_cls if c != "person"]
    return ",".join(non_person) if non_person else "all"
STATE_FILE = os.path.join(HERE, "dashboard_state.json")  # 다시 켜도 유지할 설정
PERSIST_KEYS = ("blur_person", "demo_hide")  # demo_hide: 시연 도중 다시 켜져도 F5 가림이 풀리지 않게
PERSIST_RANGE_KEYS = ("dmin", "dmax")  # 깊이 색 범위(m): 저장돼 있으면 다시 켤 때 자동 맞춤을 하지 않는다
# "기본 모드" 단추가 되돌리는 값 = 시연 20판(12-09) 때 설정. 시연 모드(demo_hide)와 사람 모자이크(blur_person)는 넣지 않는다 (주인이 따로 켜고 끔)
DEMO_DEFAULT = {"align": True, "roi_median": 30.0, "roi_trim_cm": 5.0, "filters": False, "ema": 0.3, "roi_min_valid": 0.1,
                "conf": 0.4, "classes": "tumbler,box,mouse", "dmin": 0.5, "dmax": 0.95,
                "hand_on": True, "keep_hand": True, "keep_objects": True, "e_mode": "E2"}
MAX_COUNTDOWN_S = 15
SCRIPT_COUNTDOWN_S = 5  # countdown을 안 주면: 대본이 있을 때만 5초, 대본 없음·측정점은 0 (화면 기본값도 같음)
DEMO_COUNTDOWN_S = 10   # 시연 대본(demo_*)은 10초: 안내를 다 읽기 전에 녹화가 시작돼 동작을 놓쳤다 (12-09 재촬영, 주인 요청)


def default_countdown(script):
    """countdown을 안 줬을 때의 값: 시연 대본 10초, 다른 대본 5초, 대본 없음 0. 화면의 기본값도 같다."""
    if not script:
        return 0.0
    return float(DEMO_COUNTDOWN_S if str(script).startswith("demo_") else SCRIPT_COUNTDOWN_S)

# 녹화 대본: (초, 지시문). 녹화 길이 = 합계. 지시문은 화면에만 (영상에는 안 들어감)
# name = 장면 이름 앞부분. 물체 부분(<물체>)은 사람이 직접 쓴다 (폴더 이름이 곧 클래스 기준이라 기본값을 넣지 않음)
# move_a5: 01 기획/2026-12-07 할 일.md "1번 A5 옮기기 녹화" 1~5단계 (밀기 2초 + 가만히 8초)
# grasp: 기획 검수 P2-1 — 들기 4초 + 내려놓고 손 빼기 3초 + 손 밖 1초 = 8초 × 5 = 40초 (번마다 "놓기 → 없음"이 생기게)
# grasp45: 12-07 할 일 5-d — 손 밖 1초 → 2초, 9초 × 5 = 45초 (새 grasp_tumbler용). grasp(40초)는 12-06 녹화와 같은 대본이라 그대로 둔다
CUE_SCRIPTS = {
    "move_a5": {"label": "A5 옮기기 move_a5 (45초)", "name": "move_a5", "steps": [
        (5, "P2에 세워 두고 가만히"),
        (2, "① 오른쪽으로 5~8cm 밀고 손 빼기 (10cm 넘지 않게)"),
        (8, "가만히 (손은 화면 밖)"),
        (2, "② 왼쪽으로 5~8cm 밀어 P2 근처로, 손 빼기 (10cm 넘지 않게)"),
        (8, "가만히 (손은 화면 밖)"),
        (2, "③ 앞(카메라 쪽)으로 5~8cm 밀고 손 빼기 (10cm 넘지 않게)"),
        (8, "가만히 (손은 화면 밖)"),
        (3, "④ P8로 옮기고 손 빼기"),
        (7, "끝까지 가만히"),
    ]},
    "b0": {"label": "기본 b0_<물체> (30초)", "name": "b0_", "steps": [
        (10, "물체를 패드 여기저기 천천히 옮기기"),
        (5, "잡아서 들었다 내려놓기"),
        (10, "다시 여기저기 천천히 옮기기"),
        (5, "손 빼고 가만히"),
    ]},
    "grasp": {"label": "잡기 grasp_<물체> (40초, 5번)", "name": "grasp_",
              "steps": [s for k in range(1, 6) for s in ((4, f"{k}/5번째: 손 넣어 잡아 들기"),
                                                         (3, f"{k}/5번째: 내려놓고 손 빼기"),
                                                         (1, f"{k}/5번째: 손 화면 밖"))]},
    "grasp45": {"label": "잡기 grasp_<물체> (45초, 5번, 손 밖 2초)", "name": "grasp_",
                "steps": [s for k in range(1, 6) for s in ((4, f"{k}/5번째: 손 넣어 잡아 들기 (실제로 쥐어 들기)"),
                                                           (3, f"{k}/5번째: 내려놓고 손 빼기"),
                                                           (2, f"{k}/5번째: 손 화면 밖"))]},
    "train": {"label": "학습·검증 train_<물체>_s1/s2, val_<물체> (90초)", "name": "train_", "steps": [
        (20, "천천히 돌리기"),
        (15, "위치 바꾸기 (패드 다른 곳으로)"),
        (15, "손으로 잡은 채 천천히 돌리기 (가림)"),
        (20, "다른 위치에서 천천히 돌리기"),
        (12, "손으로 반쯤 가리기"),
        (8, "손 빼고 가만히"),
    ]},
    # 시연 20회 대본 15초 큐 5종 (04 개발/data/2026-12-11 시연20회 대본/demo20_cue_scripts.json acc482ecf0 그대로)
    "demo_pos_lift": {"label": "시연20 양성·제자리 들기 demo20_XX_<물체> (15초)", "name": "demo20_", "steps": [
        (3, "준비: 손 화면 밖, 물체 가만히 (기준 확보)"),
        (6, "양성: 접근 → 쥐기 → 10cm 이상 들어 2초 유지 → 제자리 내려놓기"),
        (3, "손을 물체에서 15cm 이상 멀리 화면 밖으로 빼기"),
        (3, "마무리: 손 화면 밖, 물체 가만히"),
    ]},
    "demo_pos_move": {"label": "시연20 양성·옮겨 놓기 demo20_XX_<물체> (15초)", "name": "demo20_", "steps": [
        (3, "준비: 손 화면 밖, 물체 가만히 (기준 확보)"),
        (6, "양성(옮김): 접근 → 쥐기 → 들어 옆 10~15cm로 옮겨 내려놓기"),
        (3, "손을 물체에서 15cm 이상 멀리 화면 밖으로 빼기"),
        (3, "마무리: 손 화면 밖, 물체 가만히"),
    ]},
    "demo_neg_pass": {"label": "시연20 음성·옆 지나감 demo20_XX_<물체> (15초)", "name": "demo20_", "steps": [
        (3, "준비: 손 화면 밖, 물체 가만히 (기준 확보)"),
        (6, "음성(지나감): 물체 옆·위 5~10cm를 닿지 않고 천천히 스쳐 지나감"),
        (3, "손을 화면 밖으로 완전히 빼기"),
        (3, "마무리: 손 화면 밖, 물체 가만히"),
    ]},
    "demo_neg_touch": {"label": "시연20 음성·건드리기만 demo20_XX_<물체> (15초)", "name": "demo20_", "steps": [
        (3, "준비: 손 화면 밖, 물체 가만히 (기준 확보)"),
        (6, "음성(건드림): 손가락으로 1~2초 가볍게 대었다가 들지 않고 바로 뗌"),
        (3, "손을 물체에서 15cm 이상 멀리 화면 밖으로 빼기"),
        (3, "마무리: 손 화면 밖, 물체 가만히"),
    ]},
    "demo_neg_nolift": {"label": "시연20 음성·안 들고 놓음 demo20_XX_<물체> (15초)", "name": "demo20_", "steps": [
        (3, "준비: 손 화면 밖, 물체 가만히 (기준 확보)"),
        (6, "음성(안 들고 놓음): 물체를 1~2초 확실히 쥐었다가 들지 않고 그대로 놓기"),
        (3, "손을 물체에서 15cm 이상 멀리 화면 밖으로 빼기"),
        (3, "마무리: 손 화면 밖, 물체 가만히"),
    ]},
}


SCENE_TARGET_CLASSES = ("tumbler", "box", "mouse")
PLAN_FILE = os.path.join(HERE, "demo20_plan.csv")  # 시연 순서표 (있으면 녹화 시작 안내에 판 번호·놓는 자리·행동을 띄움. 없어도 돈다)
OBJ_KO = {"tumbler": "텀블러", "box": "상자", "mouse": "마우스"}


def load_plan(path=None):
    """시연 순서표(demo20_plan.csv) → (장면 이름별 행, 전체 판 수, sha1 앞 10자). 없거나 못 읽으면 ({}, 0, None).
    녹화를 시작할 때마다 다시 읽는다 (웹 화면을 켠 뒤에 파일을 놓아도 됨). # 주석 줄과 빈 줄은 건너뜀."""
    path = PLAN_FILE if path is None else path
    try:
        with open(path, "rb") as f:
            raw = f.read()
        lines = [ln for ln in raw.decode("utf-8-sig").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        rows = [r for r in csv.DictReader(lines) if (r.get("scene_name") or "").strip()]
        return ({r["scene_name"].strip().lower(): r for r in rows}, len(rows), hashlib.sha1(raw).hexdigest()[:10])
    except (OSError, ValueError, KeyError, csv.Error):
        return {}, 0, None


# 안내 띠에 쓰는 한 줄 행동 (시연 대본). 긴 지시문은 녹화 중 아래 상자에 그대로 나온다
GUIDE_SHORT = {
    "demo_pos_lift": "쥐고 → 10cm 들어 2초 → 놓고 손 빼기",
    "demo_pos_move": "쥐고 → 들어 옆으로 옮겨 놓기 → 손 빼기",
    "demo_neg_pass": "닿지 말고 지나가기 → 손 빼기",
    "demo_neg_touch": "손가락만 1~2초 대었다 떼기 → 손 빼기",
    "demo_neg_nolift": "쥐고 1~2초 → 들지 말고 놓기 → 손 빼기",
}


def place_short(place):
    """순서표의 놓는 자리 글귀를 띠 한 줄 꼴로 줄인다 (순서표 파일은 그대로).
    예: "중앙 (약 50cm), 45° 대각" → "가운데 · 45° 대각", "중앙 → 우측 10~15cm" → "가운데 → 오른쪽 10~15cm", "뒤쪽 영역 (55~60cm)" → "뒤쪽 55~60cm"."""
    s = str(place or "").strip()
    if not s:
        return None
    s = re.sub(r"\s*\(약[^)]*\)", "", s)          # (약 50cm) 같은 어림값은 뺀다
    s = re.sub(r"\s*영역\s*", " ", s)              # "뒤쪽 영역" → "뒤쪽"
    s = re.sub(r"\(([^)]*)\)", r"\1", s)           # (55~60cm) → 55~60cm
    for a, b in (("중앙", "가운데"), ("우측", "오른쪽"), ("좌측", "왼쪽")):
        s = s.replace(a, b)
    s = re.sub(r"\s*,\s*", " · ", s)
    return re.sub(r"\s+", " ", s).strip() or None


def script_action(script):
    """순서표에 없는 판의 "할 행동": 시연 대본(demo_*)은 본 동작 단계(둘째 단계) 글귀, 그 밖의 대본은 대본 이름, 대본이 없으면 None."""
    if script not in CUE_SCRIPTS:
        return None
    if script in GUIDE_SHORT:
        return GUIDE_SHORT[script]
    steps = CUE_SCRIPTS[script]["steps"]
    return steps[1][1] if (str(script).startswith("demo_") and len(steps) > 1) else CUE_SCRIPTS[script]["label"]


def scene_guide(scene, script=None, plan=None):
    """녹화 시작 안내에 쓸 판 정보. 장면 이름(demo20_XX_<물체>[_r2])으로 순서표를 찾고, 없으면 장면 이름과 대본 이름만 쓴다.
    끝의 _r2(다시 찍기)와 _2(같은 이름이 있어 붙은 번호)는 떼고 찾는다."""
    rows, total, sha = load_plan() if plan is None else plan
    parts = [p for p in str(scene).lower().split("_") if p]
    retake = False
    while parts and re.fullmatch(r"r?\d+", parts[-1]) and "_".join(parts) not in rows:
        retake = retake or parts[-1].startswith("r")
        parts.pop()
    row = rows.get("_".join(parts))
    cls = scene_target_cls(scene)
    g = {"in_plan": row is not None, "scene": str(scene), "trial_id": None, "n": None, "total": None, "retake": False,
         "cls": cls, "obj_ko": OBJ_KO.get(cls), "place": None, "distractor": None,
         "action": script_action(script), "plan_sha1": sha}
    if row is not None:
        tid = (row.get("trial_id") or "").strip()
        m = re.search(r"(\d+)", tid)
        cls = (row.get("target_cls") or "").strip().lower() or cls
        ang = (row.get("box_angle_hint") or "").strip()
        place = (row.get("placement") or "").strip()
        place = place_short(place + (", " + ang if ang and ang not in ("—", "-") and ang not in place else ""))
        # 방해 물체가 있는 판은 자리 줄 끝에 붙인다 (없음·—·- 는 없는 것). 화면 띠(/api/guide)에만 나가고 status·스냅샷에는 안 나간다
        dis = (row.get("distractor") or "").strip()
        dis = place_short(dis) if dis not in ("", "없음", "—", "-") else None
        if dis:
            place = (place + " · " if place else "") + "방해 " + dis
        g.update({"trial_id": tid or None, "n": int(m.group(1)) if m else None, "total": total, "retake": retake,
                  "cls": cls, "obj_ko": OBJ_KO.get(cls, cls),
                  "place": place, "distractor": dis,
                  # 행동은 한 줄: 순서표의 대본 이름(cue_script)에 맞는 짧은 글귀 → 없으면 녹화에 건 대본 → 그것도 없으면 순서표의 긴 설명
                  "action": (GUIDE_SHORT.get((row.get("cue_script") or "").strip()) or g["action"]
                             or (row.get("action_desc") or "").strip() or None)})
    return g


GUIDE_PUBLIC = ("in_plan", "n", "total", "retake", "cls", "obj_ko")


def guide_public(g):
    """/api/status와 스냅샷 .json에 남는 안내: 판 번호(n/total)와 물체만. 판 이름표(trial_id)·놓는 자리·할 행동은 뺀다
    (정답 표시자가 status나 스냅샷으로 판 구성을 알지 못하게). 화면 띠는 /api/guide에서 전체를 따로 받는다."""
    return None if not g else {k: g.get(k) for k in GUIDE_PUBLIC}


def scene_target_cls(scene):
    """녹화 이름 끝에서 F5 대상 물체를 정한다. 예: demo20_07_box → box, demo20_07_box_r2 → box, grasp_mouse_3 → mouse.
    끝의 _r2(다시 찍기)와 _2(같은 이름이 있어 붙은 번호)는 떼고 본다. 물체 이름이 아니면 None (첫 물체에 잠김)."""
    parts = [p for p in str(scene).lower().split("_") if p]
    while parts and re.fullmatch(r"r?\d+", parts[-1]):
        parts.pop()
    return parts[-1] if parts and parts[-1] in SCENE_TARGET_CLASSES else None


def load_state():
    """다시 켜도 유지할 설정 (예: 사람 모자이크 끔). 파일이 없거나 깨졌으면 빈 값."""
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            d = json.load(f)
        out = {k: bool(d[k]) for k in PERSIST_KEYS if k in d}
        if all(k in d for k in PERSIST_RANGE_KEYS):  # 둘 다 있고 말이 될 때만 쓴다
            lo, hi = float(d["dmin"]), float(d["dmax"])
            if 0.0 < lo < hi <= 10.0:
                out.update({"dmin": lo, "dmax": hi})
        return out
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def save_state(settings):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({k: settings[k] for k in PERSIST_KEYS + PERSIST_RANGE_KEYS}, f, ensure_ascii=False)
    os.replace(tmp, STATE_FILE)


def scan_bag(path):
    """녹화한 .db3를 다시 열어 프레임 수·길이(record_bag.count_bag과 같은 셈)와
    첫·마지막 프레임의 컬러 cam_ts_ms(재생 frames.csv와 같은 기준)를 돌려준다."""
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device_from_file(path, repeat_playback=False)
    prof = pipe.start(cfg)
    pb = prof.get_device().as_playback()
    pb.set_real_time(False)
    n, first, last = 0, None, None
    while True:
        ok, fr = pipe.try_wait_for_frames(2000)
        if not ok:
            break
        c = fr.get_color_frame()
        if fr.get_depth_frame() and c:
            n += 1
            ts = c.get_timestamp()
            first = ts if first is None else first
            last = ts
    dur = pb.get_duration().total_seconds()
    pipe.stop()
    return n, dur, first, last


def cue_at(steps, el):
    """녹화 시작 후 el초에 보여 줄 (단계 번호, 지시문, 다음 단계까지 남은 초, 다음 지시문)."""
    t = 0.0
    for i, (sec, text) in enumerate(steps):
        if el < t + sec or i == len(steps) - 1:
            nxt = steps[i + 1][1] if i + 1 < len(steps) else None
            return i, text, max(t + sec - el, 0.0), nxt
        t += sec


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="192.168.55.1", help="바인딩 주소 (기본: USB 링크만)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--model", default=os.path.join(HERE, "yolo11n.pt"))
    p.add_argument("--precision", default=None, choices=["fp32", "fp16", "int8"],
                   help="모델 정밀도 표기 (.engine은 파일만으로 알 수 없어 적어 준다)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--fps", type=int, default=30, help="컬러·깊이 fps (기본 30). USB 2.x 연결이면 15가 최대라 --fps 15로 띄운다")
    p.add_argument("--res", type=pos3d.parse_res, default=(640, 480), metavar="WxH", help="컬러·깊이 해상도")
    p.add_argument("--step", default="A5", choices=list(STEP_SETTINGS), help="시작할 때의 계산 단계 (기본 A5 = F2 정의. 12-08까지는 A0)")
    p.add_argument("--rec-compress", action="store_true",
                   help="녹화를 예전 방식(pipeline, 압축 켬)으로. 기본은 압축 끔(rawrec): 30fps에서 프레임이 안 빠지고 파일은 약 3.3배")
    p.add_argument("--no-hand", action="store_true", help="F4 MediaPipe 손 추적 끄기")
    p.add_argument("--hand-every", type=int, default=2, help="F4 손 추적 주기 (기본 2 = 격프레임 확정값)")
    p.add_argument("--e-mode", default="E2", choices=["E0", "E1", "E2"], help="F5 잡기 판단 사다리 단계 (기본 E2)")
    p.add_argument("--no-camera", action="store_true", help="카메라를 잡지 않고 시작 (나중에 화면에서 잡기)")
    return p.parse_args()


def model_desc(path, precision):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pt":
        return f"PyTorch .pt ({(precision or 'fp32').upper()})"
    if ext == ".engine":
        name = os.path.basename(path).lower()
        prec = precision or ("int8" if "int8" in name else "fp16" if ("fp16" in name or "half" in name) else None)
        return f"TensorRT .engine ({prec.upper() if prec else '정밀도 미표기: --precision으로 적기'})"
    return ext or "?"


def step_name(s):
    for name, st in STEP_SETTINGS.items():
        if all(abs(float(s[k]) - float(v)) < 1e-9 for k, v in st.items()):
            return name
    return "사용자 조합"


def pixelate(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = max(int(x1 - 0.05 * bw), 0), max(int(y1 - 0.05 * bh), 0)
    x2, y2 = min(int(x2 + 0.05 * bw), w), min(int(y2 + 0.05 * bh), h)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    small = cv2.resize(roi, (max((x2 - x1) // 24, 1), max((y2 - y1) // 24, 1)), interpolation=cv2.INTER_LINEAR)
    img[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def object_unblur_ok(box, persons):
    """물체 박스를 모자이크에서 빼도 되는지. 얼굴 쪽(사람 박스 위 1/3)에 닿거나 사람 박스의 절반보다 크면 안 뺀다."""
    x1, y1, x2, y2 = box
    area = max(x2 - x1, 1) * max(y2 - y1, 1)
    for px1, py1, px2, py2 in persons:
        if x2 <= px1 or x1 >= px2 or y2 <= py1 or y1 >= py2:
            continue  # 이 사람과 겹치지 않음
        head_y = py1 + (py2 - py1) / 3
        if y1 < head_y or area > 0.5 * (px2 - px1) * (py2 - py1):
            return False
    return True


# ---------- 영상 위 한글 글자 ----------
# cv2 기본 글꼴(Hershey)은 한글을 못 그린다. 한글 토막만 PIL로 한 번 그려 두고(캐시) 영상에 붙이고,
# 숫자·영문·기호 토막은 전처럼 cv2.putText로 그린다. 프레임마다 바뀌는 것은 숫자뿐이라 PIL은 처음 한 번만 돈다.
KFONT_FILES = {False: "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
               True: "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"}
KCLS = {"tumbler": "텀블러", "box": "상자", "mouse": "마우스", "person": "사람"}  # 영상 위 물체 이름 (값·기록은 그대로 영어)
_KRUN = re.compile(r"[^\x00-\x7f]+(?: +[^\x00-\x7f]+)*|[\x00-\x7f]+")  # 한글 토막(사이 띄어쓰기 포함) 또는 ASCII 토막
_kfonts = {}
_ktiles = {}


def _kfont(px, bold):
    key = (px, bold)
    if key not in _kfonts:
        try:
            from PIL import ImageFont
            _kfonts[key] = ImageFont.truetype(KFONT_FILES[bold], px)
        except Exception:
            _kfonts[key] = None  # 글꼴이 없으면 한글 토막은 "?"로 나온다 (cv2)
    return _kfonts[key]


def _ktile(run, scale, thick, col):
    """한글 토막 하나의 (색을 곱해 둔 글자, 1-알파, 기준점에서 왼쪽·위 오프셋, 너비). 글꼴이 없으면 None."""
    key = (run, scale, thick, col)
    if key in _ktiles:
        return _ktiles[key]
    font = _kfont(int(round(scale * 30)), thick < 3)  # 본 글자는 굵은 글꼴, 테두리(굵기 3)는 보통 글꼴을 부풀림
    tile = None
    if font is not None:
        from PIL import Image, ImageDraw
        l, tp, r, b = font.getbbox(run, anchor="ls")
        pad = 2
        im = Image.new("L", (r - l + 2 * pad, b - tp + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - l, pad - tp), run, font=font, fill=255, anchor="ls")
        mask = np.asarray(im, np.uint8)
        if thick >= 3:  # 테두리용 (검은 굵은 글자)
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        a = cv2.merge([mask, mask, mask])
        fg = cv2.multiply(a, np.full_like(a, col), scale=1 / 255.0)  # 글자색 x 알파
        tile = (fg, 255 - a, l - pad, tp - pad, int(round(font.getlength(run))))
    if len(_ktiles) < 800:
        _ktiles[key] = tile
    return tile


def ktext_width(text, scale, thick):
    w = 0
    for run in _KRUN.findall(text):
        tile = _ktile(run, scale, thick, (0, 0, 0)) if ord(run[0]) > 127 else None
        w += tile[4] if tile else cv2.getTextSize(run, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
    return w


def put_ktext(img, text, org, scale, col, thick):
    """cv2.putText와 같은 자리(org = 왼쪽 아래 기준선)에 한글이 섞인 글자를 그린다."""
    x, y = org
    ih, iw = img.shape[:2]
    for run in _KRUN.findall(text):
        tile = _ktile(run, scale, thick, col) if ord(run[0]) > 127 else None
        if tile is None:
            cv2.putText(img, run, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)
            x += cv2.getTextSize(run, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]  # 굵기와 상관없이 같은 폭 (테두리와 본 글자가 어긋나지 않게)
            continue
        fg, inv, ox, oy, adv = tile
        x0, y0 = x + ox, y + oy
        mh, mw = fg.shape[:2]
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + mw, iw), min(y0 + mh, ih)
        if cx1 > cx0 and cy1 > cy0:
            sl = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0))
            roi = img[cy0:cy1, cx0:cx1]
            roi[:] = cv2.add(cv2.multiply(roi, inv[sl], scale=1 / 255.0), fg[sl])  # 영상 x (1-알파) + 글자
        x += adv


# ---------- F5 대상·기준 자동 다시 잡기 (녹화가 걸려 있지 않을 때만) ----------
# f45.py는 그대로 두고 밖에서 돕는다. 숫자 근거: 12-09 시연 20판·최종 시험과 12-10 연습 녹화, 모두 36판(11,756프레임)의 _f6.jsonl
AUTO_HAND_GONE_S = 1.0   # 손이 이만큼 안 보여야 "손이 화면 밖". 상태 없음에서 손 추적이 끊긴 18번 중 15번이 1초 미만.
                         # 1초 넘은 3번 중 2번(demo20_06_mouse)은 손을 실제로 뺀 때, 1번(final_02_box 1.00~4.20초)은 손이 화면 가장자리에 있는데
                         # 추적만 끊긴 때 (검증봇이 영상으로 확인) → "손 안 보임"만 믿지 않고 아래 깊이 확인을 같이 한다
AUTO_SWITCH_S = 1.0      # 잠긴 물체가 이만큼 안 보이고 다른 물체가 이만큼 계속 보이면 대상을 바꾼다. 손이 없을 때 대상 검출이 0.5초 넘게 빠진 적 0번
AUTO_BLINK_S = 0.2       # 다른 물체 검출이 이만큼 끊겨도 "계속 보임"으로 친다
AUTO_MOVE_MM = 30.0      # 기준이 이만큼 넘게 옮겨졌으면 알린다. 안 옮긴 판은 3.1mm 이하(쉴 때 흔들림 최대 6.9mm), 옮긴 판은 117mm 이상
AUTO_H_MM = 15.0         # 기준 높이가 이만큼 넘게 바뀌었으면 알린다 (f45.LOW_MM과 같은 값)
AUTO_AREA_FRAC = 0.85    # 기준 박스 넓이가 이 비율 밖으로 바뀌었으면 알린다 (f45.FULL_FRAC과 같은 값)
AUTO_NOTICE_S = 4.0      # 화면에 크게 띄우는 시간
# 손 추적만 끊기고 손은 물체 위에 있는 경우를 깊이로 거른다 (수정 1회차). 두 값은 f45.LOW_MM과 같은 15mm이고 실물로 따로 잰 값은 아니다
AUTO_GONE_MM = 15.0      # 대상 바꾸기: 잠긴 물체가 있던 자리의 깊이가 물체보다 이만큼 넘게 멀어야 "치웠다" (손이 덮고 있으면 더 가깝다)
AUTO_NEAR_MM = 15.0      # 막힌 기준 풀기: 물체 박스 안 가장 가까운 쪽이 쉴 때보다 이만큼 넘게 가까우면 "손이 얹혀 있다"
AUTO_NEAR_PCT = 5.0      # 위에서 "가장 가까운 쪽" = 박스 안 깊이의 아래 5% 값


class F5AutoTarget:
    """손이 화면 밖이고 F5가 쉬는 상태(없음, 대기 중인 전이 없음)일 때만 돕는다.
    1. 잠긴 물체가 사라지고 다른 물체가 보이면 그 물체로 대상을 바꾸고 기준을 새로 잡게 한다.
    2. 손이 물체 가까이에서 사라져 기준 갱신이 막혀 있으면 풀어 준다 (f45가 0.5초 정지 뒤 기준을 새로 잡는다).
    3. 화면에서 고른 물체가 잠긴 물체와 다르면 잠금·기준을 버려 고른 물체를 따라가게 한다.
    접근·접촉·잡기·들기·내려놓음·놓기에서는 아무것도 바꾸지 않는다. update()는 화면에 알릴 글귀 목록을 돌려준다.
    "손이 1초 안 보임"은 손 추적이 끊긴 것일 수도 있어서 1과 2는 깊이 그림으로 한 번 더 확인하고, 깊이가 없으면 하지 않는다:
    1은 물체가 있던 자리가 비었거나(더 멀어짐) 새 물체가 그 자리를 덮고 있을 때만,
    2는 물체가 쉴 때 넓이의 0.85배 이상 보이고 박스 안에 쉴 때보다 가까운 덩어리(얹힌 손)가 없을 때만 한다."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.seen = {}             # cls → [계속 보이기 시작한 때, 마지막으로 본 때]
        self.missing_since = None  # 잠긴 물체가 안 보이기 시작한 때
        self.base = None           # 마지막으로 알린 기준 {"cls", "z", "cx", "cy", "h", "area"}
        self.sig = None            # 쉴 때 물체 모습 {"cls", "frames", "off": 물체 깊이 - 박스 안 가까운 쪽 깊이, "area_mm2": 넓이 × 깊이²}
        self.wait = None           # 미루고 있는 까닭 (화면 상태에 냄): "손 안 보임 대기"가 아니라 깊이 확인에서 걸렸을 때만

    @staticmethod
    def _ko(cls):
        return OBJ_KO.get(cls, cls) if cls else "없음"

    @staticmethod
    def _snap(ref):
        b = ref["box"]
        return {"cls": ref["cls"], "z": float(ref["z"]), "cx": (b[0] + b[2]) / 2.0, "cy": (b[1] + b[3]) / 2.0,
                "h": float(ref["h"]), "area": float(ref["area"])}

    @staticmethod
    def idle(f5, hand_on, t_s):
        """F5가 쉬고 있고 손이 화면 밖인가."""
        if f5.state != "없음" or f5.hide is not None or f5.cur_event is not None or f5.pend is not None:
            return False
        return (not hand_on) and (f5.last_hand_t is None or t_s - f5.last_hand_t >= AUTO_HAND_GONE_S - 1e-6)

    @staticmethod
    def _near_edge(depth_mm, box):
        """박스 안 쓸 수 있는 깊이의 아래 AUTO_NEAR_PCT% 값 (가장 가까운 쪽). 깊이가 없으면 None."""
        if depth_mm is None:
            return None
        h, w = depth_mm.shape[:2]
        x0, y0, x1, y1 = max(int(box[0]), 0), max(int(box[1]), 0), min(int(box[2]), w), min(int(box[3]), h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        v = depth_mm[y0:y1, x0:x1]
        v = v[np.isfinite(v) & (v > 0)]
        if v.size < 0.1 * (x1 - x0) * (y1 - y0):
            return None
        return float(np.percentile(v, AUTO_NEAR_PCT))

    @staticmethod
    def _spot_depth(depth_mm, box):
        """박스 가운데 절반 영역의 깊이 중앙값. 깊이가 없으면 None."""
        if depth_mm is None:
            return None
        h, w = depth_mm.shape[:2]
        qx, qy = (box[2] - box[0]) / 4.0, (box[3] - box[1]) / 4.0
        x0, y0, x1, y1 = max(int(box[0] + qx), 0), max(int(box[1] + qy), 0), min(int(box[2] - qx), w), min(int(box[3] - qy), h)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        v = depth_mm[y0:y1, x0:x1]
        v = v[np.isfinite(v) & (v > 0)]
        if v.size < 0.1 * (x1 - x0) * (y1 - y0):
            return None
        return float(np.median(v))

    def _spot_cleared(self, f5, depth_mm, cand):
        """잠긴 물체가 있던 자리가 비었는가: 그 자리 깊이가 물체보다 AUTO_GONE_MM 넘게 멀거나, 새 물체 박스가 그 자리 가운데를 덮고 있다."""
        box = f5.ref["box"] if f5.ref is not None else (f5.selector.last_box or f5.track_box)
        z0 = f5.ref["z"] if f5.ref is not None else f5.track_z
        if box is None or z0 is None or not np.isfinite(z0):
            return True   # 물체를 제대로 본 적이 없다: 지킬 기준이 없으니 막지 않는다
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        cb = cand["box"]
        if cb[0] <= cx <= cb[2] and cb[1] <= cy <= cb[3]:
            return True
        z = self._spot_depth(depth_mm, box)
        return z is not None and z > z0 + AUTO_GONE_MM

    def _hand_free(self, f5, depth_mm, obj):
        """물체가 손에 가려 있지 않은가: 쉴 때 넓이(깊이로 맞춘 넓이)의 0.85배 이상 보이고, 박스 안 가까운 쪽이 쉴 때보다 더 튀어나오지 않았다."""
        s = self.sig
        if s is None or obj is None or s["cls"] != obj["cls"] or not obj.get("z_mm") or obj["z_mm"] <= 0:
            return False
        b = obj["box"]
        area_mm2 = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0) * float(obj["z_mm"]) ** 2
        if area_mm2 < AUTO_AREA_FRAC * s["area_mm2"]:
            return False
        near = self._near_edge(depth_mm, b)
        return near is not None and (float(obj["z_mm"]) - near) <= s["off"] + AUTO_NEAR_MM

    def update(self, f5, objs, hand_on, t_s, fx, selected_cls=None, depth_mm=None):
        ev = []
        self.wait = None
        present = {}
        for o in objs:
            if o["cls"] not in present or o.get("conf", 0.0) > present[o["cls"]].get("conf", 0.0):
                present[o["cls"]] = o
        for c in present:
            if c in self.seen and t_s - self.seen[c][1] <= AUTO_BLINK_S + 1e-6:
                self.seen[c][1] = t_s
            else:
                self.seen[c] = [t_s, t_s]
        locked = f5.selector.locked_cls
        # 쉴 때 물체 모습을 적어 둔다: f45가 기준을 새로 잡은 프레임(손 없음 또는 15cm 밖)에만
        if f5.ref is not None and (self.sig is None or self.sig["frames"] != f5.ref["frames"] or self.sig["cls"] != f5.ref["cls"]):
            o = present.get(f5.ref["cls"])
            near = self._near_edge(depth_mm, o["box"]) if (o is not None and o.get("z_mm") and o["z_mm"] > 0) else None
            if near is not None:
                b = o["box"]
                self.sig = {"cls": o["cls"], "frames": f5.ref["frames"], "off": float(o["z_mm"]) - near,
                            "area_mm2": max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0) * float(o["z_mm"]) ** 2}
        if locked is None or locked in present:
            self.missing_since = None
        elif self.missing_since is None:
            self.missing_since = t_s

        if self.idle(f5, hand_on, t_s):
            if selected_cls and locked is not None and locked != selected_cls:
                # 3. 화면에서 고른 물체로: 잠금을 풀면 이 프레임부터 선택기가 고른 물체를 따라간다
                f5.reset_state()
                f5.selector.reset()
                self.missing_since = None
                self.base = None
                ev.append(f"대상 변경 (화면에서 고름): {self._ko(locked)} → {self._ko(selected_cls)}")
            elif (not selected_cls and locked is not None and self.missing_since is not None
                    and t_s - self.missing_since >= AUTO_SWITCH_S - 1e-6):
                # 1. 잠긴 물체가 사라지고 다른 물체가 보임
                cands = [o for c, o in present.items() if c != locked and t_s - self.seen[c][0] >= AUTO_SWITCH_S - 1e-6
                         and o.get("z_mm") and o["z_mm"] > 0]
                best = max(cands, key=lambda o: o.get("conf", 0.0)) if cands else None
                if best is not None and not self._spot_cleared(f5, depth_mm, best):
                    self.wait = f"{self._ko(locked)}가 있던 자리가 아직 비지 않아 대상을 바꾸지 않음 (손이 덮고 있을 수 있음)"
                elif best is not None:
                    f5.reset_state()
                    f5.selector.reset(box=best["box"])
                    f5.selector.locked_cls = best["cls"]
                    self.missing_since = None
                    self.base = None
                    ev.append(f"대상 자동 변경: {self._ko(locked)} → {self._ko(best['cls'])}")
            elif f5.seen_hand and f5.last_hand_far_15 is not True:
                # 2. 손이 가까이에서 사라져 기준 갱신이 막혀 있음 → 물체에 손이 얹혀 있지 않을 때만 풀어 준다.
                #    손이 1초 넘게 없었으니 옛 거리·손가락 기록도 비운다
                if self._hand_free(f5, depth_mm, present.get(locked)):
                    f5.last_hand_far_15 = True
                    f5.dist_hist.clear()
                    f5.pinch_hist.clear()
                elif locked in present:
                    self.wait = f"{self._ko(locked)}에 손이 얹혀 있을 수 있어 기준을 다시 잡지 않음"

        # 기준이 눈에 띄게 바뀌었으면 알린다 (기준 값 자체는 f45가 쉴 때마다 새로 잡는다. 여기서는 알리기만 한다)
        if f5.ref is not None:
            cur = self._snap(f5.ref)
            b = self.base
            if b is None or b["cls"] != cur["cls"]:
                self.base = cur
            else:
                z = (b["z"] + cur["z"]) / 2.0
                move = float(np.sqrt(((cur["cx"] - b["cx"]) * z / fx) ** 2 + ((cur["cy"] - b["cy"]) * z / fx) ** 2 + (cur["z"] - b["z"]) ** 2))
                dh = abs(cur["h"] - b["h"]) if (np.isfinite(cur["h"]) and np.isfinite(b["h"])) else 0.0
                ar = cur["area"] / b["area"] if b["area"] > 0 else 1.0
                if move > AUTO_MOVE_MM or dh > AUTO_H_MM or ar < AUTO_AREA_FRAC or ar > 1.0 / AUTO_AREA_FRAC:
                    why = (f"{move / 10:.1f}cm 옮겨짐" if move > AUTO_MOVE_MM
                           else (f"높이 {dh / 10:.1f}cm 바뀜" if dh > AUTO_H_MM else "크기 바뀜"))
                    self.base = cur
                    ev.append(f"기준 다시 잡음: {self._ko(cur['cls'])} ({why})")
        return ev


def message_jpeg(text, size=(640, 480)):
    img = np.full((size[1], size[0], 3), 40, np.uint8)
    put_ktext(img, text, (20, size[1] // 2), 0.8, (220, 220, 220), 2)
    return cv2.imencode(".jpg", img)[1].tobytes()


_LUT_CACHE = {}


def depth_colormap_fast(depth_raw, depth_scale, dmin, dmax):
    """65536 엔트리 BGR LUT 캐시로 깊이 색 변환 가속 (depth_raw==0은 검정)."""
    key = (round(float(dmin), 3), round(float(dmax), 3), round(float(depth_scale), 7))
    lut = _LUT_CACHE.get(key)
    if lut is None:
        idx = np.arange(65536, dtype=np.float32) * float(depth_scale)
        span = max(float(dmax) - float(dmin), 0.01)
        u8 = np.clip((idx - float(dmin)) / span * 255.0, 0, 255).astype(np.uint8)
        cm = cv2.applyColorMap(u8.reshape(-1, 1), cv2.COLORMAP_JET).reshape(65536, 3)
        cm[0] = (0, 0, 0)
        if len(_LUT_CACHE) > 8:
            _LUT_CACHE.clear()
        _LUT_CACHE[key] = cm
        lut = cm
    return lut[depth_raw]


def render(fr, s, rec_on):
    """한 프레임 결과로 화면 이미지 두 장(컬러, 깊이)을 만든다. 모자이크는 여기서만 (원본은 그대로)."""
    cvis = fr["color"].copy()
    ch, cw = cvis.shape[:2]
    f5 = fr.get("f5")
    hf = f5.get("hand") if f5 else None
    if s["blur_person"] and fr["persons"]:
        for p in fr["persons"]:
            pixelate(cvis, *p)
        if s.get("keep_objects", True):
            for o in fr["objs"]:
                if object_unblur_ok(o["box"], fr["persons"]):
                    bx1, by1, bx2, by2 = o["box"]
                    x1, y1 = min(max(int(bx1), 0), cw), min(max(int(by1), 0), ch)
                    x2, y2 = min(max(int(bx2), 0), cw), min(max(int(by2), 0), ch)
                    if x2 > x1 and y2 > y1:
                        cvis[y1:y2, x1:x2] = fr["color"][y1:y2, x1:x2]
        if s.get("keep_hand", True) and hf and hf.get("hand_box"):
            if object_unblur_ok(hf["hand_box"], fr["persons"]):
                bx1, by1, bx2, by2 = hf["hand_box"]
                x1, y1 = min(max(int(bx1) - 10, 0), cw), min(max(int(by1) - 10, 0), ch)
                x2, y2 = min(max(int(bx2) + 10, 0), cw), min(max(int(by2) + 10, 0), ch)
                if x2 > x1 and y2 > y1:
                    cvis[y1:y2, x1:x2] = fr["color"][y1:y2, x1:x2]
    sel = fr["sel_idx"]
    for i, o in enumerate(fr["objs"]):
        x1, y1, x2, y2 = (int(c) for c in o["box"])
        col = (0, 220, 255) if i == sel else ((0, 220, 0) if not o["zero"] else (0, 0, 255))
        cv2.rectangle(cvis, (x1, y1), (x2, y2), col, 3 if i == sel else 2)
        cv2.circle(cvis, (o["u"], o["v"]), 4, (255, 255, 255), -1)
        lines = [f"{KCLS.get(o['cls'], o['cls'])} {o['conf']:.2f}", "깊이 0" if o["zero"] else "X%.0f Y%.0f Z%.0f mm" % tuple(o["xyz"])]
        g = o.get("grasp")
        if g and g.get("seg"):  # F3: 잡는 방향 (집게가 오는 방향) 화살표, 지점은 동그라미
            (ax, ay), (bx, by) = g["seg"]
            pa, pb = (int(round(ax)), int(round(ay))), (int(round(bx)), int(round(by)))
            mid = ((pa[0] + pb[0]) // 2, (pa[1] + pb[1]) // 2)
            for q in (pa, pb):
                cv2.arrowedLine(cvis, q, mid, (0, 0, 0), 5, cv2.LINE_AA, tipLength=0.35)
                cv2.arrowedLine(cvis, q, mid, (255, 0, 255), 2, cv2.LINE_AA, tipLength=0.35)
            cv2.circle(cvis, mid, 5, (255, 0, 255), -1)
            m = g.get("method") or o.get("f3_method") or "D2"
            lines.append(f"{m} 잡는 방향 {g['grip_deg']:.0f}도 길쭉함 {g['elong']:.1f}")
        for k, t in enumerate(lines):
            y = max(y1 - 24 + k * 18, 14 + k * 18)
            put_ktext(cvis, t, (x1, y), 0.5, (0, 0, 0), 3)
            put_ktext(cvis, t, (x1, y), 0.5, col, 1)
    # F4 손 21점·가려짐·F5 상태 표시 (한글은 put_ktext)
    if hf and hf.get("lms_uv"):
        pts = hf["lms_uv"]
        for a, b in f45.HAND_CONNECTIONS:
            cv2.line(cvis, pts[a], pts[b], (255, 220, 0), 2, cv2.LINE_AA)
        for idx, pt in enumerate(pts):
            if idx in f45.TIPS:
                st_tip = hf["tips"][idx]["status"]
                tcol = (0, 240, 80) if st_tip == "보임" else ((0, 120, 255) if st_tip == "가려짐" else (160, 160, 160))
                cv2.circle(cvis, pt, 5, (0, 0, 0), -1)
                cv2.circle(cvis, pt, 4, tcol, -1)
            else:
                cv2.circle(cvis, pt, 2, (255, 255, 255), -1)
    if f5 and s.get("demo_hide"):  # 시연 모드: 상태·거리 글자를 그리지 않는다 (F5를 보고 다시 찍는 것을 막음)
        badge = "상태 가림 (시연 모드)"
        bw = ktext_width(badge, 0.58, 2)
        cv2.rectangle(cvis, (6, 6), (bw + 18, 34), (0, 0, 0), -1)
        put_ktext(cvis, badge, (12, 26), 0.58, (190, 190, 190), 2)
    elif f5:  # 상태 이름은 f45.STATES 그대로 (없음·접근·접촉·잡기·들기·내려놓음·놓기). 판정 방식은 기본(E2)이 아닐 때만 적는다
        badge = f"상태: {f5['state']}" + ("" if f5["mode"] == "E2" else f" [{f5['mode']}]") + (" (손 숨음 쥠)" if f5.get("hidden_hold") else "")
        if hf and hf.get("index_d3_mm") is not None:
            badge += f" 손끝 거리 {hf['index_d3_mm']:.0f}mm"
        elif not f5.get("ref_ready") and f5["mode"] == "E2":
            badge += " (기준 잡는 중)"
        bcol = (0, 210, 255) if f5["state"] in f45.HOLD_STATES else (190, 190, 190)
        bw = ktext_width(badge, 0.58, 2)
        cv2.rectangle(cvis, (6, 6), (bw + 18, 34), (0, 0, 0), -1)
        put_ktext(cvis, badge, (12, 26), 0.58, bcol, 2)
    if rec_on:  # (글자, 색) 예: ("녹화 12.3 / 90초", 빨강), ("녹화 1초 뒤 시작", 주황)
        text, col = rec_on
        tw = ktext_width(text, 0.7, 2)
        cv2.rectangle(cvis, (cw - tw - 50, 4), (cw - 4, 38), (0, 0, 0), -1)
        cv2.circle(cvis, (cw - tw - 32, 21), 9, col, -1)
        put_ktext(cvis, text, (cw - tw - 14, 29), 0.7, col, 2)

    depth_raw = fr["depth_raw"]
    dh, dw = depth_raw.shape
    sx, sy = dw / cw, dh / ch
    dmin, dmax = float(s["dmin"]), max(float(s["dmax"]), float(s["dmin"]) + 0.01)
    dvis = depth_colormap_fast(depth_raw, fr["depth_scale"], dmin, dmax)
    if (dw, dh) != (cw, ch):
        dvis = cv2.resize(dvis, (cw, ch), interpolation=cv2.INTER_NEAREST)
    for i, o in enumerate(fr["objs"]):
        x1, y1, x2, y2 = (int(c) for c in o["box"])
        cv2.rectangle(dvis, (x1, y1), (x2, y2), (0, 220, 255) if i == sel else (200, 200, 200), 1)
        cv2.drawMarker(dvis, (int(o["du"] / sx), int(o["dv"] / sy)), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        if o["roi"]:
            rx1, ry1, rx2, ry2 = o["roi"]
            cv2.rectangle(dvis, (int(rx1 / sx), int(ry1 / sy)), (int(rx2 / sx), int(ry2 / sy)), (255, 255, 255), 1)
    return cvis, dvis


class Engine:
    """카메라·계산을 한 스레드에서 돌린다. 웹 요청은 설정과 명령만 넘긴다."""

    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()    # settings
        self.slock = threading.Lock()   # hist / perf / frame_times
        self.cond = threading.Condition()
        self.cmds = queue.Queue()
        self.stop = False
        self.settings = {
            "align": False, "roi_median": 0.0, "roi_trim_cm": 0.0, "filters": False, "ema": 0.0,
            "roi_min_valid": 0.10, "conf": 0.4, "classes": pos3d.DEFAULT_CLASSES,
            "blur_person": True, "keep_objects": True, "keep_hand": True, "dmin": 0.3, "dmax": 0.9,
            "hand_on": not args.no_hand, "e_mode": args.e_mode,
            "demo_hide": False,  # 시연 모드: 화면에서 F5 상태를 가린다 (계산·기록은 그대로)
        }
        self.settings.update(STEP_SETTINGS[args.step])
        kept = load_state()
        self.persisted = dict(kept)  # dashboard_state.json에 남은 값 (/api/status의 blur_person_persisted)
        self.settings.update(kept)
        self.last_change = {"by": "시작", "at": dt.datetime.now().strftime("%H:%M:%S"),
                            "what": f"기본값 (단계 {args.step})" + (f" + 저장된 설정 {kept}" if kept else "")}
        self.applied = None
        self.selected = None  # {"cls", "u", "v"}
        win = max(2, int(round(WINDOW_S * args.fps)))  # 2초어치 프레임 수 (15fps 30, 30fps 60)
        self.hist = collections.deque(maxlen=win)  # 고른 물체의 (X,Y,Z) 또는 None(깊이 0)
        self.perf = collections.deque(maxlen=win)
        self.frame_times = collections.deque(maxlen=win + 1)
        self.jpeg = {"color": message_jpeg("시작하는 중..."), "depth": message_jpeg("시작하는 중...")}
        self.frame_id = 0
        self.nproc = 0
        self.t_first = None  # 처음 프레임을 처리한 때 (자동 깊이 범위의 1~10초 기준)
        self.auto_done = all(k in kept for k in PERSIST_RANGE_KEYS)  # 저장된 깊이 범위가 있으면 시작 때 자동 맞춤을 건너뛴다
        self.viewers = 0
        self.latest = None
        self.objects = []
        self.sel_idx = None
        self.persons = 0
        self.valid_pre = self.valid_post = None
        self.last_frame_wall = None
        self.caminfo = {}
        self.cam_open = False
        self.released = None      # {"by", "at", "until", "minutes"}
        self.next_retry = 0.0
        self.message = "시작 중"
        self.rec = None
        self.last_rec = None
        self.recorder = None
        self.meta_threads = []
        self.pipe = None
        self.profile = None
        self.filters = None
        self.ema = None
        self.class_ids = None
        self.classes_text = None
        self.plane = None      # F0 평면 dict (f023.plane_from_depth 결과 + 잡은 때)
        self.plane_cap = None  # 평면 잡는 중: {"t0", "frames", "boxes", "by"}
        self.notice = None     # 화면에 크게 띄우는 알림 (촬영 대본이 "지금 놓을 물체"를 알림): {"text", "until"}
        self.f5 = f45.F5StateMachine(mode=args.e_mode)
        self.f5_auto = True                # 녹화가 걸려 있지 않을 때 F5 대상·기준 자동 다시 잡기 (설정이 아니라 녹화 기록에는 안 들어감)
        self.f5_autotarget = F5AutoTarget()
        self.f5_latest = None
        self.hand_worker = None
        self.hand_info = None
        self.hand_error = None
        self.last_hand_lms = None
        self.last_hand_score = None
        self.last_hand_fid = -10 ** 9
        self.last_hand_wall = 0.0
        self.last_hand_ms = 0.0
        self.rcond = threading.Condition()
        self.render_job = None
        self.last_draw_ms = 0.0
        self.render_thread = threading.Thread(target=self._render_loop, daemon=True)
        self.render_thread.start()
        try:
            with open(PLANE_FILE, encoding="utf-8") as f:
                self.plane = json.load(f)
            self.plane["loaded_from_file"] = True  # 이번에 잡은 것이 아님 → 화면에 "저장된 평면" 표시
            if float(self.plane.get("inlier_ratio", 1.0)) < 0.5:
                self.message = (f"주의: 불러온 plane.json의 안쪽 점이 {self.plane['inlier_ratio'] * 100:.0f}%뿐입니다 "
                                "(빈 작업대에서 평면을 다시 잡으세요)")
        except (OSError, ValueError):
            self.plane = None
        self.static = {
            "power": pos3d.power_mode(), "l4t": pos3d.read_first_line("/etc/nv_tegra_release"),
            "host": socket.gethostname(), "model": os.path.basename(args.model),
            "model_sha1": pos3d.file_sha1(args.model), "runtime": model_desc(args.model, args.precision),
            "imgsz": args.imgsz,
            "code": {"dashboard.py": pos3d.file_sha1(os.path.join(HERE, "dashboard.py")),
                     "pos3d.py": pos3d.file_sha1(os.path.join(HERE, "pos3d.py")),
                     "f023.py": pos3d.file_sha1(os.path.join(HERE, "f023.py")),
                     "f45.py": pos3d.file_sha1(os.path.join(HERE, "f45.py")),
                     "rawrec.py": pos3d.file_sha1(os.path.join(HERE, "rawrec.py"))},
            "rec_compress": bool(args.rec_compress),
            "hand_every": int(args.hand_every),
        }

        if not args.no_hand:
            try:
                self.hand_worker = f45.HandWorker(legacy_dir=os.path.join(HERE, ".mp_legacy"), complexity=0)
                self.hand_info = self.hand_worker.info
            except Exception as e:  # noqa: BLE001 - MediaPipe가 없는 환경(예: PC 시험)에서도 화면 서버는 뜨게
                self.hand_error = str(e)
                self.settings["hand_on"] = False
        self.static["hand_info"] = self.hand_info
        self.static["hand_error"] = self.hand_error

        import torch
        from ultralytics import YOLO
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(args.model, task="detect")
        self.names = self.model.names
        self.static["person_class"] = "person" in self.names.values()  # 없으면 사람 모자이크가 안 된다
        self.settings["classes"] = default_classes_for_model(self.names)
        model_cls = [self.names[k] for k in sorted(self.names) if self.names[k] != "person"]
        self.static["f3_policy"] = F3_POLICY
        self.static["f3_methods"] = {c: f3_method_for(c) for c in model_cls}
        dummy = np.zeros((args.res[1], args.res[0], 3), np.uint8)
        for _ in range(3):
            self.model.predict(dummy, imgsz=args.imgsz, device=self.device, verbose=False)

    # ---------- 카메라 ----------
    def open_camera(self, record_path=None):
        a = self.args
        raw = bool(record_path) and not a.rec_compress  # 압축 끈 녹화: 센서를 직접 열고 syncer로 짝지음 (rawrec.py)
        try:
            if raw:
                pipe = prof = rawrec.RawRecCamera(record_path, a.res, a.fps)
            else:
                pipe, cfg = rs.pipeline(), rs.config()
                cfg.enable_stream(rs.stream.depth, a.res[0], a.res[1], rs.format.z16, a.fps)
                cfg.enable_stream(rs.stream.color, a.res[0], a.res[1], rs.format.bgr8, a.fps)
                if record_path:
                    cfg.enable_record_to_file(record_path)
                prof = pipe.start(cfg)
        except RuntimeError as e:
            self.cam_open = False
            self.next_retry = time.time() + RETRY_S
            self.message = f"카메라를 열지 못했습니다: {e} (다른 프로그램이 쓰는 중일 수 있음, {RETRY_S}초 뒤 다시 시도)"
            if a.fps > 15:
                self.message += f". USB 2.x로 잡혔으면 {a.fps}fps가 안 됩니다: ./start_dashboard.sh --fps 15"
            return False
        try:
            dev = prof.get_device()
            self.recorder = None
            if record_path:
                # 워밍업 프레임은 저장하지 않는다 (record_bag.py와 같음). 워밍업 동안에도 화면은 계속 보여 주고,
                # rec_tick()이 WARMUP_S초 뒤 resume한다 (예전에는 여기서 1초 넘게 화면이 멈췄다)
                self.recorder = pipe.recorder if raw else dev.as_recorder()
                self.recorder.pause()
            ds = dev.first_depth_sensor()

            def info(k):
                return dev.get_info(k) if dev.supports(k) else "?"

            def intr(stream):
                i = prof.get_stream(stream).as_video_stream_profile().get_intrinsics()
                return {"w": i.width, "h": i.height, "fx": round(i.fx, 2), "fy": round(i.fy, 2),
                        "cx": round(i.ppx, 2), "cy": round(i.ppy, 2), "model": str(i.model),
                        "coeffs": [round(c, 4) for c in i.coeffs]}
            preset = ds.get_option_value_description(rs.option.visual_preset, ds.get_option(rs.option.visual_preset))
            caminfo = {
                "name": info(rs.camera_info.name), "serial": info(rs.camera_info.serial_number),
                "firmware": info(rs.camera_info.firmware_version), "usb": info(rs.camera_info.usb_type_descriptor),
                "fps": a.fps, "depth_scale": ds.get_depth_scale(), "visual_preset": preset,
                "color": intr(rs.stream.color), "depth": intr(rs.stream.depth),
            }
        except Exception as e:  # noqa: BLE001 - 워밍업 중 프레임이 안 와도 계산 스레드는 살아 있어야 한다
            try:
                pipe.stop()
            except Exception:  # noqa: BLE001
                pass
            self.cam_open = False
            self.next_retry = time.time() + RETRY_S
            self.message = f"카메라를 열었지만 프레임이 오지 않습니다: {e} ({RETRY_S}초 뒤 다시 시도)"
            return False
        self.caminfo = caminfo
        self.pipe, self.profile = pipe, prof
        self.c_intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.depth_scale = caminfo["depth_scale"]
        self.align = rs.align(rs.stream.color)
        self.applied = None  # 필터·EMA 상태를 새로 만든다
        self.cam_open = True
        with self.slock:
            self.frame_times.clear()
        if not record_path:
            self.message = "카메라 잡음"
        return True

    def close_camera(self, clear_info=False):
        self.cam_open = False  # pipe.stop()이 USB 2에서 1~3초 걸리므로 먼저 표시
        if clear_info:
            self.caminfo = {}
        if self.pipe is not None:
            try:
                self.pipe.stop()
            except RuntimeError:
                pass
        self.recorder = None  # 녹화기를 놓아야 .db3가 닫힌다 (rawrec)
        self.pipe = self.profile = None
        self.cam_open = False
        with self.slock:
            self.frame_times.clear()  # 놓은 뒤에 예전 FPS·ms가 남아 보이지 않게
            self.perf.clear()
        self.objects = []
        self.sel_idx = None
        self.valid_pre = self.valid_post = None

    def _render_loop(self):
        """MJPEG 그리기·JPEG 인코딩을 별도 스레드에서 처리해 메인 추론 루프 지연을 줄인다 (최신 1프레임 유지)."""
        while not self.stop:
            with self.rcond:
                while self.render_job is None and not self.stop:
                    self.rcond.wait(timeout=0.5)
                if self.stop:
                    break
                job = self.render_job
                self.render_job = None
            fr, s, rec_ov = job
            t0 = time.perf_counter()
            cvis, dvis = render(fr, s, rec_ov)
            jp = {"color": cv2.imencode(".jpg", cvis, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes(),
                  "depth": cv2.imencode(".jpg", dvis, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()}
            fr["vis"] = (cvis, dvis)
            self.last_draw_ms = (time.perf_counter() - t0) * 1000.0
            with self.cond:
                self.jpeg = jp
                self.frame_id += 1
                self.cond.notify_all()

    # ---------- 녹화 ----------
    def show_transition(self, text):
        """카메라를 다시 여는 동안(1~2초) 화면이 그냥 멈춘 것처럼 보이지 않게 마지막 화면에 안내를 얹는다."""
        fr = self.latest
        if fr is None:
            self.set_placeholder(text)
            return
        vis = fr.get("vis") or render(fr, fr["settings"], None)
        out = {}
        for kind, img in zip(("color", "depth"), vis):
            im = (img * 0.45).astype(np.uint8)
            h, w = im.shape[:2]
            cv2.rectangle(im, (0, h // 2 - 30), (w, h // 2 + 20), (0, 0, 0), -1)
            put_ktext(im, text, (16, h // 2), 0.7, (0, 200, 255), 2)
            out[kind] = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        with self.cond:
            self.jpeg = out
            self.frame_id += 1
            self.cond.notify_all()

    def start_recording(self, name, mode, seconds, note, script=None, countdown=0.0):
        if self.rec:
            self.message = "이미 녹화 중입니다"
            return
        steps = CUE_SCRIPTS[script]["steps"] if script in CUE_SCRIPTS else None
        if steps:  # 대본이 있으면 길이 = 대본 합계, 끝나면 자동 종료
            if mode == "points":
                mode = "single"
            seconds = float(sum(sec for sec, _ in steps))
        until_stop = not steps and (mode == "train" or float(seconds) <= 0)  # 학습용: 멈춤을 누를 때까지 (최대 MAX_REC_S초)
        name = re.sub(r"[^0-9A-Za-z_\-가-힣]", "_", name.strip() or "scene")
        folder = os.path.join(BAGS_DIR, f"{dt.date.today():%Y%m%d}_{name}")
        os.makedirs(folder, exist_ok=True)
        if mode == "points":
            used = [int(m.group(1)) for f in os.listdir(folder) if (m := re.match(r"P(\d+)\.db3$", f))]
            stem = f"P{(max(used) + 1 if used else 1):02d}"
        else:
            stem, k = name, 2
            while os.path.exists(os.path.join(folder, stem + ".db3")):
                stem, k = f"{name}_{k}", k + 1
        path = os.path.join(folder, stem + ".db3")
        t_req = time.perf_counter()
        self.message = "녹화 준비 중: 카메라를 녹화 모드로 다시 엽니다 (1~2초 화면 멈춤)"
        self.show_transition("녹화 준비 중... 카메라를 다시 엽니다")
        self.close_camera()
        if not self.open_camera(record_path=path):
            self._remove_partial(path)
            msg = self.message
            self.open_camera()
            self.message = "녹화를 시작하지 못했습니다: " + msg
            return
        with self.lock:
            settings = dict(self.settings)
        self.rec = {"path": path, "scene": name, "point": stem if mode == "points" else None, "mode": mode,
                    "until_stop": until_stop, "seconds": MAX_REC_S if until_stop else float(seconds),
                    "note": note, "t_req": t_req, "t0": None, "started": False, "warm_t0": None,
                    "frames": 0, "person_frames": 0, "settings": settings, "caminfo": dict(self.caminfo),
                    "recorded": dt.datetime.now().isoformat(timespec="seconds"),
                    "countdown": float(countdown), "cd_t0": None, "script": script if steps else None,
                    "steps": steps, "cue_idx": -1, "cue_events": [], "start_cam_ts": None, "end_cam_ts": None,
                    "plane": dict(self.plane) if self.plane else None, "f3_methods_seen": {},
                    "jsonl_path": os.path.splitext(path)[0] + "_f6.jsonl", "jsonl_fp": None,
                    "f5_tr_start": len(self.f5.transitions),
                    "guide": scene_guide(stem if mode != "points" else name, script if steps else None)}
        tgt = scene_target_cls(name)
        self.message = (f"녹화 준비 중: {os.path.relpath(path, HERE)} (워밍업 {WARMUP_S:g}초"
                        + (f" + 카운트다운 {countdown:.0f}초" if countdown > 0 else "") + "은 저장 안 함)"
                        + (f" · F5 대상 {tgt}" if tgt else " · 경고: 이름 끝이 tumbler·box·mouse가 아니라 F5 대상이 처음 보인 물체에 잠깁니다"))

    def _remove_partial(self, path):
        """시작하다 실패하거나 시작 전에 멈춘 녹화 조각은 지운다."""
        if os.path.exists(path):
            os.remove(path)
        folder = os.path.dirname(path)
        if os.path.isdir(folder) and not os.listdir(folder):
            os.rmdir(folder)

    def rec_tick(self):
        """프레임 하나를 처리한 뒤: 워밍업이 끝나면 저장 시작, 길이가 다 되면 자동 종료."""
        rec = self.rec
        if not rec:
            return
        if not rec["started"]:
            now = time.perf_counter()
            if rec["warm_t0"] is None:  # 녹화용으로 다시 연 뒤 처음 처리한 프레임
                rec["warm_t0"] = now
            if now - rec["warm_t0"] < WARMUP_S:
                return
            if rec["countdown"] > 0:  # 워밍업 뒤 카운트다운 (녹화기는 계속 멈춰 있음 → 저장 안 함)
                if rec["cd_t0"] is None:
                    rec["cd_t0"] = now
                    self.message = f"카운트다운 {rec['countdown']:.0f}초 뒤 녹화 시작 (저장 안 함)"
                if now - rec["cd_t0"] < rec["countdown"]:
                    return
            self.recorder.resume()
            rec["t0"] = time.perf_counter()
            rec["started"] = True
            rec["start_delay_s"] = round(rec["t0"] - rec["t_req"], 2)
            # 판마다 F5를 새로 시작한다: 앞 판의 물체 잠금·기준·상태가 넘어오지 않게 (대상 물체는 녹화 이름 끝에서)
            rec["f5_target_cls"] = scene_target_cls(rec["scene"])
            self.f5.reset_state()
            self.f5.selector.reset(target_cls=rec["f5_target_cls"])
            self.f5_autotarget.reset()
            rec["f5_tr_start"] = len(self.f5.transitions)
            with self.lock:
                rec["demo_hide_at_start"] = bool(self.settings.get("demo_hide"))
            rec["demo_hide_changes"] = []
            rec["f5_manual_resets"] = []
            try:
                rec["jsonl_fp"] = open(rec["jsonl_path"], "w", encoding="utf-8")
            except OSError:
                rec["jsonl_fp"] = None
            self.message = f"녹화 중: {os.path.relpath(rec['path'], HERE)}"
            return
        el = time.perf_counter() - rec["t0"]
        fr = self.latest
        cam_ts = fr["cam_ts_ms"] if fr is not None else None
        if rec["start_cam_ts"] is None:  # 녹화기를 다시 켠 뒤 처음 처리한 프레임
            rec["start_cam_ts"] = cam_ts
        rec["end_cam_ts"] = cam_ts
        if rec["steps"]:
            i, text, _, _ = cue_at(rec["steps"], el)
            if i != rec["cue_idx"]:
                rec["cue_idx"] = i
                rec["cue_events"].append({
                    "step": i + 1, "text": text, "plan_s": float(sum(s for s, _ in rec["steps"][:i])),
                    "t_s": round(el, 3), "cam_ts_ms": cam_ts, "frame_seen": rec["frames"],
                    "wall": dt.datetime.now().isoformat(timespec="milliseconds")})
        if el >= rec["seconds"]:
            self.finish_recording(stopped_by="최대 길이" if rec["until_stop"] else "길이 끝 (자동 종료)")

    def finish_recording(self, reopen=True, stopped_by="멈춤 버튼"):
        rec, self.rec = self.rec, None
        if not rec["started"]:  # 워밍업 중에 멈춤·오류 → 파일을 남기지 않는다
            self.close_camera()
            self._remove_partial(rec["path"])
            if reopen:
                self.open_camera()
            self.message = f"녹화가 시작되기 전에 멈춰서 파일을 만들지 않았습니다 ({stopped_by})"
            return
        if rec.get("jsonl_fp") is not None:
            try:
                rec["jsonl_fp"].close()
            except OSError:
                pass
            rec["jsonl_fp"] = None
        rec["f5_transitions"] = list(self.f5.transitions[rec.get("f5_tr_start", 0):])
        rec["elapsed"] = round(time.perf_counter() - rec["t0"], 2)
        rec["stopped_by"] = stopped_by
        self.last_rec = {"file": os.path.relpath(rec["path"], HERE), "elapsed": rec["elapsed"], "frames": None,
                         "persons": rec["person_frames"], "stopped_by": stopped_by, "at": time.time()}
        self.message = "녹화 파일 닫는 중 (1~2초 화면 멈춤)"
        self.show_transition("녹화 저장 중... 카메라를 다시 엽니다")
        self.close_camera()
        if reopen:
            self.open_camera()
        t = threading.Thread(target=self._write_rec_meta, args=(rec,), daemon=True)
        t.start()
        self.meta_threads.append(t)

    def _plane_warn_text(self, plane=None):
        pl = self.plane if plane is None else plane
        if not pl:
            return None
        warns = []
        if float(pl.get("inlier_ratio", 1.0)) < 0.5:
            warns.append(f"안쪽 점 {float(pl['inlier_ratio']) * 100:.0f}% (<50%)")
        if int(pl.get("excluded_boxes", 0) or 0) > 0:
            warns.append(f"물체 {int(pl['excluded_boxes'])}개 놓인 채 잡음")
        return ("평면 주의: " + ", ".join(warns) + " → 빈 작업대에서 다시 잡으세요") if warns else None

    def _write_rec_meta(self, rec):
        path = rec["path"]
        ci = rec["caminfo"]
        rec_plane = rec.get("plane")
        rec_pwarn = self._plane_warn_text(rec_plane) if rec_plane else None
        meta = {
            "scene": rec["scene"], "point": rec["point"], "recorded": rec["recorded"], "host": self.static["host"],
            "power": self.static["power"], "seconds": None if rec["until_stop"] else rec["seconds"],
            "mode": rec["mode"], "until_stop": rec["until_stop"], "max_seconds": MAX_REC_S if rec["until_stop"] else None,
            "elapsed_s": rec["elapsed"], "stopped_by": rec["stopped_by"], "start_delay_s": rec.get("start_delay_s"),
            "depth": "%dx%d" % self.args.res, "color": "%dx%d" % self.args.res, "fps": self.args.fps,
            "preset_requested": None, "note": rec["note"], "camera": ci.get("name"), "serial": ci.get("serial"),
            "firmware": ci.get("firmware"), "usb": ci.get("usb"), "visual_preset": ci.get("visual_preset"),
            "frames_seen_while_recording": rec["frames"], "source": "dashboard.py",
            "person_frames_while_recording": rec["person_frames"],
            "dashboard_settings_at_record": rec["settings"],
            "model": self.static["model"], "model_sha1": self.static["model_sha1"],
            "runtime": self.static["runtime"], "imgsz": self.static["imgsz"], "conf": rec["settings"]["conf"],
            "code": self.static["code"],
            "recorder": "pipeline (압축 켬)" if self.args.rec_compress else "rawrec (압축 끔, 센서 직접 + syncer)",
            "f0_plane": rec_plane,
            "f3_policy": self.static["f3_policy"],
            "f3_methods_by_class": self.static["f3_methods"],
            "f3_methods_seen": dict(sorted(rec.get("f3_methods_seen", {}).items())),
            "f45_config": {"conf": rec["settings"]["conf"],
                           "hand_on": rec["settings"].get("hand_on"), "e_mode": rec["settings"].get("e_mode"),
                           "hand_every": self.static.get("hand_every"),
                           "object_thick_mm": dict(f45.OBJECT_THICK_MM),
                           "object_dims_mm": f45.OBJECT_DIMS_MM,
                           "plane_source": ("saved" if rec_plane and not rec_pwarn else "none_or_warn"),
                           "plane_inlier_ratio": (round(float(rec_plane["inlier_ratio"]), 4)
                                                  if rec_plane and "inlier_ratio" in rec_plane else None),
                           "deb_s": f45.DEB_S, "lift_mm": f45.LIFT_MM,
                           "low_mm": f45.LOW_MM, "far_mm": f45.FAR_MM, "near_mm": f45.NEAR_MM, "hide_s": f45.HIDE_S},
            "f5_reset_at_start": True, "f5_target_cls": rec.get("f5_target_cls"),
            # 시연 모드(F5 가림): 녹화 시작 때 값, 녹화 중 바뀐 기록, 처음부터 끝까지 켜져 있었는지
            "demo_hide": rec.get("demo_hide_at_start"), "demo_hide_changes": rec.get("demo_hide_changes", []),
            "demo_hide_whole_recording": bool(rec.get("demo_hide_at_start")) and not rec.get("demo_hide_changes"),
            "f5_manual_resets": rec.get("f5_manual_resets", []),  # 녹화 중 수동 초기화 시도 (모두 거절됨)
            "f5_transitions": rec.get("f5_transitions", []),
            "f6_jsonl": os.path.basename(rec["jsonl_path"]) if os.path.isfile(rec.get("jsonl_path", "")) else None,
            "countdown_s": rec["countdown"],
            # 녹화 시작 안내(웹 화면에만 겹쳐 띄움, 영상에는 없음)에 쓴 판 정보. 행동 글귀는 헤더에 적지 않는다 (순서표 참조)
            "guide": (None if not rec.get("guide") else {k: rec["guide"].get(k) for k in
                                                         ("in_plan", "trial_id", "n", "total", "retake", "cls", "plan_sha1")}),
            "rec_start_cam_ts_ms": rec["start_cam_ts"], "rec_end_cam_ts_ms": rec["end_cam_ts"],
            "cue_script": rec["script"],
            "cue_steps": None if not rec["steps"] else [
                {"step": i + 1, "start_s": float(sum(s for s, _ in rec["steps"][:i])), "seconds": sec, "text": text}
                for i, (sec, text) in enumerate(rec["steps"])],
            "cue_events": rec["cue_events"],
            "cue_note": ("cue_events = 서버가 지시문을 바꾼 때. cam_ts_ms는 그때 막 처리한 프레임의 카메라 시각"
                         " (재생 frames.csv의 cam_ts_ms와 같은 기준, 카메라 fps 기준 ±1프레임). 채점·재생 정렬은 cam_ts_ms로"
                         " (t_s는 처리 시각이라 재생에 쓰지 않음). 화면에는 0.3초쯤 늦게 보이고,"
                         " 사람이 따라 하는 데 또 걸린다 → 채점은 지시 시각이 아니라 실제 움직임으로.")
            if rec["steps"] else None,
            "bag_first_cam_ts_ms": None, "bag_last_cam_ts_ms": None,
        }
        last = self.last_rec if self.last_rec and self.last_rec["file"] == os.path.relpath(path, HERE) else {}
        try:
            nb, dur, first_ts, last_ts = scan_bag(path)
            meta.update({"frames_in_bag": nb, "bag_duration_s": round(dur, 2),
                         "bag_first_cam_ts_ms": first_ts, "bag_last_cam_ts_ms": last_ts,
                         "size_mb": round(os.path.getsize(path) / 1e6, 1)})
            msg = f"녹화 끝: {os.path.relpath(path, HERE)} 프레임 {nb}개, {dur:.1f}초, {meta['size_mb']}MB"
            last.update({"frames": nb, "duration": round(dur, 2), "size_mb": meta["size_mb"]})
        except Exception as e:  # noqa: BLE001
            msg = f"녹화는 끝났지만 파일 확인 실패: {e}"
            last.update({"error": str(e)})
        if rec["person_frames"]:
            msg += f" — 사람이 {rec['person_frames']}프레임에 찍혔습니다 (녹화 파일은 원본이라 흐려지지 않음)"
        with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        self.message = msg

    # ---------- 설정 ----------
    def _rec_mark(self, rec):
        """녹화 중 일어난 일에 붙일 시각 (벽시계, 녹화 경과 초, 마지막 프레임 카메라 시각)."""
        fr = self.latest
        return {"at": dt.datetime.now().isoformat(timespec="milliseconds"),
                "elapsed_s": round(time.perf_counter() - rec["t0"], 3) if rec.get("t0") else None,
                "cam_ts_ms": fr["cam_ts_ms"] if fr is not None else None}

    def f5_auto_step(self, objs, hand_on, t_s, fx, sel_idx, depth_mm=None):
        """F5 대상·기준 자동 다시 잡기. f5.step()에 넘길 "고른 물체 번호"를 돌려준다.
        녹화가 걸려 있거나(준비·카운트다운 포함) 꺼져 있으면 아무것도 하지 않고 sel_idx를 그대로 돌려준다."""
        if self.rec or not self.f5_auto:
            return sel_idx
        sel_cls = objs[sel_idx]["cls"] if sel_idx is not None else None
        for text in self.f5_autotarget.update(self.f5, objs, hand_on, t_s, fx, sel_cls, depth_mm):
            self.message = text
            if not (self.notice and time.time() < self.notice["until"]):  # 촬영 대본 알림이 떠 있으면 덮지 않는다
                self.notice = {"text": text, "until": time.time() + AUTO_NOTICE_S}
            with self.lock:
                self.last_change = {"by": "자동", "at": dt.datetime.now().strftime("%H:%M:%S"), "what": text}
        locked = self.f5.selector.locked_cls
        if sel_cls and locked is not None and locked != sel_cls:
            # 고른 물체가 잠긴 물체와 다름: 손이 화면 밖으로 나가고 F5가 쉴 때까지 대상을 바꾸지 않는다
            text = (f"손을 화면 밖으로 빼면 대상을 {F5AutoTarget._ko(sel_cls)}로 바꿉니다 "
                    f"(지금 대상: {F5AutoTarget._ko(locked)}, 잡는 중에는 바꾸지 않음)")
            if self.message != text:
                self.message = text
            return None
        return sel_idx

    def change(self, by, what, updates, unless_rec=False, save=True):
        """설정을 바꾼다. unless_rec=True면 녹화가 걸려 있을 때(카운트다운 포함) 바꾸지 않고 False를 돌려준다.
        save=False면 dashboard_state.json에 쓰지 않는다 (깊이 슬라이더를 끄는 동안: 놓을 때 한 번만 저장)."""
        with self.lock:
            rec = self.rec
            if unless_rec and rec:
                return False
            if (rec and rec.get("started") and "demo_hide" in updates
                    and bool(updates["demo_hide"]) != bool(self.settings.get("demo_hide"))):
                rec.setdefault("demo_hide_changes", []).append(self._rec_mark(rec) | {"to": bool(updates["demo_hide"]), "by": by})
            self.settings.update(updates)
            self.last_change = {"by": by, "at": dt.datetime.now().strftime("%H:%M:%S"), "what": what}
            if save and any(k in updates for k in PERSIST_KEYS + PERSIST_RANGE_KEYS):
                try:
                    save_state(self.settings)
                    self.persisted = {k: self.settings[k] for k in PERSIST_KEYS + PERSIST_RANGE_KEYS}
                except OSError as e:
                    self.message = f"설정을 {os.path.basename(STATE_FILE)}에 남기지 못했습니다 (다시 켜면 기본값): {e}"
        return True

    def sync_settings(self):
        with self.lock:
            s = dict(self.settings)
        calc = {k: s[k] for k in CALC_KEYS}
        if self.applied is None or calc != self.applied:
            if self.applied is None or calc["filters"] != self.applied.get("filters"):
                self.filters = pos3d.build_filters() if calc["filters"] else None
            self.ema = pos3d.EmaTracker(calc["ema"], ref_dt=1.0 / EMA_REF_FPS) if calc["ema"] > 0 else None
            self.applied = calc
            with self.slock:
                self.hist.clear()
                self.perf.clear()
        if s["classes"] != self.classes_text:
            if s["classes"].strip().lower() == "all":
                self.class_ids = None  # 모든 COCO 클래스
            else:
                want = [c.strip() for c in s["classes"].split(",") if c.strip()]
                inv = {v: k for k, v in self.names.items()}
                bad = [c for c in want if c not in inv]
                ids = {inv[c] for c in want if c in inv and c != "person"}
                if not ids:  # 예: 커스텀 3종 모델에 COCO 이름을 넣은 경우 → 모델의 모든 클래스
                    self.class_ids = None
                    self.message = f"찾을 클래스가 모델에 하나도 없어 모델의 모든 클래스를 씁니다: {list(self.names.values())}"
                else:
                    if "person" in inv:  # 모자이크용 사람은 늘 같이 찾는다 (person 없는 모델이면 생략)
                        ids.add(inv["person"])
                    self.class_ids = sorted(ids)
                    if bad:
                        self.message = f"모델에 없는 클래스는 뺐습니다: {bad}"
            self.classes_text = s["classes"]
        return s

    # ---------- 한 프레임 ----------
    def process(self, frames, s):
        t0 = time.perf_counter()
        d_pre = frames.get_depth_frame()
        valid_pre = None
        if d_pre:
            a = np.asanyarray(d_pre.get_data())
            valid_pre = round(100.0 * np.count_nonzero(a) / a.size, 1)  # 센서가 준 그대로 (필터·정렬 전)
        if self.filters is not None:
            frames = pos3d.apply_filters(self.filters, frames)
        t1 = time.perf_counter()
        if s["align"]:
            frames = self.align.process(frames)
        t2 = time.perf_counter()
        depth, color = frames.get_depth_frame(), frames.get_color_frame()
        if not depth or not color:
            return
        color_img = np.asanyarray(color.get_data()).copy()
        depth_raw = np.asanyarray(depth.get_data()).copy()
        intr = self.c_intr if s["align"] else depth.profile.as_video_stream_profile().get_intrinsics()
        dh, dw = depth_raw.shape
        ch, cw = color_img.shape[:2]
        sx, sy = dw / cw, dh / ch
        global_ts = color.get_frame_timestamp_domain() == rs.timestamp_domain.global_time

        # F4 손 추적: 격프레임으로 YOLO 전에 자식 프로세스에 넘겨 나란히 실행 (비동기, 큐 적체 없음)
        hand_enabled = bool(s.get("hand_on", True) and self.hand_worker is not None)
        is_new_hand = False
        if hand_enabled:
            hr = self.hand_worker.poll_result(0.0)
            if hr is not None:
                rfid, rlms, rscore, rms = hr
                self.last_hand_lms, self.last_hand_score, self.last_hand_fid = rlms, rscore, rfid
                self.last_hand_ms, self.last_hand_wall = rms, time.perf_counter()
                is_new_hand = True
            if self.nproc % max(int(self.args.hand_every), 1) == 0:
                self.hand_worker.submit(self.nproc, color_img)

        t3 = time.perf_counter()
        res = self.model.predict(color_img, imgsz=self.args.imgsz, conf=min(s["conf"], PERSON_CONF),
                                 classes=self.class_ids, device=self.device, verbose=False)[0]
        t4 = time.perf_counter()

        if hand_enabled:
            hr = self.hand_worker.poll_result(0.0)
            if hr is not None:
                rfid, rlms, rscore, rms = hr
                self.last_hand_lms, self.last_hand_score, self.last_hand_fid = rlms, rscore, rfid
                self.last_hand_ms, self.last_hand_wall = rms, time.perf_counter()
                is_new_hand = True

        depth_m = depth_raw.astype(np.float32) * self.depth_scale
        K = (intr.fx, intr.fy, intr.ppx, intr.ppy)
        plane = self.plane if s["align"] else None  # F0·F3은 컬러에 정렬된 깊이에서만
        depth_mm = depth_m * 1000.0 if s["align"] else None
        calc = types.SimpleNamespace(**self.applied)
        objs, persons = [], []
        t_rel = time.perf_counter()
        if self.ema is not None:
            self.ema.tick(color.get_timestamp() / 1000.0)  # EMA dt = 앞 처리 프레임과의 카메라 시각 차이
        b = res.boxes
        if len(b):
            for (x1, y1, x2, y2), cf, ci in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                                                b.cls.cpu().numpy().astype(int)):
                name = self.names[ci]
                if name == "person":
                    persons.append((x1, y1, x2, y2))
                    continue
                if cf < s["conf"]:
                    continue
                u = min(max(int(round((x1 + x2) / 2)), 0), cw - 1)
                v = min(max(int(round((y1 + y2) / 2)), 0), ch - 1)
                du, dv = min(max(int(round(u * sx)), 0), dw - 1), min(max(int(round(v * sy)), 0), dh - 1)
                roi = None
                if calc.roi_median > 0:
                    f = calc.roi_median / 100.0
                    hw, hh = (x2 - x1) * f / 2, (y2 - y1) * f / 2
                    roi = (max(int((u - hw) * sx), 0), max(int((v - hh) * sy), 0),
                           min(int((u + hw) * sx), dw - 1), min(int((v + hh) * sy), dh - 1))
                z, ratio = pos3d.depth_at(depth_m, du, dv, roi, calc)
                zero = z <= 0
                raw = (np.full(3, np.nan) if zero else
                       np.array(rs.rs2_deproject_pixel_to_point(intr, [float(du), float(dv)], z)) * 1000.0)
                final = self.ema.update(name, raw, t_rel) if (self.ema is not None and not zero) else raw
                f3_method = f3_method_for(name)
                g = None
                if depth_mm is not None and not zero:  # F3: box = D3(윗면 + 최소 사각형), 그 밖 = D2(PCA 주축 수직)
                    box_d = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
                    if plane is not None and f3_method == "D3":
                        g = f023.grasp_d3(depth_mm, box_d, z * 1000.0, K, plane)
                    else:
                        g = f023.grasp(depth_mm, box_d, z * 1000.0, K, plane)
                    if g is not None:
                        g["method"] = f3_method if plane is not None else None
                        if g["grip_deg"] is not None:
                            pa, pb = f023.grip_segment(g, plane)
                            g["seg"] = [f023.project(pa, K), f023.project(pb, K)]
                objs.append({"cls": name, "conf": float(cf), "box": [float(x1), float(y1), float(x2), float(y2)],
                             "u": u, "v": v, "du": du, "dv": dv, "roi": roi, "zero": bool(zero),
                             "roi_valid": None if ratio is None else round(float(ratio), 3),
                             "z_mm": 0.0 if zero else float(z * 1000.0),
                             "xyz": [None if np.isnan(c) else round(float(c), 1) for c in final],
                             "f3_method": f3_method, "grasp": g})
        cap = self.plane_cap
        if cap is not None:  # F0: 평면 잡기 (1초어치 깊이를 모아 화소별 중앙값 → RANSAC)
            if not s["align"]:
                self.plane_cap = None
                self.message = "평면 잡기 취소: 정렬(A1 이상)이 켜져 있어야 합니다"
            else:
                ts = color.get_timestamp()
                if cap["t0"] is None:
                    cap["t0"] = ts
                cap["frames"].append(depth_raw)
                cap["boxes"] += [o["box"] for o in objs] + [list(p) for p in persons]
                if ts - cap["t0"] >= PLANE_S * 1000.0 - 1.0:
                    self.plane_cap = None
                    self.finish_plane(cap, K)
        t5 = time.perf_counter()

        # 고른 물체 따라가기: 같은 클래스 중 직전 위치에 가장 가까운 검출
        sel_idx = None
        target = self.selected  # 웹 요청이 도중에 None으로 바꿔도 이 프레임은 이 값으로
        if target:
            best = None
            for i, o in enumerate(objs):
                if o["cls"] != target["cls"]:
                    continue
                d = np.hypot(o["u"] - target["u"], o["v"] - target["v"])
                if d < 80 and (best is None or d < best[0]):
                    best = (d, i)
            if best:
                sel_idx = best[1]
                o = objs[sel_idx]
                target.update({"u": o["u"], "v": o["v"]})
                with self.slock:
                    self.hist.append(None if o["zero"] else tuple(o["xyz"]))

        # F4·F5 잡기 상태 판단 (기획서 4-2: 저장된 빈 작업대 평면 우선, 이상 경고 시 None으로 손목 높이 대체)
        self.f5.set_mode(s.get("e_mode", "E2"))
        hand_lms = None
        if hand_enabled and self.last_hand_lms is not None and (time.perf_counter() - self.last_hand_wall) <= 0.5:
            hand_lms = self.last_hand_lms
        f5_plane = plane if (plane and not self._plane_warn_text(plane)) else None
        f5_sel = self.f5_auto_step(objs, hand_lms is not None, color.get_timestamp() / 1000.0, float(K[0]), sel_idx, depth_mm)
        f5_res = self.f5.step(
            objs, hand_lms, depth_mm, K, f5_plane, color.get_timestamp(),
            is_new_hand=is_new_hand, frame_idx=self.nproc, preferred_idx=f5_sel,
        )
        f5_res["hand_on"] = hand_enabled
        f5_res["hand_ms"] = round(self.last_hand_ms, 1) if hand_enabled else None
        f5_res["hand_age"] = (self.nproc - self.last_hand_fid) if (hand_enabled and self.last_hand_fid >= 0) else None
        t5b = time.perf_counter()

        fr = {"color": color_img, "depth_raw": depth_raw, "depth_scale": self.depth_scale, "objs": objs,
              "persons": persons, "sel_idx": sel_idx, "cam_ts_ms": color.get_timestamp(), "global_ts": global_ts,
              "settings": s, "wall": time.time(), "f5": f5_res}
        # 지연 = 상태 결과(F1~F5) 나온 시각 - 카메라 시각 (기획서 7절; MJPEG 그리기는 백그라운드 스레드)
        latency = (time.time() * 1000.0 - fr["cam_ts_ms"]) if global_ts else None
        if self.viewers > 0:
            with self.rcond:
                self.render_job = (fr, s, self.rec_overlay())
                self.rcond.notify()
        t6 = time.perf_counter()

        valid_post = round(100.0 * np.count_nonzero(depth_raw) / depth_raw.size, 1)  # 계산에 쓴 깊이 (필터·정렬 후)
        draw_ms_val = self.last_draw_ms if self.viewers > 0 else 0.0
        with self.slock:
            self.perf.append({"filter_ms": (t1 - t0) * 1000, "align_ms": (t2 - t1) * 1000,
                              "yolo_ms": (t4 - t3) * 1000, "d3_ms": (t5 - t4) * 1000,
                              "f45_ms": (t5b - t5) * 1000, "hand_ms": self.last_hand_ms if hand_enabled else 0.0,
                              "draw_ms": draw_ms_val,
                              "calc_ms": (t5b - t0) * 1000, "proc_ms": (t6 - t0) * 1000, "latency_ms": latency})
            self.frame_times.append(time.perf_counter())
        with self.cond:
            self.objects = objs
            self.f5_latest = f5_res
            self.sel_idx = sel_idx
            self.persons = len(persons)
            self.valid_pre, self.valid_post = valid_pre, valid_post
            self.latest = fr
            self.last_frame_wall = fr["wall"]
            if self.viewers == 0:
                self.frame_id += 1
            self.cond.notify_all()
        if self.rec and self.rec["started"]:
            self.rec["frames"] += 1
            if persons:
                self.rec["person_frames"] += 1
            for o in objs:
                m = (o["grasp"] or {}).get("method") or o.get("f3_method")
                if m:
                    self.rec["f3_methods_seen"][o["cls"]] = m
            jfp = self.rec.get("jsonl_fp")
            if jfp is not None:
                hf = f5_res.get("hand")
                jrec = {
                    "frame": self.rec["frames"] - 1, "cam_ts_ms": round(fr["cam_ts_ms"], 3),
                    "wall_ms": round(fr["wall"] * 1000.0, 1),
                    "objects": [{"cls": o["cls"], "conf": round(o["conf"], 3), "xyz": o["xyz"],
                                 "f3_method": o["f3_method"],
                                 "grip_deg": None if not o.get("grasp") or o["grasp"]["grip_deg"] is None else round(o["grasp"]["grip_deg"], 1)}
                                for o in objs],
                    "hand": ({"hand_depth_mm": hf["hand_depth_mm"], "wrist_3d": hf["wrist_3d"],
                              "thumb_3d": hf["thumb_3d"], "index_3d": hf["index_3d"],
                              "d3_mm": hf["d3_mm"], "index_d3_mm": hf["index_d3_mm"],
                              "tips": {k: v["status"] for k, v in hf["tips"].items()}} if hf else None),
                    "f5_mode": f5_res["mode"], "f5_state": f5_res["state"],
                    "hidden_hold": f5_res["hidden_hold"], "obj_lift_mm": f5_res["obj_lift_mm"],
                }
                try:
                    jfp.write(json.dumps(jrec, ensure_ascii=False) + "\n")
                except OSError:
                    pass

    def finish_plane(self, cap, K):
        med = f023.median_depth(cap["frames"]) * (self.depth_scale * 1000.0)
        pl = f023.plane_from_depth(med, K, exclude=cap["boxes"])
        if pl is None:
            self.message = "평면을 못 잡았습니다: 깊이 점이 너무 적습니다"
            return
        pl.update({"at": dt.datetime.now().isoformat(timespec="seconds"), "by": cap["by"], "frames": len(cap["frames"]),
                   "seconds": PLANE_S, "excluded_boxes": len(cap["boxes"]), "K": [round(float(x), 3) for x in K],
                   "camera_fps": self.args.fps, "serial": self.caminfo.get("serial"),
                   "settings": {k: self.applied[k] for k in CALC_KEYS},
                   "method": f"화소별 중앙값 → {f023.PLANE_STEP}화소마다 한 점, RANSAC {f023.PLANE_ITERS}번·문턱 {f023.PLANE_THR_MM:g}mm → 안쪽 점 SVD",
                   "code": self.static["code"]["f023.py"]})
        self.plane = pl
        warn = ""
        if pl["inlier_ratio"] < 0.5:
            warn = f" — 주의: 평면 안쪽 점이 {pl['inlier_ratio'] * 100:.0f}%뿐입니다 (작업대가 화면의 절반이 안 되거나 물건이 많음)"
        if cap["boxes"]:
            warn += f" — 물체·사람 박스 {len(cap['boxes'])}개를 빼고 맞췄습니다 (빈 작업대에서 잡는 것이 기준)"
        try:
            tmp = PLANE_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(pl, f, ensure_ascii=False, indent=1)
            os.replace(tmp, PLANE_FILE)
        except OSError as e:
            warn += f" — plane.json에 남기지 못했습니다: {e}"
        n = pl["n"]
        self.message = (f"평면 잡음: {n[0]:+.4f}X {n[1]:+.4f}Y {n[2]:+.4f}Z {pl['d']:+.1f} = 0 (mm), 잔차 RMS {pl['rms_mm']:.2f}mm, "
                        f"안쪽 {pl['inlier_ratio'] * 100:.1f}%, 카메라 높이 {pl['camera_height_mm']:.0f}mm, 내려다보는 각 {pl['look_down_deg']:.1f}°" + warn)

    def rec_overlay(self):
        """영상 오른쪽 위에 그릴 녹화 표시 (글자, 색) 또는 None."""
        rec = self.rec
        if not rec:
            return None
        if not rec["started"]:
            if rec["cd_t0"] is not None:
                left = max(rec["countdown"] - (time.perf_counter() - rec["cd_t0"]), 0.0)
                return f"녹화 {left:.0f}초 뒤 시작 (카운트다운, 저장 안 함)", (0, 165, 255)
            return "녹화 곧 시작 (워밍업, 저장 안 함)", (0, 165, 255)
        el = time.perf_counter() - rec["t0"]
        if rec["until_stop"]:
            return f"녹화 {el:.1f}초 (멈춤 누를 때까지, 최대 {MAX_REC_S}초)", (0, 0, 255)
        return f"녹화 {el:.1f} / {rec['seconds']:.0f}초", (0, 0, 255)

    # ---------- 메인 루프 ----------
    def run(self):
        if not self.args.no_camera:
            self.open_camera()
        misses = 0
        while not self.stop:
            try:
                misses = self.step(misses)
            except Exception as e:  # noqa: BLE001 - 계산 스레드는 절대 죽지 않게
                self.message = f"처리 오류: {e}"
                time.sleep(0.5)
        if self.rec:
            self.finish_recording(reopen=False, stopped_by="화면 끄기")
        self.close_camera()
        with self.rcond:
            self.rcond.notify_all()
        if self.hand_worker is not None:
            self.hand_worker.close()
        for t in self.meta_threads:  # 꺼질 때도 녹화 .json은 끝까지 쓴다
            t.join(timeout=20)

    def step(self, misses):
        try:
            while True:
                cmd, arg = self.cmds.get_nowait()
                try:
                    self.handle(cmd, arg)
                except Exception as e:  # noqa: BLE001
                    self.message = f"명령 '{cmd}' 실패: {e}"
        except queue.Empty:
            pass
        if self.pipe is None:
            now = time.time()
            if self.released:
                if now >= self.released["until"] and now >= self.next_retry:
                    by = self.released["by"]
                    if self.open_camera():
                        self.released = None
                        self.message = f"{by}의 놓기 시간이 끝나 카메라를 다시 잡았습니다"
            elif not self.args.no_camera and now >= self.next_retry:
                self.open_camera()
            if self.pipe is None:
                self.set_placeholder("카메라를 놓았습니다" if self.released else "카메라가 열려 있지 않습니다")
                time.sleep(0.3)
                return misses
        s = self.sync_settings()
        ok, frames = self.pipe.try_wait_for_frames(3000)
        if not ok:
            misses += 1
            self.message = f"카메라에서 프레임이 오지 않습니다 ({misses}회)"
            if misses >= 3:
                if self.rec:
                    self.finish_recording(reopen=False, stopped_by="카메라 프레임 끊김")
                self.close_camera()
                self.next_retry = time.time() + RETRY_S
                self.message = f"프레임이 계속 안 와서 카메라를 놓았습니다. {RETRY_S}초마다 다시 잡아 봅니다"
            return misses
        self.process(frames, s)
        self.nproc += 1
        # 시작 후 1~10초 안에 깊이 있는 물체가 잡히면 색 범위를 그 물체에 한 번 맞춘다 (없으면 기본 0.3~0.9m 유지).
        # dashboard_state.json에 깊이 범위가 저장돼 있으면 하지 않는다 (auto_done이 처음부터 True)
        now = time.perf_counter()
        if self.t_first is None:
            self.t_first = now
        if not self.auto_done and now - self.t_first >= AUTO_RANGE_S[0]:
            r = self.auto_range(objects_only=True)
            if r or now - self.t_first >= AUTO_RANGE_S[1]:
                self.auto_done = True
            if r:
                self.change("자동 (시작)", f"깊이 범위 {r[0]}~{r[1]}m ({r[2]})", {"dmin": r[0], "dmax": r[1]})
        self.rec_tick()
        return 0

    def set_placeholder(self, text):
        with self.cond:
            self.jpeg = {"color": message_jpeg(text), "depth": message_jpeg(text)}
            self.frame_id += 1
            self.cond.notify_all()

    def handle(self, cmd, arg):
        if cmd == "release":
            if self.rec:
                self.message = "녹화 중에는 카메라를 놓을 수 없습니다"
                return
            now = time.time()
            self.released = {"by": arg["by"], "minutes": arg["minutes"], "at": now, "until": now + arg["minutes"] * 60}
            until = dt.datetime.fromtimestamp(self.released["until"]).strftime("%H:%M")
            self.message = f"카메라 놓는 중: {arg['by']}"
            self.close_camera(clear_info=True)
            self.message = (f"카메라 놓음: {arg['by']}, {until}에 자동으로 다시 잡음. "
                            "그동안 pos3d.py / record_bag.py를 쓸 수 있습니다")
        elif cmd == "grab":
            self.released = None
            if self.pipe is None:
                self.open_camera()
        elif cmd == "record":
            if self.pipe is None:
                self.message = "먼저 카메라를 잡으세요"
                return
            self.start_recording(**arg)
        elif cmd == "plane":
            if self.pipe is None:
                self.message = "먼저 카메라를 잡으세요"
            elif arg.get("clear"):
                self.plane = self.plane_cap = None
                self.message = "평면을 지웠습니다 (plane.json 파일은 그대로. 다시 켜면 그 평면을 읽습니다)"
            else:
                self.plane_cap = {"t0": None, "frames": [], "boxes": [], "by": arg["by"]}
                self.message = f"평면 잡는 중 ({PLANE_S:g}초)… 작업대를 비우고 손을 빼세요"
        elif cmd == "record_stop":
            if self.rec:
                self.finish_recording(stopped_by="멈춤 버튼")
        elif cmd == "f5_reset":
            if self.rec:  # 녹화(준비·카운트다운 포함) 중에는 거절: 대상 물체 잠금과 그 판의 전이 기록이 날아가지 않게
                if self.rec.get("started"):
                    self.rec.setdefault("f5_manual_resets", []).append(self._rec_mark(self.rec) | {"refused": True})
                self.message = "녹화 중에는 F5 초기화를 하지 않습니다 (녹화 시작 때 자동으로 초기화됨)"
            else:
                self.f5.reset_state()
                self.f5.selector.reset()
                self.f5_autotarget.reset()
                self.message = "F5 잡기 상태와 쉴 때 기준을 초기화했습니다 (0.5초 정지 후 자동 재설정)"
        elif cmd == "f5_auto":
            self.f5_auto = bool(arg["on"])
            self.f5_autotarget.reset()
            what = "대상·기준 자동 다시 잡기 " + ("켬" if self.f5_auto else "끔")
            self.message = what + (" (녹화 중에는 켜 두어도 쉽니다)" if self.f5_auto else "")
            with self.lock:
                self.last_change = {"by": arg["by"], "at": dt.datetime.now().strftime("%H:%M:%S"), "what": what}

    # ---------- 웹에서 읽는 값 ----------
    def status(self):
        with self.slock:
            perf_rows = list(self.perf)
            ft = list(self.frame_times)
            hist = list(self.hist)
        perf = {}
        if perf_rows:
            for k in perf_rows[0]:
                vals = [p[k] for p in perf_rows if p[k] is not None]
                perf[k] = round(float(np.median(vals)), 1) if vals else None
        fps = round((len(ft) - 1) / (ft[-1] - ft[0]), 2) if len(ft) > 2 and ft[-1] > ft[0] else None
        sel = None
        target = self.selected
        if target:
            vals = [h for h in hist if h is not None]
            sel = {"cls": target["cls"], "n": len(hist), "zero": len(hist) - len(vals)}
            if vals:
                a = np.array(vals)
                sel.update({"med": [round(float(x), 1) for x in np.median(a, axis=0)],
                            "std": [round(float(x), 2) for x in a.std(axis=0)]})  # 모표준편차 (ddof=0)
        with self.lock:
            s = dict(self.settings)
            last_change = dict(self.last_change)
        rec = None
        r1 = self.rec
        if r1:
            now = time.perf_counter()
            if r1["started"]:
                phase = "recording"
            elif r1["cd_t0"] is not None:
                phase = "countdown"
            else:
                phase = "warmup"
            el = now - r1["t0"] if r1["started"] else 0.0
            rec = {"file": os.path.relpath(r1["path"], HERE), "scene": r1["scene"],
                   "mode": r1["mode"], "phase": phase, "elapsed": round(el, 1),
                   "seconds": r1["seconds"], "until_stop": r1["until_stop"], "persons": r1["person_frames"],
                   "countdown_left": (round(max(r1["countdown"] - (now - r1["cd_t0"]), 0.0), 2)
                                      if phase == "countdown" else None),
                   "script": r1["script"], "cue": None, "guide": guide_public(r1.get("guide"))}
            if r1["steps"]:
                i, text, left, nxt = cue_at(r1["steps"], el)
                rec["cue"] = {"step": i + 1, "n": len(r1["steps"]), "text": text, "left_s": round(left, 2),
                              "next": nxt, "label": CUE_SCRIPTS[r1["script"]]["label"]}
        last_rec = None
        lr = self.last_rec
        if lr and time.time() - lr["at"] < LAST_REC_SHOW_S and not r1:
            last_rec = {k: v for k, v in lr.items() if k != "at"}
            last_rec["age_s"] = round(time.time() - lr["at"], 1)
        rel = None
        r0 = self.released  # 계산 스레드가 도중에 None으로 바꿔도 안전하게
        if r0:
            rel = {"by": r0["by"], "minutes": r0["minutes"],
                   "at": dt.datetime.fromtimestamp(r0["at"]).strftime("%H:%M"),
                   "until": dt.datetime.fromtimestamp(r0["until"]).strftime("%H:%M"),
                   "left_s": max(int(r0["until"] - time.time()), 0)}
        du = shutil.disk_usage(HERE)
        lf = self.last_frame_wall
        return {"camera_open": self.cam_open, "camera": self.caminfo, **self.static, "settings": s,
                "blur_person_persisted": self.persisted.get("blur_person"),  # None = 파일 없음 (다시 켜면 기본값 켬)
                "depth_range_persisted": ([self.persisted["dmin"], self.persisted["dmax"]]
                                          if all(k in self.persisted for k in PERSIST_RANGE_KEYS) else None),  # None = 다시 켜면 자동 맞춤
                "last_change": last_change, "step": step_name(s), "fps": fps, "perf": perf,
                "valid_pre_pct": self.valid_pre, "valid_post_pct": self.valid_post,
                "low_valid": self.valid_pre is not None and self.valid_pre < LOW_VALID_PCT,
                "objects": [{**{k: o[k] for k in ("cls", "conf", "u", "v", "zero", "roi_valid", "xyz", "f3_method")},
                             "grasp": ({k: (round(v, 1) if isinstance(v, float) else [round(x, 1) for x in v] if k == "pt" and v else v)
                                        for k, v in o["grasp"].items() if k != "seg"} if o.get("grasp") else None)}
                            for o in self.objects],
                "plane": self.plane, "plane_warning": self._plane_warn_text(), "plane_capturing": self.plane_cap is not None,
                "f45": ({k: v for k, v in self.f5_latest.items() if k != "hand"} | {
                    "hand": ({k: v for k, v in self.f5_latest["hand"].items() if k != "lms_uv"}
                             if self.f5_latest.get("hand") else None),
                    "recent_transitions": self.f5.transitions[-5:],
                    "auto": {"on": self.f5_auto, "active": bool(self.f5_auto and not self.rec),
                             "target_cls": self.f5.selector.locked_cls, "wait": self.f5_autotarget.wait},
                } if self.f5_latest else None),
                "notice": (self.notice["text"] if self.notice and time.time() < self.notice["until"] else None),
                "selected_index": self.sel_idx, "selected": sel, "persons": self.persons,
                "recording": rec, "last_recording": last_rec, "released": rel, "message": self.message,
                "viewers": self.viewers,
                "disk_free_gb": round(du.free / 1e9, 1), "disk_total_gb": round(du.total / 1e9, 1),
                "last_frame": dt.datetime.fromtimestamp(lf).strftime("%H:%M:%S.%f")[:-5] if lf else None,
                "last_frame_age_s": round(time.time() - lf, 1) if lf else None,
                "time": dt.datetime.now().strftime("%H:%M:%S")}

    def guide_full(self):
        """지금 녹화 중인 판의 안내 전체 (화면 띠 전용, 파일로 저장하지 않음). 녹화 중이 아니면 None."""
        r1 = self.rec
        if not r1 or not r1.get("guide"):
            return None
        return dict(r1["guide"], file=os.path.relpath(r1["path"], HERE))

    def snapshot(self):
        if not self.cam_open:
            self.message = "카메라를 놓은 상태라 스냅샷을 저장하지 않았습니다 (옛 프레임밖에 없음)"
            return None, self.message
        with self.cond:
            fr = self.latest
        if fr is None or time.time() - fr["wall"] > STALE_S:
            self.message = f"최근 {STALE_S:.0f}초 안의 프레임이 없어 스냅샷을 저장하지 않았습니다"
            return None, self.message
        cvis, dvis = fr.get("vis") or render(fr, fr["settings"], self.rec_overlay())
        st = self.status()
        day = os.path.join(SNAP_DIR, f"{dt.date.today():%Y%m%d}")
        os.makedirs(day, exist_ok=True)
        stem = f"{dt.datetime.fromtimestamp(fr['wall']):%H%M%S}_{st['step']}".replace(" ", "_")
        cv2.imwrite(os.path.join(day, stem + ".jpg"), np.hstack([cvis, dvis]))
        cv2.imwrite(os.path.join(day, stem + "_depth16.png"), fr["depth_raw"])  # 깊이 원본 16비트
        info = dict(st)
        info.update({"frame_wall_time": dt.datetime.fromtimestamp(fr["wall"]).isoformat(timespec="milliseconds"),
                     "cam_ts_ms": fr["cam_ts_ms"], "frame_settings": fr["settings"],
                     "objects_full": fr["objs"],
                     "note": "jpg는 화면 그대로(검출된 사람만 모자이크, 놓칠 수 있음. keep_objects면 얼굴 쪽이 아닌 물체 박스는 원본)."
                             " depth16.png는 계산에 쓴 깊이"
                             "(필터·정렬 후) 원본, depth_scale을 곱하면 m. 표준편차는 모표준편차(ddof=0)."})
        with open(os.path.join(day, stem + ".json"), "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1, default=str)
        self.message = f"스냅샷 저장: runs/dashboard/{os.path.basename(day)}/{stem}.jpg"
        return stem, self.message

    def auto_range(self, objects_only=False):
        """깊이 색 범위를 물체에 맞춘다: 깊이가 있는 검출 물체의 Z 최소 −0.15m ~ 최대 +0.25m.
        물체가 없으면 가까운 쪽 기준(유효 깊이 2~60 백분위). 반환 (가까움, 멀리, 기준) 또는 None."""
        fr = self.latest
        if fr is None:
            return None
        zs = [o["xyz"][2] / 1000.0 for o in fr["objs"] if not o["zero"] and o["xyz"][2]]
        if zs:
            lo, hi, how = min(zs) - 0.15, max(zs) + 0.25, f"물체 {len(zs)}개 기준"
        elif objects_only:
            return None
        else:
            d = fr["depth_raw"].astype(np.float32) * fr["depth_scale"]
            d = d[(d >= 0.1) & (d <= 4.0)]  # D435가 믿을 만한 범위 밖(포화값 65m 등)은 뺀다
            if d.size < 0.05 * fr["depth_raw"].size:
                return None  # 깊이가 거의 없는 장면이면 범위를 바꾸지 않는다
            lo, hi, how = np.percentile(d, 2), np.percentile(d, 60), "물체 없음, 가까운 쪽 2~60 백분위"
        lo = min(max(round(lo / 0.05) * 0.05, 0.1), 3.0)
        hi = min(max(round(hi / 0.05) * 0.05, lo + 0.2), 4.0)
        return round(lo, 2), round(hi, 2), how


def list_files():
    out = {"bags": [], "snapshots": []}
    if os.path.isdir(BAGS_DIR):
        for d in sorted(os.listdir(BAGS_DIR), reverse=True):
            p = os.path.join(BAGS_DIR, d)
            if os.path.isdir(p):
                for f in sorted(os.listdir(p)):
                    fp = os.path.join(p, f)
                    out["bags"].append({"path": f"{d}/{f}", "mb": round(os.path.getsize(fp) / 1e6, 1)})
    if os.path.isdir(SNAP_DIR):
        for d in sorted(os.listdir(SNAP_DIR), reverse=True):
            p = os.path.join(SNAP_DIR, d)
            if os.path.isdir(p):
                for f in sorted(os.listdir(p), reverse=True):
                    out["snapshots"].append({"path": f"{d}/{f}",
                                             "mb": round(os.path.getsize(os.path.join(p, f)) / 1e6, 2)})
    return out


def who(d):
    """설정을 바꾼 곳: 요청에 by가 있으면 그 이름, 없으면 주소."""
    by = str(d.get("by") or "").strip()[:40]
    return f"{by} ({request.remote_addr})" if by else f"이름 없음 ({request.remote_addr})"


def make_app(eng):
    app = Flask(__name__)

    @app.get("/")
    def index():
        return Response(PAGE, mimetype="text/html")

    @app.get("/stream/<kind>")
    def stream(kind):
        if kind not in ("color", "depth"):
            abort(404)

        def gen():
            last = -1
            if kind == "color":
                with eng.slock:
                    eng.viewers += 1
            try:
                while True:
                    with eng.cond:
                        eng.cond.wait_for(lambda: eng.frame_id != last, timeout=2.0)
                        last, data = eng.frame_id, eng.jpeg[kind]
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode()
                           + b"\r\n\r\n" + data + b"\r\n")
            finally:
                if kind == "color":
                    with eng.slock:
                        eng.viewers = max(eng.viewers - 1, 0)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/status")
    def api_status():
        return jsonify(eng.status())

    @app.post("/api/settings")
    def api_settings():
        d = request.get_json(force=True) or {}
        if d.get("default_mode"):  # "기본 모드" 단추: 시연 20판 때 설정으로 한 번에 (시연 모드·사람 모자이크는 그대로)
            if eng.change(who(d), "기본 모드 (시연 20판 설정)", dict(DEMO_DEFAULT), unless_rec=True):
                eng.message = ("기본 모드로 돌렸습니다: 단계 A5, 깊이 색 범위 0.5~0.95 m, conf 0.4, tumbler·box·mouse, 손 추적 켬, E2 "
                               "(시연 모드와 사람 모자이크는 그대로)")
                return jsonify(ok=True, message=eng.message)
            eng.message = "녹화 중에는 기본 모드로 돌리지 않습니다 (녹화 기록의 설정이 중간에 바뀌지 않게). 녹화가 끝난 뒤 다시 누르세요"
            return jsonify(ok=False, message=eng.message)
        up, what = {}, []
        if d.get("step") in STEP_SETTINGS:
            up.update(STEP_SETTINGS[d["step"]])
            what.append(f"단계 {d['step']}")
        if d.get("auto_range"):
            r = eng.auto_range()
            if r:
                up.update({"dmin": r[0], "dmax": r[1]})
                what.append(f"깊이 범위 자동 {r[0]}~{r[1]}m ({r[2]})")
            else:
                eng.message = "물체도 없고 0.1~4m 깊이가 화면의 5% 미만이라 자동 범위를 정하지 않았습니다 (카메라가 가려졌거나 너무 가까움)"
        for k in ("align", "filters", "blur_person", "keep_objects", "keep_hand", "hand_on", "demo_hide"):
            if k in d:
                up[k] = bool(d[k])
                what.append(k)
        if d.get("e_mode") in ("E0", "E1", "E2"):
            up["e_mode"] = d["e_mode"]
            what.append(f"F5 {d['e_mode']}")
        for k in ("roi_median", "roi_trim_cm", "ema", "conf", "dmin", "dmax", "roi_min_valid"):
            if k in d:
                up[k] = float(d[k])
                what.append(k)
        if "classes" in d:
            up["classes"] = str(d["classes"])
            what.append("classes")
        if up:
            # no_save: 깊이 슬라이더를 끄는 동안 보내는 값 (화면만 바꾸고 파일은 놓을 때 한 번). 켜고 끄는 설정이 섞여 있으면 저장한다
            eng.change(who(d), ", ".join(what), up, save=not (d.get("no_save") and not any(k in up for k in PERSIST_KEYS)))
        return jsonify(ok=True)

    @app.post("/api/select")
    def api_select():
        d = request.get_json(force=True) or {}
        objs = eng.objects
        o = None
        if "cls" in d and "u" in d:  # 표의 줄: 클래스와 위치로 (번호는 0.7초마다 바뀔 수 있음)
            cand = [x for x in objs if x["cls"] == d["cls"]]
            if cand:
                o = min(cand, key=lambda x: np.hypot(x["u"] - float(d["u"]), x["v"] - float(d["v"])))
        elif "x" in d:  # 화면 클릭: 그 점을 품은 가장 작은 박스
            x, y = float(d["x"]), float(d["y"])
            hit = [x_ for x_ in objs if x_["box"][0] <= x <= x_["box"][2] and x_["box"][1] <= y <= x_["box"][3]]
            o = min(hit, key=lambda b: (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1])) if hit else None
        with eng.slock:
            eng.hist.clear()
        eng.selected = {"cls": o["cls"], "u": o["u"], "v": o["v"]} if o else None
        return jsonify(ok=True, selected=eng.selected)

    @app.post("/api/notice")
    def api_notice():
        """컬러 화면 위에 글자를 크게 띄운다 (영상 파일에는 안 들어감). {"text": "...", "seconds": 20} / {"text": ""} = 지움"""
        d = request.get_json(force=True) or {}
        text = str(d.get("text", ""))[:60]
        eng.notice = {"text": text, "until": time.time() + min(max(float(d.get("seconds", 20)), 1.0), 300.0)} if text else None
        return jsonify(ok=True)

    @app.post("/api/plane")
    def api_plane():
        d = request.get_json(force=True) or {}
        eng.cmds.put(("plane", {"by": who(d), "clear": bool(d.get("clear"))}))
        return jsonify(ok=True)

    @app.post("/api/f5/auto")
    def api_f5_auto():
        d = request.get_json(force=True) or {}
        eng.cmds.put(("f5_auto", {"on": bool(d.get("on")), "by": who(d)}))
        return jsonify(ok=True)

    @app.post("/api/f5/reset")
    def api_f5_reset():
        eng.cmds.put(("f5_reset", None))
        return jsonify(ok=True)

    @app.post("/api/camera")
    def api_camera():
        d = request.get_json(force=True) or {}
        action = d.get("action")
        if action == "release":
            minutes = min(max(float(d.get("minutes", 10)), 1), 240)
            eng.cmds.put(("release", {"by": who(d), "minutes": minutes}))
        elif action == "grab":
            eng.cmds.put(("grab", None))
        else:
            return jsonify(ok=False, error="action은 release 또는 grab"), 400
        return jsonify(ok=True)

    @app.post("/api/record")
    def api_record():
        d = request.get_json(force=True) or {}
        if d.get("stop"):
            eng.cmds.put(("record_stop", None))
        else:
            mode = d.get("mode", "single")
            if mode not in ("points", "single", "train"):
                return jsonify(ok=False, error="mode는 points, single, train"), 400
            sec = float(d.get("seconds", 3))
            sec = 0.0 if (mode == "train" or sec <= 0) else min(max(sec, 0.5), 600)  # 0 = 멈춤 누를 때까지
            script = d.get("script") or None
            if script is not None and script not in CUE_SCRIPTS:
                return jsonify(ok=False, error=f"script는 {list(CUE_SCRIPTS)} 또는 없음"), 400
            cd = d.get("countdown")
            cd = default_countdown(script) if cd is None else float(cd or 0)  # 안 주면 시연 대본 10초, 다른 대본 5초, 없으면 0
            cd = min(max(cd, 0.0), MAX_COUNTDOWN_S)
            eng.cmds.put(("record", {"name": str(d.get("name", "scene")), "mode": mode, "seconds": sec,
                                     "note": str(d.get("note", "")), "script": script, "countdown": cd}))
        return jsonify(ok=True)

    @app.get("/api/scripts")
    def api_scripts():
        return jsonify({k: {"label": v["label"], "name": v["name"], "seconds": sum(s for s, _ in v["steps"]),
                            "steps": [{"seconds": s, "text": t} for s, t in v["steps"]]}
                        for k, v in CUE_SCRIPTS.items()})

    @app.get("/api/guide")
    def api_guide():
        # 화면 위쪽 띠에 쓸 안내 전체 (판 이름표·자리·행동). 녹화 준비~녹화 중에만 값이 있고, status·스냅샷에는 들어가지 않는다
        return jsonify(guide=eng.guide_full())

    @app.post("/api/snapshot")
    def api_snapshot():
        stem, msg = eng.snapshot()
        return jsonify(ok=stem is not None, stem=stem, message=msg)

    @app.get("/api/files")
    def api_files():
        return jsonify(list_files())

    @app.get("/dl/<area>/<path:p>")
    def download(area, p):
        base = {"bags": BAGS_DIR, "snap": SNAP_DIR}.get(area)
        if not base:
            abort(404)
        return send_from_directory(base, p, as_attachment=not p.endswith((".jpg", ".png", ".json")))

    return app


PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Jetson 비전 화면</title>
<style>
:root{--bg:#15171a;--panel:#1f2226;--line:#33373d;--text:#e6e6e6;--dim:#9aa0a6;--acc:#ffd24d;--ok:#5ad16a;--bad:#ff6b6b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,"Malgun Gothic",sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line)}
.bar{display:flex;gap:10px;align-items:center;padding:7px 14px;flex-wrap:wrap}
h1{font-size:16px;margin:0}.pill{padding:2px 10px;border-radius:99px;background:var(--panel);border:1px solid var(--line);white-space:nowrap}
.warn{background:#8e1b1b;color:#fff;padding:5px 14px;font-weight:600}.warn2{background:#6b4d00;color:#fff;padding:5px 14px}
.recband{padding:8px 14px;font-size:20px;font-weight:700;color:#fff;font-variant-numeric:tabular-nums}
.recband.warm{background:#b35c00}.recband.on{background:#c62828}.recband.done{background:#1e6b2e}.recband small{font-size:14px;font-weight:400;margin-left:10px}
.rec{color:#fff;background:#c62828;border-color:#c62828}
.toolbar{display:flex;gap:6px;align-items:center;padding:6px 14px;flex-wrap:wrap;border-top:1px solid var(--line)}
.toolbar .sep{width:1px;height:24px;background:var(--line);margin:0 4px}
main{display:grid;grid-template-columns:minmax(0,2.1fr) minmax(300px,1fr);gap:12px;padding:12px 14px}
@media(max-width:1100px){main{grid-template-columns:1fr}}
.views{display:grid;grid-template-columns:1fr 1fr;gap:8px}@media(max-width:700px){.views{grid-template-columns:1fr}}
.view img{width:100%;display:block;border:1px solid var(--line);background:#000;cursor:crosshair}
.cap{color:var(--dim);font-size:12px;margin:4px 0}
.legend{height:12px;border-radius:3px;background:linear-gradient(to right,#00007f,#0000ff 12.5%,#00ffff 37.5%,#ffff00 62.5%,#ff0000 87.5%,#7f0000)}
.legrow{display:flex;justify-content:space-between;font-size:12px;color:var(--dim)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin-bottom:10px}
.card h2{font-size:14px;margin:0 0 8px;color:var(--acc)}
.lower{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:10px;padding:0 14px 14px}
button{background:#2c3036;color:var(--text);border:1px solid #4a4f57;border-radius:6px;padding:5px 10px;cursor:pointer;font:inherit}
button:hover{border-color:var(--acc)}button.on{background:var(--acc);color:#111;border-color:var(--acc)}
button.danger{border-color:#c62828}button:disabled{opacity:.45;cursor:not-allowed}
button small{display:block;font-size:11px;opacity:.85;line-height:1.1}
input[type=number],input[type=text],select{background:#111316;color:var(--text);border:1px solid #4a4f57;border-radius:5px;padding:3px 6px;font:inherit}
input[type=number]{width:64px}input[type=range]{flex:1;min-width:120px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:5px 0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:2px 4px;border-bottom:1px solid var(--line);text-align:right}
td:first-child,th:first-child{text-align:left}tr.sel{background:#3a3313}tr.click{cursor:pointer}tr.click:hover{background:#2a2e34}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;font-variant-numeric:tabular-nums}.kv span:nth-child(odd){color:var(--dim)}
.msg{color:var(--acc);min-height:1.4em}.dim{color:var(--dim);font-size:12px}.bad{color:var(--bad);font-weight:600}
.files{max-height:220px;overflow:auto;font-size:12px}.files a{color:#8ab4f8}
.chips{display:flex;gap:4px;flex-wrap:wrap}.chip{padding:1px 8px;border-radius:99px;border:1px solid var(--line);color:var(--dim);font-size:12px}.chip.on{background:var(--acc);color:#111;border-color:var(--acc);font-weight:700}.ok{color:var(--ok);font-weight:600}
.view{position:relative}.cueov[hidden]{display:none}.cueov{position:absolute;left:0;right:0;top:0;aspect-ratio:4/3;pointer-events:none;display:flex;flex-direction:column;justify-content:center;align-items:center;text-shadow:0 0 6px #000,0 0 3px #000}
.cueov .cd{font-size:clamp(64px,12vw,200px);font-weight:800;color:#ffd24d;line-height:1;font-variant-numeric:tabular-nums}
.cueov .cdsub{font-size:clamp(16px,1.8vw,28px);font-weight:700;color:#fff;background:rgba(0,0,0,.55);padding:4px 14px;border-radius:8px;margin-top:8px}
.cueov .cuebox{position:absolute;left:0;right:0;bottom:0;background:rgba(0,0,0,.55);padding:6px 12px;color:#fff}
.cueov .cuetext{font-size:clamp(18px,2vw,34px);font-weight:800;line-height:1.2}
.cueov .cueleft{font-size:clamp(14px,1.3vw,22px);font-weight:700;color:#ffd24d;font-variant-numeric:tabular-nums}
.cueov .cuenext{font-size:clamp(13px,1.2vw,18px);color:#ccc}
.cueov .gbox{position:absolute;left:0;right:0;top:0;background:rgba(0,0,0,.5);padding:4px 12px;color:#fff;display:flex;flex-wrap:wrap;align-items:center;gap:2px 12px}
.cueov .gl{flex:1;min-width:0;text-align:left;line-height:1.2}
.cueov .gnum{font-size:clamp(14px,1.6vw,26px);font-weight:800;color:#ffd24d}
.cueov .gobj{font-size:clamp(26px,4vw,66px);font-weight:800;line-height:1.05;color:#fff;margin-left:10px;display:inline-block;white-space:nowrap}
.cueov .gplace{flex-basis:100%;text-align:left;font-size:clamp(12px,1.25vw,22px);font-weight:700;color:#cfe8ff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.cueov .gact{flex-basis:100%;text-align:left;font-size:clamp(12px,1.25vw,22px);font-weight:800;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.cueov .gcd{display:flex;align-items:center;gap:10px;flex:none}
.cueov .gcd .cd{font-size:clamp(44px,6.5vw,110px)}
.cueov .ghand{font-size:clamp(14px,1.6vw,26px);font-weight:800;color:#ff8a8a;line-height:1.15;text-align:left}
.cueov .gmini{position:absolute;right:6px;top:6px;max-width:62%;background:rgba(0,0,0,.6);border-radius:8px;padding:3px 9px;color:#fff;font-size:clamp(12px,1.2vw,20px);font-weight:700;text-align:right;line-height:1.25}
.cueov .gmini b{color:#ffd24d}
.cueov .gmini .gwait{color:#ff8a8a;font-size:1.25em;font-weight:800}
</style></head><body>
<header>
 <div class="bar"><h1>Jetson 비전 실시간 화면</h1><span class="pill" id="step">-</span><span class="pill" id="fps">FPS -</span>
  <span class="pill" id="cam">카메라 -</span><span class="pill" id="model">모델 -</span><span class="pill rec" id="recpill" hidden>● 녹화</span>
  <span class="dim" id="clock"></span></div>
 <div class="warn" id="usbwarn" hidden></div>
 <div class="warn" id="blurwarn" hidden>사람 모자이크 꺼짐 (다시 켜도 유지) — 화면과 스냅샷 jpg에 얼굴이 그대로 나옵니다. 시연·캡처 전에는 아래 "검출된 사람 모자이크"를 켜세요</div>
 <div class="warn" id="personwarn" hidden>이 모델에는 person 클래스가 없어 사람 모자이크가 되지 않습니다. 다른 사람이 화면에 없을 때만 쓰세요.</div>
 <div class="warn2" id="relwarn" hidden></div>
 <div class="recband" id="recband" hidden></div>
 <div class="toolbar"><span class="dim">개선 사다리</span><span id="steps"></span>
  <button id="defmode" title="시연 20판 설정으로 되돌림 (시연 모드·모자이크는 그대로)">기본 모드 (시연 설정)</button><span class="sep"></span>
  <button id="recbtn" title="아래 '녹화 설정'의 장면 이름·방식·길이로 녹화">● 녹화</button><button id="recstop">■ 멈춤</button>
  <button id="snapbtn">📷 스냅샷</button><span class="sep"></span><span class="dim" id="lastchange"></span></div>
</header>
<main>
 <section>
  <div class="views">
   <div class="view"><img id="imgc" src="/stream/color" alt="컬러"><div class="cueov" id="cueov" hidden></div><div class="cap">컬러: 박스·신뢰도·X/Y/Z(mm). 박스를 누르면 그 물체를 고릅니다(노란색). <b>검출된 사람만</b> 모자이크 (놓친 프레임은 원본). 물체 박스 안은 얼굴 쪽이 아니면 보이게 둡니다.</div></div>
   <div class="view"><img id="imgd" src="/stream/depth" alt="깊이">
    <div class="legend"></div><div class="legrow"><span>가까움 <b id="dminv">0.30</b> m</span><span>검정 = 깊이 없음</span><span>멀리 <b id="dmaxv">0.90</b> m</span></div>
    <div class="row" style="flex-wrap:nowrap">가까움 <input type="range" id="dmin" min="0.1" max="3" step="0.05" value="0.3"></div>
    <div class="row" style="flex-wrap:nowrap">멀리&nbsp;&nbsp;&nbsp; <input type="range" id="dmax" min="0.2" max="4" step="0.05" value="0.9"></div>
    <div class="row">색 범위 <button class="rng" data-r="0.3,0.9">0.3~0.9 m 작업대</button><button class="rng" data-r="0.3,2">0.3~2 m 넓게</button>
     <button id="autorange" title="깊이가 있는 검출 물체의 Z 최소−0.15m ~ 최대+0.25m. 물체가 없으면 가까운 쪽">자동 (물체 기준)</button></div>
    <div class="cap">회색 = 컬러 박스, 흰 십자 = 실제로 깊이를 읽은 픽셀, 흰 사각형 = 영역 중앙값 범위.</div></div>
  </div>
  <div class="card" style="margin-top:10px"><h2>검출된 물체 (줄을 누르면 선택)</h2>
   <table id="objs"><thead><tr><th>클래스</th><th>신뢰도</th><th>X</th><th>Y</th><th>Z (mm)</th><th>영역 유효*</th><th>F3</th><th>잡는 방향°</th><th>길쭉함</th></tr></thead><tbody></tbody></table>
   <div class="dim">* 영역 유효 = 계산에 쓴 깊이 기준. A3(필터)부터는 hole filling이 채운 값도 유효로 셉니다.</div>
   <div class="dim">잡는 방향 = F3 (box = D3 윗면 점 + 최소 사각형, 그 밖 = D2 PCA 주축의 수직; 사다리 D 기획 검수 채택 범위). 길쭉함이 1에 가까우면 주축이 없어 화살표가 돕니다 (세운 텀블러). 평면을 잡아야 나옵니다.</div>
   <div class="dim" id="persons"></div></div>
  <div class="card" style="margin-top:10px"><h2>F0 작업대 평면</h2>
   <div class="row"><button id="planecap">평면 잡기 (빈 작업대, 1초)</button> <button id="planeclr">지우기</button></div>
   <div class="kv" id="plane"><span>평면</span><span>없음</span></div>
   <div class="dim">작업대를 비우고 손을 뺀 뒤 누릅니다. 정렬(A1 이상)이 켜져 있어야 합니다. 카메라를 옮기면 다시 잡습니다. 녹화 .json에 같이 남습니다.</div></div>
 </section>
 <aside>
  <div class="card"><h2>수치 (최근 2초 중앙값)</h2><div class="kv" id="perf"></div>
   <div class="dim">웹 화면 값은 그리기 포함. 사다리 공식 수치는 화면 없는 pos3d.py --bag으로.</div></div>
  <div class="card"><h2>고른 물체 흔들림</h2><div class="kv" id="sel"><span>고른 물체</span><span>없음 (박스를 누르세요)</span></div>
   <div class="dim">표준편차는 모표준편차(ddof=0). A5는 EMA를 거친 값이라 평활로 줄어든 것.</div></div>
  <div class="card"><h2>알림</h2><div class="msg" id="msg"></div></div>
 </aside>
</main>
<section class="lower">
 <div class="card"><h2>단계 세부 옵션</h2>
  <div class="row"><label><input type="checkbox" id="align"> A1 정렬(align)</label></div>
  <div class="row"><label><input type="checkbox" id="roi"> A2 영역 중앙값</label> <input type="number" id="roi_median" value="30" min="5" max="100">% ±<input type="number" id="roi_trim_cm" value="5" min="0" max="50">cm</div>
  <div class="row"><label><input type="checkbox" id="filters"> A3 후처리 필터 (align 전)</label></div>
  <div class="row"><label><input type="checkbox" id="emaon"> A5 평균(EMA)</label> α(15fps 기준) <input type="number" id="ema" value="0.3" step="0.05" min="0.05" max="1"></div>
  <div class="row">신뢰도 ≥ <input type="number" id="conf" value="0.4" step="0.05" min="0.05" max="0.95"> <label><input type="checkbox" id="blur_person" checked> 검출된 사람 모자이크</label> <span class="dim">(켜고 끔은 다시 켜도 유지)</span></div>
  <div class="row"><label><input type="checkbox" id="keep_objects" checked> 물체 박스 안은 흐리지 않음</label> <label><input type="checkbox" id="keep_hand" checked> 손은 흐리지 않음</label> <span class="dim">(얼굴 쪽 1/3 닿으면 그대로 흐림)</span></div>
  <div class="row"><input type="text" id="classes" style="flex:1" title="찾을 클래스, 쉼표로 구분. all = 전부"><button id="applycls">적용</button></div>
  <div class="dim">설정은 서버에 하나뿐이라 보는 사람 모두에게 같이 바뀝니다. 봇은 /api/status만 읽습니다. A4(848×480 + High Accuracy)는 카메라 설정이라 record_bag.py로 따로 녹화합니다.</div></div>
 <div class="card"><h2>녹화 설정</h2>
  <div class="row">방식 <select id="rmode"><option value="points">측정점: P01, P02… 짧게 (기본 3초)</option>
   <option value="single">한 파일: 길이 지정</option><option value="train">학습용: ■ 멈춤 누를 때까지 (최대 5분)</option></select></div>
  <div class="row">대본 <select id="rscript"><option value="">대본 없음 (지시문 없이)</option></select></div>
  <div class="row">장면 <input type="text" id="rname" value="pos_10pt" style="width:140px"> <span class="dim" id="rnamehint">측정점 장면 이름</span></div>
  <div class="row"><span id="rsecrow">길이 <input type="number" id="rsec" value="3" min="0.5" step="0.5">초 (끝나면 자동 종료)</span>
   <span>카운트다운 <input type="number" id="rcd" value="0" min="0" max="15" step="1">초 <span class="dim">(이 동안 화면에 판 번호·물체·행동 안내를 띄움, 저장 안 함. 한 장면·학습용은 5초, 시연 대본은 10초, 측정점은 0)</span></span></div>
  <div class="dim" id="rscripthint"></div>
  <div class="row">메모 <input type="text" id="rnote" style="flex:1" placeholder="카메라 높이, 물체, 조명"></div>
  <div id="rtgt" class="dim"></div>
  <div class="bad" id="rwarn">녹화 파일은 원본입니다 → 화면에 사람이 없을 때만 녹화하세요.</div>
  <div class="dim">record_bag.py와 같은 .db3 + .json (bags/날짜_장면/). 누르면 카메라를 녹화 모드로 다시 여느라 1~2초 화면이 멈추고, 이어서 1초 워밍업과 카운트다운(주황 표시, 저장 안 함) 뒤 빨간 REC부터 저장됩니다. 대본을 고르면 길이는 대본 합계로 정해지고, 지시문은 컬러 화면 위에 크게 나옵니다 (영상 파일에는 안 들어감, 바뀐 시각은 .json의 cue_events). 끝날 때도 파일을 닫느라 1~2초 멈춥니다. 640×480은 분당 약 0.46GB.</div></div>
 <div class="card"><h2>카메라 · 장치</h2><div class="kv" id="caminfo"></div>
  <div class="row" style="margin-top:6px">누가 <input type="text" id="relby" placeholder="이름" style="width:90px"> <input type="number" id="relmin" value="10" min="1" max="240">분
   <button id="release" class="danger">카메라 놓기</button><button id="grab">다시 잡기</button></div>
  <div class="dim">카메라는 한 프로그램만 열 수 있습니다. 놓으면 그 시간 동안 pos3d.py / record_bag.py를 쓸 수 있고, 시간이 지나면 자동으로 다시 잡습니다.</div></div>
 <div class="card"><h2>저장된 파일 <button id="refresh" style="float:right;padding:1px 8px">새로고침</button></h2>
  <div class="dim" id="disk"></div><div class="files" id="files"></div></div>
 <div class="card"><h2>F4 손 추적 · F5 잡기 판단</h2>
  <div class="row"><span class="dim">사다리 E</span><button class="emode" data-e="E0">E0 박스 겹침</button><button class="emode" data-e="E1">E1 손끝 3D 거리</button><button class="emode" data-e="E2">E2 가림·디바운스·높이</button></div>
  <div class="row"><label><input type="checkbox" id="hand_on" checked> F4 손 추적 켜기 (격프레임)</label> <button id="f5reset">기준·상태 초기화</button> <label title="녹화 중이 아니고 손이 화면 밖일 때: 물체가 바뀌면 대상을, 옮겨지면 기준을 스스로 다시 잡습니다. 잡고 있는 중에는 바꾸지 않습니다. 녹화 중에는 쉽니다 (녹화는 이름 끝으로 대상을 정함)."><input type="checkbox" id="f5auto" checked> 물체 바뀌면 자동으로</label></div>
  <div class="row"><label><input type="checkbox" id="demo_hide"> 시연 모드: F5 상태 가리기</label> <span class="dim">(화면에서만 가림. 계산과 녹화 기록은 그대로)</span></div>
  <div class="kv" id="f45info"><span>손 검출 (MediaPipe)</span><span>—</span><span>검지 끝 – 물체 3D 거리</span><span>—</span>
   <span>손가락 가려짐</span><span>엄지 — · 검지 — · 중지 — · 약지 — · 소지 —</span><span>대상 물체 / 기준</span><span>—</span></div>
  <div class="dim" style="margin-top:6px">잡기 상태 (기획서 F5)</div>
  <div class="chips" id="f5chips"><span class="chip" data-st="없음">없음</span><span class="chip" data-st="접근">접근</span><span class="chip" data-st="접촉">접촉</span><span class="chip" data-st="잡기">잡기</span><span class="chip" data-st="들기">들기</span><span class="chip" data-st="내려놓음">내려놓음</span><span class="chip" data-st="놓기">놓기</span></div>
  <div class="dim">MediaPipe(complexity 0, 별도 프로세스)는 모자이크 전 원본 프레임에서 돌고, 모자이크는 화면·저장 jpg에만 겁니다.</div></div>
</section>
<script>
const $=id=>document.getElementById(id);
const BY='화면';
const post=(u,b)=>fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.assign({by:BY},b||{}))}).then(r=>r.json());
const STEPS=[['A0','기본형'],['A1','정렬'],['A2','영역 중앙값'],['A3','필터'],['A5','평균(EMA)']];
STEPS.forEach(([s,t])=>{const b=document.createElement('button');b.innerHTML=`${s}<small>${t}</small>`;b.dataset.step=s;b.onclick=()=>post('/api/settings',{step:s}).then(poll);$('steps').appendChild(b)});
let editing=false,dragging=false;
function sendCalc(){post('/api/settings',{align:$('align').checked,roi_median:$('roi').checked?+$('roi_median').value:0,
 roi_trim_cm:+$('roi_trim_cm').value,filters:$('filters').checked,ema:$('emaon').checked?+$('ema').value:0,
 conf:+$('conf').value,blur_person:$('blur_person').checked,keep_objects:$('keep_objects').checked,
 keep_hand:$('keep_hand').checked,hand_on:$('hand_on').checked,demo_hide:$('demo_hide').checked}).then(poll)}
['align','roi','filters','emaon','blur_person','keep_objects','keep_hand','hand_on','demo_hide'].forEach(id=>$(id).onchange=sendCalc);
document.querySelectorAll('button.emode').forEach(b=>b.onclick=()=>post('/api/settings',{e_mode:b.dataset.e}).then(poll));
$('f5reset').onclick=()=>post('/api/f5/reset',{}).then(poll);
$('f5auto').onchange=()=>post('/api/f5/auto',{on:$('f5auto').checked}).then(poll);
document.querySelectorAll('button.rng').forEach(b=>b.onclick=()=>{const [a,z]=b.dataset.r.split(',').map(Number);post('/api/settings',{dmin:a,dmax:z}).then(poll)});
['roi_median','roi_trim_cm','ema','conf','classes'].forEach(id=>{$(id).onfocus=()=>editing=true;$(id).onblur=()=>editing=false});
['roi_median','roi_trim_cm','ema','conf'].forEach(id=>$(id).onchange=sendCalc);
$('applycls').onclick=()=>post('/api/settings',{classes:$('classes').value}).then(poll);
function depthRange(save){$('dminv').textContent=(+$('dmin').value).toFixed(2);$('dmaxv').textContent=(+$('dmax').value).toFixed(2);
 post('/api/settings',Object.assign({dmin:+$('dmin').value,dmax:+$('dmax').value},save?{}:{no_save:true}))}
['dmin','dmax'].forEach(id=>{$(id).oninput=()=>depthRange(false);$(id).onchange=()=>depthRange(true);$(id).onpointerdown=()=>dragging=true;$(id).onpointerup=()=>dragging=false});
$('planecap').onclick=()=>post('/api/plane',{}).then(poll);
$('planeclr').onclick=()=>post('/api/plane',{clear:true}).then(poll);
$('autorange').onclick=()=>post('/api/settings',{auto_range:true}).then(poll);
$('defmode').onclick=()=>post('/api/settings',{default_mode:true}).then(r=>{if(r&&r.message)$('msg').textContent=r.message;poll()});
$('imgc').onclick=e=>{const r=e.target.getBoundingClientRect();const x=(e.clientX-r.left)*e.target.naturalWidth/r.width,y=(e.clientY-r.top)*e.target.naturalHeight/r.height;post('/api/select',{x,y}).then(poll)};
$('release').onclick=()=>post('/api/camera',{action:'release',by:$('relby').value||'화면',minutes:+$('relmin').value}).then(poll);
$('grab').onclick=()=>post('/api/camera',{action:'grab'}).then(poll);
$('recbtn').onclick=()=>{const sc=SCRIPTS[$('rscript').value],nm=$('rname').value.trim();
 if(sc&&sc.name.endsWith('_')&&(nm.endsWith('_')||nm===sc.name.slice(0,-1))){alert('장면 이름에 물체를 직접 쓰세요 (예: '+sc.name+'tumbler). 폴더 이름이 곧 클래스 기준입니다.');$('rname').focus();return}
 post('/api/record',{name:nm,mode:$('rmode').value,seconds:+$('rsec').value,note:$('rnote').value,
  script:$('rscript').value||null,countdown:+$('rcd').value||0}).then(()=>{poll();setTimeout(files,800)})};
const esc=t=>String(t).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let SCRIPTS={};
fetch('/api/scripts').then(r=>r.json()).then(d=>{SCRIPTS=d;Object.entries(d).forEach(([k,v])=>{const o=document.createElement('option');o.value=k;o.textContent=v.label;$('rscript').appendChild(o)})});
const RWARN0='녹화 파일은 원본입니다 → 화면에 사람이 없을 때만 녹화하세요.';
$('rname').oninput=()=>{$('rname').style.borderColor='';tgtWarn()};
function sceneTarget(n){const p=n.trim().toLowerCase().replace(/[^0-9a-z_\-가-힣]/g,'_').split('_').filter(x=>x);while(p.length&&/^r?\d+$/.test(p[p.length-1]))p.pop();
 const t=p.length?p[p.length-1]:'';return ['tumbler','box','mouse'].includes(t)?t:null}
function tgtWarn(){const t=sceneTarget($('rname').value),e=$('rtgt');if(t){e.className='dim';e.textContent='F5 대상 물체: '+t+' (녹화 시작 때 F5 자동 초기화)'}
 else{e.className='bad';e.textContent='경고: 이름 끝이 tumbler·box·mouse가 아닙니다 → F5 대상이 정해지지 않고 처음 보인 물체에 잠깁니다 (예: demo20_07_box, demo20_07_box_r2)'}}
setInterval(tgtWarn,500);
$('rscript').onchange=()=>{const k=$('rscript').value,sc=SCRIPTS[k];$('rsec').disabled=!!sc;
 if(!sc){$('rscripthint').textContent='';$('rwarn').textContent=RWARN0;$('rcd').value=0;$('rname').style.borderColor='';modeUI();return}
 $('rmode').value=k==='train'?'train':'single';modeUI();$('rsec').value=sc.seconds;$('rsecrow').style.display='';$('rcd').value=k.startsWith('demo_')?10:5;
 $('rname').value=sc.name;
 if(sc.name.endsWith('_')){$('rname').style.borderColor='#ffd24d';$('rname').focus();
  $('rnamehint').textContent=k==='train'?'물체·세션을 직접 쓰기 (예: train_tumbler_s1, train_box_s2, val_mouse)':k.startsWith('demo_')?'회차 번호와 물체를 직접 쓰기 (예: demo20_01_box, demo20_02_mouse)':`물체를 직접 쓰기 (예: ${sc.name}tumbler, ${sc.name}box, ${sc.name}mouse)`}
 else{$('rname').style.borderColor='';$('rnamehint').textContent='이름 그대로'}
 $('rwarn').textContent='녹화 파일은 원본입니다 → 손은 괜찮지만 얼굴이 화면에 안 나오게 하세요.';
 $('rscripthint').textContent=`대본을 고르면 방식은 "${k==='train'?'학습용':'한 파일'}"(측정점 P01 번호 없음), 길이는 대본 합계 ${sc.seconds}초로 정해지고 끝나면 자동 종료됩니다. `+
  sc.steps.map(x=>`${x.seconds}초 ${x.text}`).join(' → ')};
$('recstop').onclick=()=>post('/api/record',{stop:true});
$('snapbtn').onclick=()=>post('/api/snapshot').then(r=>{$('msg').textContent=r.message;files()});
$('refresh').onclick=files;
function modeUI(){const m=$('rmode').value;$('rsecrow').style.display=m==='train'&&!$('rscript').value?'none':'';
 $('rcd').value=m==='points'?0:($('rscript').value||'').startsWith('demo_')?10:5;
 if(m==='points'){$('rsec').value=3;$('rnamehint').textContent='측정점 장면 이름 (예: pos_10pt)'}
 else if(m==='single'){$('rsec').value=10;$('rnamehint').textContent='파일 이름'}
 else{if(!$('rname').value.startsWith('train_')&&!$('rname').value.startsWith('val_'))$('rname').value='train_tumbler';$('rnamehint').textContent='예: train_tumbler, train_box, train_mouse'}
 const sc=SCRIPTS[$('rscript').value];if(sc)$('rsec').value=sc.seconds}
$('rmode').onchange=()=>{if($('rmode').value==='points'&&$('rscript').value){$('rscript').value='';$('rscript').onchange()}modeUI()};
const f1=v=>v==null?'—':(+v).toFixed(1), f2=v=>v==null?'—':(+v).toFixed(2);
// 녹화 시작 안내 (화면 위쪽 반투명 띠로만 겹쳐 띄움 → 매트 가운데는 보임. 영상 파일에는 안 들어감): 몇 번째 판 · 잡을 물체 · 놓는 자리 · 할 행동 · 남은 초 · "손은 화면 밖"
// status의 guide에는 판 번호와 물체만 있다. 판 이름표·자리·행동은 /api/guide에서 녹화마다 한 번 받아 띠에만 쓴다 (스냅샷에 안 남음)
let GFULL=null,GWAIT=null;
function guideOf(r){const g=r.guide;if(!g)return null;
 if(GFULL&&GFULL.file===r.file)return GFULL;
 if(GWAIT!==r.file){GWAIT=r.file;fetch('/api/guide').then(x=>x.json()).then(x=>{if(x.guide)GFULL=x.guide;else GWAIT=null}).catch(()=>{GWAIT=null})}
 return Object.assign({scene:r.scene},g)}
function guideNum(g){return g.in_plan&&g.n?`${g.n} / ${g.total}번째`+(g.trial_id?` (${esc(g.trial_id)})`:'')+(g.retake?' · 다시 찍기':''):esc(g.scene||'')}
function guideBig(r){const g=guideOf(r),left=Math.ceil(r.countdown_left)||'시작';
 if(!g)return `<div class="cd">${left}</div><div class="cdsub">곧 녹화 시작 (아직 저장 안 함)</div>`;
 return `<div class="gbox"><div class="gl"><div class="gnum">${guideNum(g)}<span class="gobj">${esc(g.obj_ko||'물체: 이름에 없음')}</span></div>`+
  `</div><div class="gcd"><span class="cd">${left}</span><span class="ghand">손은<br>화면 밖<br><small>아직 저장 안 함</small></span></div>`+
  (g.place?`<div class="gplace">${esc(g.place)}</div>`:'')+(g.action?`<div class="gact">${esc(g.action)}</div>`:'')+`</div>`}
function guideMini(r){const g=guideOf(r);if(!g)return '';
 const wait=(r.script||'').startsWith('demo_')&&r.elapsed<3?`<br><span class="gwait">손 밖 ${Math.ceil(3-r.elapsed)}초 더</span>`:'';  // 시연 대본 첫 3초: 손 밖 정지 (기준 확보)
 return `<div class="gmini"><b>${guideNum(g)}</b>`+(g.obj_ko?' · '+esc(g.obj_ko):'')+(g.action?'<br>'+esc(g.action):'')+wait+'</div>'}
function cueUI(s){const r=s.recording,lr=s.last_recording,ov=$('cueov');let h=null;
 const nt=s.notice?`<div class="cd" style="font-size:clamp(28px,5vw,84px);color:#fff;background:rgba(0,0,0,.6);padding:6px 18px;border-radius:12px;margin-bottom:10px">${esc(s.notice)}</div>`:'';
 if(r&&r.phase==='warmup')h='<div class="cdsub">녹화 준비 중… (저장 안 함)</div>';
 else if(r&&r.phase==='countdown')h=nt+guideBig(r);
 else if(r&&r.phase==='recording'){h=(r.elapsed<1.5?'<div class="cd">시작</div>':'')+guideMini(r);const c=r.cue;
  if(c)h+=`<div class="cuebox"><div class="cueleft">${esc(r.scene)} · ${c.step}/${c.n} · 다음 단계까지 ${Math.ceil(c.left_s)}초 · 전체 ${Math.floor(r.elapsed)} / ${r.seconds.toFixed(0)}초</div>`+
   `<div class="cuetext">${esc(c.text)}</div><div class="cuenext">${c.next?'다음: '+esc(c.next):'마지막 단계 · 끝나면 자동 종료'}</div></div>`;
  if(!h)h=null}
 else if(!r&&lr&&lr.age_s<3)h='<div class="cd" style="font-size:clamp(40px,7vw,120px)">끝</div>';
 if(r&&r.phase==='warmup')h=nt+h;
 if(h==null&&nt)h=nt;
 if(h==null){ov.hidden=true;ov.innerHTML=''}else{ov.hidden=false;if(ov.innerHTML!==h)ov.innerHTML=h}}
let fast=false;
function loop(){poll().finally(()=>setTimeout(loop,fast?250:700))}
function poll(){return fetch('/api/status').then(r=>r.json()).then(s=>{
 fast=!!s.recording||!!(s.last_recording&&s.last_recording.age_s<3);cueUI(s);
 const st=s.settings;$('step').textContent='단계: '+s.step;$('fps').textContent='FPS '+(s.fps??'-');
 $('cam').textContent=s.camera_open?'카메라 잡음':'카메라 놓음';$('model').textContent=`모델: ${s.model} · ${s.runtime} · ${s.imgsz}`;
 $('clock').textContent=`지금 ${s.time} · 마지막 프레임 ${s.last_frame??'—'}`+(s.last_frame_age_s>2?` (${s.last_frame_age_s}초 전)`:'');
 const usb=(s.camera||{}).usb;const u=$('usbwarn');
 if(usb&&usb.startsWith('2')){u.hidden=false;u.textContent=`USB ${usb} 연결: 640×480 15fps 제한. 측정값에 "USB ${usb}" 조건을 적으세요`}else u.hidden=true;
 $('personwarn').hidden=s.person_class!==false||!st.blur_person;
 $('blurwarn').hidden=st.blur_person!==false;
 const rl=s.released,w=$('relwarn');if(rl){w.hidden=false;w.textContent=`카메라 놓음: ${rl.by}, ${rl.at}부터 ${rl.until}까지 (${Math.ceil(rl.left_s/60)}분 남음, 지나면 자동으로 다시 잡음)`}else w.hidden=true;
 document.querySelectorAll('#steps button').forEach(b=>b.classList.toggle('on',b.dataset.step===s.step));
 const lc=s.last_change||{};$('lastchange').textContent=`마지막 설정 변경: ${lc.by??'—'} ${lc.at??''} (${lc.what??''})`;
 if(!editing){$('align').checked=st.align;$('roi').checked=st.roi_median>0;if(st.roi_median>0)$('roi_median').value=st.roi_median;
  $('roi_trim_cm').value=st.roi_trim_cm;$('filters').checked=st.filters;$('emaon').checked=st.ema>0;if(st.ema>0)$('ema').value=st.ema;
  $('conf').value=st.conf;$('blur_person').checked=st.blur_person;$('keep_objects').checked=st.keep_objects;
  $('keep_hand').checked=st.keep_hand!==false;$('hand_on').checked=!!st.hand_on;$('demo_hide').checked=!!st.demo_hide;$('classes').value=st.classes}
 document.querySelectorAll('button.emode').forEach(b=>b.classList.toggle('on',b.dataset.e===st.e_mode));
 const f45=s.f45;
 if(f45&&f45.auto&&document.activeElement!==$('f5auto'))$('f5auto').checked=!!f45.auto.on;
 if(f45&&st.demo_hide){$('f45info').innerHTML=`<span>손 검출 (MediaPipe)</span><span>${f45.hand_on?'켜짐':'꺼짐'}</span><span>F5 상태</span><span><b>시연 모드: 가림</b> (거리·가려짐·기준·들림·상태를 화면에 내지 않음)</span>`;
  document.querySelectorAll('#f5chips .chip').forEach(c=>c.classList.remove('on'));}
 else if(f45){const h=f45.hand;
  const tipStr=h&&h.tips?['4','8','12','16','20'].map(k=>{const t=h.tips[k];if(!t)return '';const c=t.status==='보임'?'ok':(t.status==='가려짐'?'bad':'dim');return `${t.name} <span class="${c}">${t.status}</span>`}).join(' · '):'엄지 — · 검지 — · 중지 — · 약지 — · 소지 —';
  const refStr=f45.ref_ready&&f45.ref?`<b class=ok>기준 잡힘</b> · ${f45.ref.cls} (Z ${f45.ref.z_mm}mm, 두께 ${f45.ref.thick_mm}mm, 높이 ${f45.ref.h_mm??'—'}mm)`:'<b class=bad>기준 대기</b> (시작 3초 손 밖 정지 필요)';
  $('f45info').innerHTML=`<span>손 검출 (MediaPipe)</span><span>${h?`<b class=ok>검출됨</b> (${f1(f45.hand_ms)}ms, age ${f45.hand_age??'—'})`:(f45.hand_on?`없음 (${f1(f45.hand_ms)}ms)`:'꺼짐')}</span>
  <span>검지 끝 – 물체 3D 거리</span><span>${h&&h.index_d3_mm!=null?f1(h.index_d3_mm)+' mm':'—'}${h&&h.pinch_mm!=null?' (엄지-검지 '+f1(h.pinch_mm)+'mm)':''}</span>
  <span>손가락 가려짐</span><span>${tipStr}</span>
  <span>대상 물체 / 기준</span><span>${refStr}${f45.hidden_hold?' · <b>손 숨음 쥠</b>':''}${f45.obj_lift_mm!=null?' · 들림 '+f1(f45.obj_lift_mm)+'mm':''}</span>`;
  document.querySelectorAll('#f5chips .chip').forEach(c=>c.classList.toggle('on',c.dataset.st===f45.state));
 }
 if(!dragging){$('dmin').value=st.dmin;$('dmax').value=st.dmax;$('dminv').textContent=(+st.dmin).toFixed(2);$('dmaxv').textContent=(+st.dmax).toFixed(2)}
 const p=s.perf||{};const low=s.low_valid;
 $('perf').innerHTML=`<span>FPS</span><span>${s.fps??'—'}</span>
 <span>처리 전체 (그리기 포함)</span><span>${f1(p.proc_ms)} ms</span><span>계산만 (그리기 제외)</span><span>${f1(p.calc_ms)} ms</span>
 <span>YOLO</span><span>${f1(p.yolo_ms)} ms</span><span>필터</span><span>${f1(p.filter_ms)} ms</span><span>정렬</span><span>${f1(p.align_ms)} ms</span>
 <span>3D 계산</span><span>${f1(p.d3_ms)} ms</span><span>F4·F5</span><span>${f1(p.f45_ms)} ms (손 프로세스 ${f1(p.hand_ms)} ms)</span>
 <span>그리기·JPEG (비동기)</span><span>${f1(p.draw_ms)} ms${s.viewers?'':' (보는 사람 없음: 건너뜀)'}</span>
 <span>지연 (처리 끝 − 카메라 시각)</span><span>${f1(p.latency_ms)} ms</span>
 <span>깊이 유효 (센서, 필터 전)</span><span class="${low?'bad':''}">${s.valid_pre_pct??'—'} %${low?' — 카메라가 너무 가깝거나 가려짐':''}</span>
 <span>깊이 유효 (계산에 쓴 값, 필터·정렬 후)</span><span>${s.valid_post_pct??'—'} %</span>`;
 const tb=$('objs').tBodies[0];tb.innerHTML='';(s.objects||[]).forEach((o,i)=>{const tr=document.createElement('tr');tr.className='click'+(i===s.selected_index?' sel':'');
  const fm=(o.grasp&&o.grasp.method)||o.f3_method||'—';
  tr.innerHTML=`<td>${o.cls}</td><td>${o.conf.toFixed(2)}</td>`+(o.zero?'<td colspan=3 class=bad>깊이 0</td>':`<td>${f1(o.xyz[0])}</td><td>${f1(o.xyz[1])}</td><td>${f1(o.xyz[2])}</td>`)+`<td>${o.roi_valid==null?'1픽셀':(o.roi_valid*100).toFixed(0)+'%'}</td><td>${fm}</td>`+(o.grasp&&o.grasp.grip_deg!=null?`<td>${o.grasp.grip_deg.toFixed(0)}</td><td>${o.grasp.elong.toFixed(1)}</td>`:'<td colspan=2 class=dim>—</td>');
  tr.onclick=()=>post('/api/select',{cls:o.cls,u:o.u,v:o.v}).then(poll);tb.appendChild(tr)});
 const pl=s.plane;$('plane').innerHTML=s.plane_capturing?'<span>평면</span><span>잡는 중…</span>':(pl?`<span>평면 식 (mm)</span><span>${pl.n[0].toFixed(4)}·X ${pl.n[1]<0?'−':'+'} ${Math.abs(pl.n[1]).toFixed(4)}·Y ${pl.n[2]<0?'−':'+'} ${Math.abs(pl.n[2]).toFixed(4)}·Z + ${pl.d.toFixed(1)} = 0</span>
 <span>잔차 RMS</span><span>${pl.rms_mm.toFixed(2)} mm (안쪽 점 ${(pl.inlier_ratio*100).toFixed(1)}%)</span><span>카메라 높이 / 내려다보는 각</span><span>${pl.camera_height_mm.toFixed(0)} mm / ${pl.look_down_deg.toFixed(1)}°</span>
 <span>잡은 때</span><span>${pl.at.replace('T',' ')}${pl.loaded_from_file?' (저장된 평면을 읽음. 카메라를 옮겼으면 다시 잡기)':''}</span>`:'<span>평면</span><span>없음 (평면 잡기를 누르세요)</span>');
 $('persons').textContent=s.persons?`사람 ${s.persons}명 검출 → 모자이크 (검출된 사람만)`:'';
 const se=s.selected;$('sel').innerHTML=se?`<span>고른 물체</span><span>${se.cls} (최근 ${se.n}프레임, 깊이 0: ${se.zero})</span>`+
  (se.med?`<span>중앙값 X/Y/Z</span><span>${se.med.map(f1).join(' / ')} mm</span><span>표준편차 X/Y/Z</span><span>${se.std.map(f2).join(' / ')} mm</span>`:'<span>값</span><span>깊이 있는 프레임 없음</span>')
  :'<span>고른 물체</span><span>없음 (박스를 누르세요)</span>';
 const c=s.camera||{},cc=c.color||{},cd=c.depth||{};$('caminfo').innerHTML=s.camera_open?`<span>카메라</span><span>${c.name??'—'} (${c.serial??''})</span>
 <span>USB</span><span class="${(c.usb||'').startsWith('2')?'bad':''}">${c.usb??'—'}</span><span>펌웨어</span><span>${c.firmware??'—'}</span>
 <span>컬러</span><span>${cc.w??'—'}×${cc.h??''} @${c.fps??''}</span><span>컬러 fx / fy</span><span>${f2(cc.fx)} / ${f2(cc.fy)}</span><span>컬러 cx / cy</span><span>${f2(cc.cx)} / ${f2(cc.cy)}</span>
 <span>깊이</span><span>${cd.w??'—'}×${cd.h??''}</span><span>깊이 fx / fy</span><span>${f2(cd.fx)} / ${f2(cd.fy)}</span><span>깊이 cx / cy</span><span>${f2(cd.cx)} / ${f2(cd.cy)}</span>
 <span>프리셋</span><span>${c.visual_preset??'—'}</span><span>전원 모드</span><span>${s.power}</span>`:`<span>카메라</span><span>놓음 (값 없음)</span><span>전원 모드</span><span>${s.power}</span>`;
 const r=s.recording,lr=s.last_recording,rb=$('recband');$('recpill').hidden=!r;
 if(r){$('recpill').textContent=r.phase!=='recording'?'● 녹화 준비':`● 녹화 ${r.elapsed.toFixed(1)}s`;rb.hidden=false;
  const who=r.persons?`<small>⚠ 사람이 ${r.persons}프레임에 찍힘 (원본 저장)</small>`:'';
  const scn=`<span style="font-size:26px;margin-right:12px">[${esc(r.scene)}]</span>`;
  if(r.phase==='warmup'){rb.className='recband warm';rb.innerHTML=scn+`● 녹화 준비 중… 1초 워밍업 (저장 안 함)<small>${r.file}</small>`}
  else if(r.phase==='countdown'){rb.className='recband warm';rb.innerHTML=scn+`● 카운트다운 ${Math.ceil(r.countdown_left)}초 — 아직 저장 안 함 (■ 멈춤 = 취소)<small>${r.file}</small>`}
  else{rb.className='recband on';rb.innerHTML=scn+(r.until_stop?`● 녹화 중 ${r.elapsed.toFixed(1)}초 — ■ 멈춤을 누를 때까지 (최대 ${r.seconds}초)`
   :`● 녹화 중 ${r.elapsed.toFixed(1)}초 / 총 ${r.seconds}초 (끝나면 자동 종료)`)+(r.cue?`<small>${r.cue.step}/${r.cue.n} ${esc(r.cue.text)}</small>`:'')+`<small>${r.file}</small>`+who}}
 else if(lr){rb.hidden=false;rb.className='recband done';rb.innerHTML=(lr.frames==null?(lr.error?`녹화 끝: ${lr.file} — 파일 확인 실패 ${lr.error}`:`녹화 끝: ${lr.file} — 파일 확인 중…`)
  :`녹화 끝: ${lr.file.split('/').pop()}, ${lr.duration}초, ${lr.frames}프레임 저장됨`)+`<small>${lr.stopped_by}`+(lr.persons?` · 사람 ${lr.persons}프레임 찍힘 (원본)`:'')+`</small>`}
 else rb.hidden=true;
 $('disk').textContent=`남은 디스크 ${s.disk_free_gb} GB / ${s.disk_total_gb} GB (640×480 녹화는 분당 약 0.46 GB)`;
 $('msg').textContent=s.message||'';
}).catch(()=>{$('msg').textContent='Jetson 화면 서버에 연결되지 않습니다'})}
function files(){fetch('/api/files').then(r=>r.json()).then(f=>{let h='<b>녹화 (bags/)</b><br>';
 h+=f.bags.slice(0,60).map(x=>`<a href="/dl/bags/${encodeURI(x.path)}">${x.path}</a> ${x.mb}MB`).join('<br>')||'없음';
 h+='<br><b>스냅샷 (runs/dashboard/)</b><br>'+(f.snapshots.slice(0,60).map(x=>`<a href="/dl/snap/${encodeURI(x.path)}" target="_blank">${x.path}</a> ${x.mb}MB`).join('<br>')||'없음');
 $('files').innerHTML=h})}
loop();files();
</script></body></html>
"""


def main():
    args = parse_args()
    eng = Engine(args)
    worker = threading.Thread(target=eng.run, daemon=True)
    worker.start()

    def _stop(*_):
        eng.stop = True
        worker.join(timeout=40)  # 녹화 중이면 파일을 닫고 .json까지 쓰고 끝낸다 (stop_dashboard.sh는 45초 기다림)
        sys.exit(0)
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    app = make_app(eng)
    print(f"웹 화면: http://{args.host}:{args.port}", flush=True)
    if not eng.settings["blur_person"]:
        print(f"주의: 사람 모자이크 꺼짐 ({os.path.basename(STATE_FILE)}에 남은 값, 다시 켜도 유지)."
              " 화면·스냅샷 jpg에 얼굴이 그대로 나옵니다", flush=True)
    else:
        print("사람 모자이크 켬", flush=True)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()

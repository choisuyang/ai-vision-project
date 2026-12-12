#!/usr/bin/env python3
"""물체 3D 위치 측정 — AI 비전 프로젝트 개선 사다리 A (3D 위치).

입력은 라이브 카메라(기본) 또는 녹화 파일(--bag)이고, 둘 다 같은 코드로 처리한다.
녹화 파일: librealsense 2.59는 ROS2 bag(.db3)로 녹화한다. 예전 .bag도 재생된다.

A0 기본형(옵션 없이 실행):
  - depth를 color에 align하지 않는다
  - COCO 사전학습 yolo11n으로 물체를 찾는다
  - 박스 중심 1픽셀의 깊이를 rs2_deproject_pixel_to_point로 3D(mm)로 바꾼다

다음 단계는 옵션으로 하나씩 켠다(기본값은 모두 꺼짐):
  --align                 A1 depth를 color 시점에 맞춤
  --roi-median 30         A2 박스 가운데 30% 영역 깊이 중앙값 (--roi-trim-cm 5 와 같이: 튀는 값 제거)
  --filters               A3 spatial→temporal→hole filling (disparity 공간, align 전에 적용)
  --depth-res 848x480 --preset high_accuracy
                          A4 카메라 설정 변경이라 새로 녹화해야 함
  --ema 0.3               A5 같은 물체 3D 좌표 EMA
  --step A0..A5           앞 단계를 모두 채택했다고 보고 한 번에 켜는 단축키.
                          기각된 단계가 있으면 --step 대신 위 옵션을 직접 조합한다.

결과는 runs/pos3d/<시각>_<tag>/ 에 남는다:
  frames.csv    프레임별 검출 행. '#'로 시작하는 맨 위 줄에 옵션과 조건
  points.csv    입력(.bag)·클래스별 X/Y/Z 중앙값과 표준편차 — 쌍 거리 계산용
  summary.txt   깊이 0 비율, 좌표 흔들림, 처리 ms, FPS
  snapshot.jpg  대표 프레임 (왼쪽 컬러+박스+좌표, 오른쪽 depth와 실제로 깊이를 읽은 픽셀)
  snapshots/    .bag을 여러 개 넣었을 때 .bag마다 한 장
"""
import argparse
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

DEFAULT_CLASSES = ("cup,bottle,sports ball,bowl,wine glass,mouse,remote,cell phone,"
                   "book,scissors,apple,orange,banana,teddy bear,vase")

CSV_COLUMNS = [
    "source", "frame", "t_s", "cam_ts_ms", "cls", "conf",
    "x1", "y1", "x2", "y2", "u", "v", "du", "dv",
    "depth_mm", "X_mm", "Y_mm", "Z_mm", "X_raw_mm", "Y_raw_mm", "Z_raw_mm",
    "depth_zero", "roi_valid_ratio",
    "proc_ms", "filter_ms", "align_ms", "yolo_ms", "d3_ms",
]

# --step 단축키: 앞 단계가 모두 채택됐다고 볼 때의 누적 설정
STEPS = {
    "A0": {},
    "A1": {"align": True},
    "A2": {"align": True, "roi_median": 30.0, "roi_trim_cm": 5.0},
    "A3": {"align": True, "roi_median": 30.0, "roi_trim_cm": 5.0, "filters": True},
    "A4": {"align": True, "roi_median": 30.0, "roi_trim_cm": 5.0, "filters": True,
           "depth_res": (848, 480), "preset": "high_accuracy"},
    "A5": {"align": True, "roi_median": 30.0, "roi_trim_cm": 5.0, "filters": True,
           "depth_res": (848, 480), "preset": "high_accuracy", "ema": 0.3},
}


def parse_res(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bag", nargs="+", default=None,
                   help="녹화 파일(.db3 또는 .bag) 또는 그 폴더 (여러 개 가능). 없으면 라이브 카메라")
    p.add_argument("--step", choices=sorted(STEPS), default=None, help="단계 단축키 (앞 단계 누적)")

    p.add_argument("--model", default="yolo11n.pt", help="YOLO 가중치 (기본: COCO 사전학습 yolo11n.pt)")
    p.add_argument("--classes", default=DEFAULT_CLASSES, help="찾을 클래스 이름, 쉼표로 구분. all = 전부")
    p.add_argument("--conf", type=float, default=0.25, help="YOLO 신뢰도 하한")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None, help="YOLO 장치 (기본: GPU가 있으면 0)")

    p.add_argument("--color-res", type=parse_res, default=None, metavar="WxH", help="라이브 전용 (기본 640x480)")
    p.add_argument("--depth-res", type=parse_res, default=None, metavar="WxH", help="라이브 전용 (기본 640x480)")
    p.add_argument("--fps", type=int, default=30, help="라이브 전용 (기본 30). USB 2.x 연결이면 15가 최대")
    p.add_argument("--ema-ref-fps", type=float, default=None,
                   help="0 = --ema α를 갱신마다 그대로 (고정. 녹화 재생 기본: A5 확정 숫자가 그대로 나옴). 15 = α를 15fps 기준 값으로 보고 "
                        "앞 프레임과의 카메라 시각 차이에 맞춤 (라이브 기본: 웹 화면과 같은 필터)")
    p.add_argument("--preset", default=None,
                   help="라이브 전용 D435 visual preset (high_accuracy, high_density, medium_density, hand, "
                        "default). 지정하지 않으면 카메라 설정을 건드리지 않음")

    p.add_argument("--align", action="store_true", default=None, help="A1 depth를 color에 align")
    p.add_argument("--roi-median", type=float, default=None, metavar="PCT",
                   help="A2 박스 가운데 PCT%% 영역 깊이 중앙값 (0 = 끔, 중심 1픽셀)")
    p.add_argument("--roi-trim-cm", type=float, default=None, metavar="CM",
                   help="A2 1차 중앙값 ±CM 밖 값을 버리고 다시 중앙값 (0 = 끔)")
    p.add_argument("--roi-min-valid", type=float, default=0.10,
                   help="roi-median에서 유효 깊이 비율이 이보다 낮으면 깊이 없음 처리")
    p.add_argument("--filters", action="store_true", default=None, help="A3 depth 후처리 필터 (align 전)")
    p.add_argument("--ema", type=float, default=None, metavar="ALPHA", help="A5 3D 좌표 EMA, 새 값 비중 (0 = 끔)")

    p.add_argument("--seconds", type=float, default=10, help="라이브 측정 시간(초). 워밍업 제외")
    p.add_argument("--frames", type=int, default=0, help="입력마다 처리할 최대 프레임 수 (0 = 끝까지/--seconds)")
    p.add_argument("--warmup", type=int, default=None, help="버리는 첫 프레임 수 (기본: 라이브 1초어치 = --fps, .bag 0)")
    p.add_argument("--out", default="runs/pos3d", help="결과 상위 폴더")
    p.add_argument("--tag", default=None, help="결과 폴더 이름 뒤에 붙일 이름 (기본: 단계 이름)")
    p.add_argument("--note", default="", help="조건 메모 (카메라 높이, 물체, 거리 등). CSV 머리에 들어감")
    p.add_argument("--vis-max-m", type=float, default=1.5, help="snapshot depth 색 범위 최대(m)")
    p.add_argument("--list-modes", action="store_true", help="카메라가 지원하는 스트림 모드만 출력하고 끝냄")
    a = p.parse_args(argv)

    # 기본값 → --step → 직접 준 옵션 순서로 덮어쓴다
    base = {"align": False, "roi_median": 0.0, "roi_trim_cm": 0.0, "filters": False,
            "ema": 0.0, "depth_res": (640, 480), "color_res": (640, 480), "preset": None}
    if a.step:
        base.update(STEPS[a.step])
    for k, v in base.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.warmup is None:
        a.warmup = 0 if a.bag else a.fps  # 1초어치 (12-08까지는 15프레임 고정)
    if a.ema_ref_fps is None:
        a.ema_ref_fps = 0.0 if a.bag else 15.0
    return a


def step_label(a):
    parts = ["align" if a.align else "noalign",
             f"roi{a.roi_median:g}" if a.roi_median > 0 else "px1"]
    if a.roi_median > 0 and a.roi_trim_cm > 0:
        parts.append(f"trim{a.roi_trim_cm:g}cm")
    parts.append("filt" if a.filters else "nofilt")
    if not a.bag:
        if a.preset:
            parts.append(a.preset)
        if a.depth_res != (640, 480):
            parts.append("d%dx%d" % a.depth_res)
    if a.ema > 0:
        parts.append(f"ema{a.ema:g}")
    label = "_".join(parts)
    return f"{a.step}_{label}" if a.step else label


def run_cmd(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception as e:  # noqa: BLE001 - 조건 기록용이라 실패해도 계속
        return f"(읽기 실패: {e})"


def read_first_line(path):
    try:
        with open(path) as f:
            return f.readline().strip()
    except OSError:
        return "(없음)"


def file_sha1(path):
    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:10]
    except OSError:
        return "(없음)"


def power_mode():
    out = run_cmd(["nvpmodel", "-q"])
    return out.splitlines()[0] if out else "?"


def list_modes():
    ctx = rs.context()
    if len(ctx.devices) == 0:
        print("카메라가 없습니다")
        return
    for dev in ctx.devices:
        usb = dev.get_info(rs.camera_info.usb_type_descriptor) if dev.supports(rs.camera_info.usb_type_descriptor) else "?"
        print(dev.get_info(rs.camera_info.name), "USB", usb)
        seen = set()
        for s in dev.query_sensors():
            for sp in s.get_stream_profiles():
                if sp.is_video_stream_profile() and sp.stream_type() in (rs.stream.depth, rs.stream.color):
                    v = sp.as_video_stream_profile()
                    seen.add((str(sp.stream_type()), str(sp.format()), v.width(), v.height(), sp.fps()))
        for k in sorted(seen):
            print("  %-14s %-16s %4dx%-4d @%d" % k)


def intr_text(i):
    return (f"{i.width}x{i.height} fx={i.fx:.3f} fy={i.fy:.3f} ppx={i.ppx:.3f} ppy={i.ppy:.3f} "
            f"model={i.model} coeffs={[round(c, 5) for c in i.coeffs]}")


def expand_bags(items):
    out = []
    for it in items:
        if os.path.isdir(it):
            out += sorted(glob.glob(os.path.join(it, "*.bag")) + glob.glob(os.path.join(it, "*.db3")))
        else:
            out += sorted(glob.glob(it)) or [it]
    missing = [b for b in out if not os.path.isfile(b)]
    if missing or not out:
        sys.exit(f".bag 파일을 찾지 못했습니다: {missing or items}")
    return out


class EmaTracker:
    """같은 클래스, 가까운(10cm 이내) 검출끼리 이어서 3D 좌표를 EMA로 부드럽게 한다."""

    def __init__(self, alpha, gate_mm=100.0, timeout_s=1.0, ref_dt=None):
        """ref_dt=None: 갱신마다 α 그대로 (12-08까지의 방식, 15fps 녹화 재계산이 그대로 재현됨).
        ref_dt=1/15: α를 "15fps 한 프레임" 기준 값으로 보고 프레임 간격 dt에 맞춘다: α_dt = 1-(1-α)^(dt/ref_dt).
        dt = 바로 앞 처리 프레임과 이번 프레임의 카메라 시각 차이 (tick()으로 프레임마다 알려 준다. 12-08 기획자 결정).
        그 추적이 마지막으로 갱신된 뒤 지난 시간이 아니다 → 검출이 끊겼다 다시 잡혀도 α가 커지지 않고, 끊긴 동안은 전처럼 건너뛴다.
        dt=1/15이면 α 그대로, dt=1/30이면 α 0.3 → 0.163 (같은 지연 시간)."""
        self.alpha, self.gate, self.timeout, self.ref_dt = alpha, gate_mm, timeout_s, ref_dt
        self.prev_cam_t = self.frame_dt = None
        self.tracks = []

    def tick(self, cam_t):
        """처리한 프레임마다 한 번 (검출이 없어도). cam_t = 카메라 시각(초)."""
        self.frame_dt = None if self.prev_cam_t is None else cam_t - self.prev_cam_t
        self.prev_cam_t = cam_t

    def alpha_now(self):
        if self.ref_dt is None:
            return self.alpha
        dt = self.frame_dt if (self.frame_dt is not None and self.frame_dt > 0) else self.ref_dt
        return 1.0 - (1.0 - self.alpha) ** (dt / self.ref_dt)

    def update(self, cls, xyz, t):
        self.tracks = [tr for tr in self.tracks if t - tr["t"] <= self.timeout]
        best, best_d = None, self.gate
        for tr in self.tracks:
            if tr["cls"] != cls or tr.get("used_t") == t:
                continue
            d = float(np.linalg.norm(tr["xyz"] - xyz))
            if d < best_d:
                best, best_d = tr, d
        if best is None:
            best = {"cls": cls, "xyz": xyz.copy(), "t": t}
            self.tracks.append(best)
        else:
            a = self.alpha_now()
            best["xyz"] = a * xyz + (1 - a) * best["xyz"]
            best["t"] = t
        best["used_t"] = t
        return best["xyz"].copy()


def depth_at(depth_m, du, dv, roi, args):
    """깊이(m)와 유효 비율을 돌려준다. roi=None이면 1픽셀."""
    if roi is None:
        return float(depth_m[dv, du]), None
    rx1, ry1, rx2, ry2 = roi
    patch = depth_m[ry1:ry2 + 1, rx1:rx2 + 1]
    valid = patch[patch > 0]
    ratio = valid.size / max(patch.size, 1)
    if valid.size == 0 or ratio < args.roi_min_valid:
        return 0.0, ratio
    z = float(np.median(valid))
    if args.roi_trim_cm > 0:
        kept = valid[np.abs(valid - z) <= args.roi_trim_cm / 100.0]
        if kept.size:
            z = float(np.median(kept))
    return z, ratio


def build_filters():
    return [rs.disparity_transform(True), rs.spatial_filter(), rs.temporal_filter(),
            rs.disparity_transform(False), rs.hole_filling_filter()]


def apply_filters(filters, frames):
    """frameset 전체를 필터에 통과시킨다. depth만 바뀌고 color는 그대로 남는다 (align 전에 적용)."""
    f = frames
    for blk in filters:
        f = blk.process(f)
    if not f.is_frameset():
        raise RuntimeError("필터 결과가 frameset이 아닙니다")
    return f.as_frameset()


def open_live(args):
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, args.depth_res[0], args.depth_res[1], rs.format.z16, args.fps)
    cfg.enable_stream(rs.stream.color, args.color_res[0], args.color_res[1], rs.format.bgr8, args.fps)
    try:
        profile = pipe.start(cfg)
    except RuntimeError as e:
        sys.exit(f"카메라를 열지 못했습니다: {e}\n"
                 "- RealSense Viewer 같은 다른 프로그램이 카메라를 쓰고 있는지 확인하세요\n"
                 "- 요청한 해상도/fps를 지원하는지 --list-modes로 확인하세요")
    dsensor = profile.get_device().first_depth_sensor()
    if args.preset:
        try:
            val = getattr(rs.rs400_visual_preset, args.preset)
        except AttributeError:
            pipe.stop()
            sys.exit(f"알 수 없는 preset: {args.preset}")
        dsensor.set_option(rs.option.visual_preset, float(int(val)))
    return pipe, profile


def open_bag(path):
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device_from_file(path, repeat_playback=False)
    profile = pipe.start(cfg)
    pb = profile.get_device().as_playback()
    pb.set_real_time(False)  # 프레임을 하나도 버리지 않고 처리 속도에 맞춰 재생
    return pipe, profile


def device_text(profile, bag_path=None):
    dev = profile.get_device()

    def info(k):
        return dev.get_info(k) if dev.supports(k) else "?"
    ds = dev.first_depth_sensor()
    preset = "녹화 파일에는 없음 (bag_meta 참고)" if bag_path else "?"
    try:
        if ds.supports(rs.option.visual_preset):
            preset = ds.get_option_value_description(rs.option.visual_preset,
                                                     ds.get_option(rs.option.visual_preset)) or preset
    except RuntimeError:
        pass
    if preset == "Custom":
        preset += " (D435 전원을 켰을 때 기본 상태. 하드웨어 리셋해도 같음)"
    dprof = profile.get_stream(rs.stream.depth).as_video_stream_profile()
    cprof = profile.get_stream(rs.stream.color).as_video_stream_profile()
    lines = [
        f"camera: {info(rs.camera_info.name)} serial={info(rs.camera_info.serial_number)} "
        f"fw={info(rs.camera_info.firmware_version)} usb={info(rs.camera_info.usb_type_descriptor)}",
        f"streams: depth {dprof.width()}x{dprof.height()} {dprof.format()} @{dprof.fps()}, "
        f"color {cprof.width()}x{cprof.height()} {cprof.format()} @{cprof.fps()}",
        f"depth_scale: {ds.get_depth_scale()} m/unit | visual_preset: {preset}",
        f"depth_intrinsics: {intr_text(dprof.get_intrinsics())}",
        f"color_intrinsics: {intr_text(cprof.get_intrinsics())}",
    ]
    if bag_path:
        meta = os.path.splitext(bag_path)[0] + ".json"
        if os.path.isfile(meta):
            with open(meta, encoding="utf-8") as f:
                lines.append(f"bag_meta: {json.dumps(json.load(f), ensure_ascii=False)}")
        lines.insert(0, f"bag: {bag_path} sha1={file_sha1(bag_path)} "
                        f"duration_s={profile.get_device().as_playback().get_duration().total_seconds():.2f}")
    return lines, ds.get_depth_scale(), cprof.get_intrinsics()


def draw_snapshot(snap, args, label, depth_scale):
    color = snap["color"].copy()
    ch, cw = color.shape[:2]
    depth_raw = snap["depth"]
    alpha = 255.0 / (args.vis_max_m / depth_scale)
    dvis = cv2.applyColorMap(cv2.convertScaleAbs(depth_raw, alpha=alpha), cv2.COLORMAP_JET)
    dvis[depth_raw == 0] = (0, 0, 0)
    sx, sy = cw / dvis.shape[1], ch / dvis.shape[0]
    dvis = cv2.resize(dvis, (cw, ch), interpolation=cv2.INTER_NEAREST)

    for r in snap["rows"]:
        x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
        ok = not r["depth_zero"]
        col = (0, 220, 0) if ok else (0, 0, 255)
        cv2.rectangle(color, (x1, y1), (x2, y2), col, 2)
        cv2.circle(color, (int(r["u"]), int(r["v"])), 4, (255, 255, 255), -1)
        t1 = f"{r['cls']} {r['conf']:.2f}"
        t2 = f"X{r['X_mm']:.0f} Y{r['Y_mm']:.0f} Z{r['Z_mm']:.0f}mm" if ok else "depth 0"
        for i, t in enumerate((t1, t2)):
            y = max(y1 - 24 + i * 18, 14 + i * 18)
            cv2.putText(color, t, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(color, t, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        # depth 쪽: 컬러 박스(회색)와 실제로 깊이를 읽은 픽셀(흰 십자). align을 안 하면 어긋난다
        cv2.rectangle(dvis, (x1, y1), (x2, y2), (180, 180, 180), 1)
        cv2.drawMarker(dvis, (int(r["du"] * sx), int(r["dv"] * sy)), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        if r.get("roi") is not None:
            rx1, ry1, rx2, ry2 = r["roi"]
            cv2.rectangle(dvis, (int(rx1 * sx), int(ry1 * sy)), (int(rx2 * sx), int(ry2 * sy)), (255, 255, 255), 1)

    canvas = np.hstack([color, dvis])
    bar = np.zeros((26, canvas.shape[1], 3), np.uint8)
    cv2.putText(bar, f"{label} | {snap['source']} frame {snap['frame']}",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, "depth: gray = color box, white cross = depth pixel used",
                (cw + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([bar, canvas])


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def group_stats(rows):
    """(source, cls)별 깊이 0 비율과 X/Y/Z 중앙값·표준편차."""
    out = []
    for key in sorted({(r["source"], r["cls"]) for r in rows}):
        g = [r for r in rows if (r["source"], r["cls"]) == key]
        ok = [r for r in g if not r["depth_zero"]]
        st = {"source": key[0], "cls": key[1], "n": len(g), "depth0": len(g) - len(ok),
              "depth0_pct": round(100.0 * (len(g) - len(ok)) / len(g), 1)}
        if ok:
            xyz = np.array([[r["X_mm"], r["Y_mm"], r["Z_mm"]] for r in ok])
            med, std = np.median(xyz, axis=0), xyz.std(axis=0)
        else:
            med = std = np.full(3, np.nan)
        for i, ax in enumerate("XYZ"):
            st[f"{ax}_med_mm"] = round(float(med[i]), 1)
        for i, ax in enumerate("XYZ"):
            st[f"{ax}_std_mm"] = round(float(std[i]), 2)
        out.append(st)
    return out


def write_reports(out_dir, rows, frame_stats, runs, label, live):
    stats = group_stats(rows)
    with open(os.path.join(out_dir, "points.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["source", "cls", "n", "depth0", "depth0_pct", "X_med_mm", "Y_med_mm", "Z_med_mm",
                "X_std_mm", "Y_std_mm", "Z_std_mm"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(stats)

    lines = [f"step: {label}"]
    for src, nfr, el in runs:
        kind = "카메라 FPS" if live else "재생 frames/s (참고용, 재생 대기 포함. 속도 비교는 proc_ms로)"
        lines.append(f"input {src}: frames {nfr}, elapsed_s {el:.2f}, {kind} {nfr / el if el > 0 else 0:.2f}")
    for key in ("proc_ms", "filter_ms", "align_ms", "yolo_ms", "d3_ms"):
        a = [s[key] for s in frame_stats]
        lines.append(f"{key}: median {pct(a, 50):.1f}, p95 {pct(a, 95):.1f}")
    det = sum(1 for s in frame_stats if s["n_det"] > 0)
    lines.append(f"frames_with_detection: {det}/{len(frame_stats)}")
    n_all = len(rows)
    n_zero = sum(r["depth_zero"] for r in rows)
    lines.append(f"detections: {n_all}, depth0: {n_zero} ({100.0 * n_zero / n_all if n_all else 0:.1f}%)")
    lines.append("")
    lines.append(f"{'source':<16}{'class':<13}{'n':>5}{'depth0%':>9}{'X_med':>8}{'Y_med':>8}{'Z_med':>8}"
                 f"{'X_std':>8}{'Y_std':>8}{'Z_std':>8}   (mm, 깊이 있는 행만)")
    for s in stats:
        lines.append(f"{s['source'][:15]:<16}{s['cls'][:12]:<13}{s['n']:>5}{s['depth0_pct']:>9.1f}"
                     f"{s['X_med_mm']:>8.0f}{s['Y_med_mm']:>8.0f}{s['Z_med_mm']:>8.0f}"
                     f"{s['X_std_mm']:>8.1f}{s['Y_std_mm']:>8.1f}{s['Z_std_mm']:>8.1f}")
    lines.append("")
    lines.append("주의: 한 입력에 같은 클래스 물체가 여러 개면 std에 물체 사이 거리가 섞인다. 흔들림 비교는 물체 1개씩.")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return text


def fmt_row(common, r):
    out = dict(common)
    for k in CSV_COLUMNS:
        if k in r:
            val = r[k]
            if isinstance(val, (float, np.floating)):
                val = "" if np.isnan(val) else round(float(val), 3 if k == "roi_valid_ratio" else 2)
            elif val is None:
                val = ""
            out[k] = val
    return out


def process_source(pipe, profile, source, args, model, names, class_ids, device, writer, stop):
    """한 입력(라이브 또는 .bag 하나)을 끝까지 처리한다. 반환: 행 목록, 프레임 통계, 대표 프레임, 처리 시간."""
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    c_intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    align = rs.align(rs.stream.color) if args.align else None
    filters = build_filters() if args.filters else None  # temporal 필터 상태는 입력마다 새로
    ema = EmaTracker(args.ema, ref_dt=(1.0 / args.ema_ref_fps if args.ema_ref_fps > 0 else None)) if args.ema > 0 else None
    live = args.bag is None

    def next_frames():
        ok, fr = pipe.try_wait_for_frames(5000 if live else 2000)
        if not ok and live:
            raise RuntimeError("카메라에서 5초 동안 프레임이 오지 않았습니다")
        return fr if ok else None

    rows, stats = [], []
    snap, snap_score = None, -1
    for _ in range(args.warmup):
        if next_frames() is None:
            break
    n = 0
    t_start = time.perf_counter()
    while not stop["flag"]:
        if args.frames > 0 and n >= args.frames:
            break
        if live and args.frames <= 0 and time.perf_counter() - t_start >= args.seconds:
            break
        frames = next_frames()
        if frames is None:  # .bag 끝
            break
        t0 = time.perf_counter()
        if filters is not None:
            frames = apply_filters(filters, frames)
        t1 = time.perf_counter()
        if align is not None:
            frames = align.process(frames)
        t2 = time.perf_counter()

        depth, color = frames.get_depth_frame(), frames.get_color_frame()
        if not depth or not color:
            continue
        color_img = np.asanyarray(color.get_data())
        if color.get_profile().format() == rs.format.rgb8:
            color_img = cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR)
        depth_raw = np.asanyarray(depth.get_data())
        intr = c_intr if args.align else depth.profile.as_video_stream_profile().get_intrinsics()
        dh, dw = depth_raw.shape
        ch, cw = color_img.shape[:2]
        scale_x, scale_y = dw / cw, dh / ch

        t3 = time.perf_counter()
        res = model.predict(color_img, imgsz=args.imgsz, conf=args.conf, classes=class_ids,
                            device=device, verbose=False)[0]
        t4 = time.perf_counter()

        depth_m = depth_raw.astype(np.float32) * depth_scale
        b = res.boxes
        xyxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
        confs = b.conf.cpu().numpy() if len(b) else []
        clss = b.cls.cpu().numpy().astype(int) if len(b) else []
        t_rel = t0 - t_start
        if ema is not None:
            ema.tick(color.get_timestamp() / 1000.0)
        frame_rows = []
        for (x1, y1, x2, y2), cf, ci in zip(xyxy, confs, clss):
            u = min(max(int(round((x1 + x2) / 2)), 0), cw - 1)
            v = min(max(int(round((y1 + y2) / 2)), 0), ch - 1)
            # align을 안 하면 컬러 픽셀 좌표를 depth 픽셀로 그대로 쓴다 (해상도가 다르면 비율만 맞춤)
            du = min(max(int(round(u * scale_x)), 0), dw - 1)
            dv = min(max(int(round(v * scale_y)), 0), dh - 1)
            roi = None
            if args.roi_median > 0:
                f = args.roi_median / 100.0
                hw, hh = (x2 - x1) * f / 2, (y2 - y1) * f / 2
                roi = (max(int((u - hw) * scale_x), 0), max(int((v - hh) * scale_y), 0),
                       min(int((u + hw) * scale_x), dw - 1), min(int((v + hh) * scale_y), dh - 1))
            z, ratio = depth_at(depth_m, du, dv, roi, args)
            zero = z <= 0
            if zero:
                raw = np.full(3, np.nan)
            else:
                raw = np.array(rs.rs2_deproject_pixel_to_point(intr, [float(du), float(dv)], z)) * 1000.0
            final = ema.update(names[ci], raw, t_rel) if (ema is not None and not zero) else raw
            frame_rows.append({
                "source": source, "cls": names[ci], "conf": float(cf),
                "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                "u": u, "v": v, "du": du, "dv": dv, "roi": roi, "depth_mm": z * 1000.0,
                "X_mm": final[0], "Y_mm": final[1], "Z_mm": final[2],
                "X_raw_mm": raw[0], "Y_raw_mm": raw[1], "Z_raw_mm": raw[2],
                "depth_zero": int(zero), "roi_valid_ratio": ratio,
            })
        t5 = time.perf_counter()

        st = {"proc_ms": (t5 - t0) * 1000, "filter_ms": (t1 - t0) * 1000, "align_ms": (t2 - t1) * 1000,
              "yolo_ms": (t4 - t3) * 1000, "d3_ms": (t5 - t4) * 1000, "n_det": len(frame_rows)}
        stats.append(st)
        common = {"source": source, "frame": n, "t_s": round(t_rel, 4),
                  "cam_ts_ms": round(color.get_timestamp(), 3)}
        common.update({k: round(st[k], 2) for k in ("proc_ms", "filter_ms", "align_ms", "yolo_ms", "d3_ms")})
        if not frame_rows:
            writer.writerow(common)
        for r in frame_rows:
            writer.writerow(fmt_row(common, r))
        rows += frame_rows

        # 대표 프레임: 깊이가 잡힌 검출이 가장 많은 프레임 (같으면 나중 프레임)
        score = sum(1 for r in frame_rows if not r["depth_zero"]) * 10 + len(frame_rows)
        if frame_rows and score >= snap_score:
            snap_score = score
            snap = {"source": source, "frame": n, "color": color_img.copy(), "depth": depth_raw.copy(),
                    "rows": frame_rows}
        n += 1
        if n % 30 == 0:
            print(f"[{source} {t_rel:5.1f}s] frame {n} det {len(frame_rows)} proc {st['proc_ms']:.1f}ms "
                  f"yolo {st['yolo_ms']:.1f}ms", flush=True)
    elapsed = time.perf_counter() - t_start
    return rows, stats, snap, n, elapsed, depth_scale


def main():
    args = parse_args()
    if args.list_modes:
        list_modes()
        return
    bags = expand_bags(args.bag) if args.bag else None
    if bags and (args.preset or args.depth_res != (640, 480) or args.color_res != (640, 480)):
        print("주의: .bag 재생에서는 해상도·preset을 바꿀 수 없어 녹화된 값을 씁니다 (A4는 새로 녹화)")

    stop = {"flag": False}

    def _stop(*_):
        stop["flag"] = True
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    import torch
    import ultralytics
    from ultralytics import YOLO

    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(args.model)
    names = model.names
    if args.classes.strip().lower() == "all":
        class_ids = None
    else:
        want = [c.strip() for c in args.classes.split(",") if c.strip()]
        inv = {v: k for k, v in names.items()}
        missing = [c for c in want if c not in inv]
        if missing:
            sys.exit(f"모델에 없는 클래스: {missing}")
        class_ids = [inv[c] for c in want]
    # 모델 워밍업 (첫 추론의 CUDA 초기화 시간이 측정에 섞이지 않게)
    dummy = np.zeros((480, 640, 3), np.uint8)
    for _ in range(3):
        model.predict(dummy, imgsz=args.imgsz, conf=args.conf, device=device, verbose=False)

    label = step_label(args)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out, f"{stamp}_{args.tag or label}")
    os.makedirs(out_dir, exist_ok=True)
    script = os.path.abspath(__file__)
    header = [
        f"step: {label}",
        f"command: {' '.join(sys.argv)}",
        f"options: {vars(args)}",
        f"note: {args.note}",
        f"started: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"input: {'live camera' if not bags else ', '.join(bags)}",
        f"host: {socket.gethostname()} | {platform.platform()}",
        f"l4t: {read_first_line('/etc/nv_tegra_release')}",
        f"power: {power_mode()} (jetson_clocks 상태는 sudo가 필요해 기록 안 함)",
        f"versions: python {platform.python_version()} | torch {torch.__version__} cuda={torch.cuda.is_available()} | "
        f"ultralytics {ultralytics.__version__} | pyrealsense2 {rs.__version__} | numpy {np.__version__} | "
        f"cv2 {cv2.__version__}",
        f"code: {os.path.basename(script)} sha1={file_sha1(script)}",
        f"model: {args.model} sha1={file_sha1(args.model)} imgsz={args.imgsz} conf>={args.conf} device={device} "
        f"classes={'all' if class_ids is None else args.classes}",
        "deproject: " + ("color intrinsics (depth aligned to color)" if args.align else
                         "depth intrinsics, color 박스 중심 픽셀을 depth 픽셀로 그대로 사용 (해상도가 다르면 비율만 맞춤)"),
        "depth_source: " + (f"box center {args.roi_median:g}% ROI median, zeros dropped, "
                            f"trim ±{args.roi_trim_cm:g}cm (0=off), min valid {args.roi_min_valid:g}"
                            if args.roi_median > 0 else "box center 1 pixel"),
        f"filters: {'disparity→spatial→temporal→disparity→hole_filling, align 전 (기본 파라미터)' if args.filters else 'off'}",
        f"ema: {args.ema if args.ema > 0 else 'off'}" + ("" if args.ema <= 0 else
                                                           f" (α 방식: 15fps 기준 dt — 앞 프레임과의 카메라 시각 차이에 맞춤, ref {args.ema_ref_fps:g}fps)"
                                                           if args.ema_ref_fps > 0 else " (α 방식: 고정 — 갱신마다 α 그대로)"),
        "columns: cls 빈 행 = 검출 없는 프레임 (처리 ms만 기록). 좌표는 카메라 좌표계 mm "
        "(X 오른쪽, Y 아래, Z 앞; align이면 컬러 카메라 기준, 아니면 depth 카메라 기준). "
        "X/Y/Z_mm = 최종값(EMA 켜면 EMA), *_raw_mm = EMA 전 값",
    ]
    csv_path = os.path.join(out_dir, "frames.csv")
    fcsv = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fcsv, fieldnames=CSV_COLUMNS)

    for h in header:
        fcsv.write(f"# {h}\n")
    print("\n".join(header), flush=True)

    sources = bags or [None]
    rows_all, stats_all, runs, snaps = [], [], [], []
    depth_scale = 0.001
    try:
        for i, bag in enumerate(sources):
            if stop["flag"]:
                break
            pipe, profile = open_bag(bag) if bag else open_live(args)
            source = os.path.splitext(os.path.basename(bag))[0] if bag else "live"
            try:
                dev_lines, depth_scale, _ = device_text(profile, bag)
                # 입력마다 카메라 조건을 '#' 줄로 남긴다 (pandas: comment='#'로 읽으면 건너뜀)
                for h in dev_lines:
                    fcsv.write(f"# [{source}] {h}\n")
                print("\n".join(f"[{source}] {h}" for h in dev_lines), flush=True)
                if i == 0:
                    writer.writeheader()
                rows, stats, snap, nfr, el, _ = process_source(pipe, profile, source, args, model, names,
                                                               class_ids, device, writer, stop)
            finally:
                pipe.stop()
            rows_all += rows
            stats_all += stats
            runs.append((source, nfr, el))
            if snap is not None:
                snaps.append(snap)
    finally:
        fcsv.close()

    print(f"결과 폴더: {out_dir}")
    print(write_reports(out_dir, rows_all, stats_all, runs, label, live=not bags))
    if snaps:
        best = max(snaps, key=lambda s: (sum(1 for r in s["rows"] if not r["depth_zero"]), len(s["rows"])))
        cv2.imwrite(os.path.join(out_dir, "snapshot.jpg"), draw_snapshot(best, args, label, depth_scale))
        if len(sources) > 1:
            os.makedirs(os.path.join(out_dir, "snapshots"), exist_ok=True)
            for s in snaps:
                cv2.imwrite(os.path.join(out_dir, "snapshots", f"{s['source']}.jpg"),
                            draw_snapshot(s, args, label, depth_scale))
        print(f"대표 이미지: {os.path.join(out_dir, 'snapshot.jpg')}")
    else:
        print("검출된 물체가 없어 대표 이미지를 만들지 않았습니다")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()

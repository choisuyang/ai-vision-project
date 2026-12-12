#!/usr/bin/env python3
"""측정 장면을 .bag으로 녹화한다 — 개선 사다리 A·D에서 같은 장면을 단계마다 다시 계산하기 위해.

처리는 하지 않고 컬러+depth 원본만 저장한다 (계산은 pos3d.py --bag 으로).

한 번에 녹화:
  python3 record_bag.py --name scene --seconds 10
측정점마다 따로 녹화 (P01.db3 ~ P10.db3, 점마다 Enter를 누르면 3초 녹화):
  python3 record_bag.py --name pos_10pt --points 10 --seconds 3
  (Enter 대신 일정 간격으로: --gap 8 → 8초 동안 물체를 옮기고 자동으로 녹화)

결과: bags/<날짜>_<name>/  안에 녹화 파일과 같은 이름의 .json(녹화 조건)
파일 형식: librealsense 2.59는 ROS2 bag(.db3, sqlite)로만 녹화한다 (.bag 이름은 거부됨).
         PC에서 재생하려면 PC의 RealSense Viewer/SDK도 2.59 이상이어야 한다.
카메라 설정을 바꾸는 단계(A4: --depth-res 848x480 --preset high_accuracy)는 이 스크립트로 새로 녹화한다.
"""
import argparse
import datetime as dt
import json
import os
import socket
import subprocess
import sys
import time

import pyrealsense2 as rs

import rawrec


def parse_res(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="장면 이름 (예: pos_10pt, box_10dir)")
    p.add_argument("--points", type=int, default=0, help="측정점 수. 0이면 .bag 하나로 녹화")
    p.add_argument("--start", type=int, default=1, help="측정점 시작 번호 (중간부터 다시 찍을 때)")
    p.add_argument("--seconds", type=float, default=3.0, help=".bag 하나의 녹화 시간(초)")
    p.add_argument("--gap", type=float, default=0, help="측정점 사이 대기(초). 0이면 Enter를 기다림")
    p.add_argument("--color-res", type=parse_res, default=(640, 480), metavar="WxH")
    p.add_argument("--depth-res", type=parse_res, default=(640, 480), metavar="WxH")
    p.add_argument("--fps", type=int, default=30, help="기본 30. USB 2.x 연결이면 15가 최대")
    p.add_argument("--preset", default=None, help="D435 visual preset 이름 (예: high_accuracy). 없으면 그대로")
    p.add_argument("--warmup", type=int, default=None, help="녹화 전에 버리는 프레임 수 (자동 노출 안정). 기본 1초어치 = --fps")
    p.add_argument("--compress", action="store_true",
                   help="예전 방식(pipeline 녹화, 압축 켬). 기본은 압축 끔(rawrec): 30fps에서 프레임이 안 빠지고 파일은 약 3.3배")
    p.add_argument("--out", default="bags", help="상위 폴더")
    p.add_argument("--note", default="", help="조건 메모 (카메라 높이·각도, 물체, 조명 등)")
    return p.parse_args()


def count_bag(path):
    """녹화한 .bag을 다시 열어 프레임 수와 길이를 확인한다."""
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device_from_file(path, repeat_playback=False)
    prof = pipe.start(cfg)
    pb = prof.get_device().as_playback()
    pb.set_real_time(False)
    n = 0
    while True:
        ok, fr = pipe.try_wait_for_frames(2000)
        if not ok:
            break
        if fr.get_depth_frame() and fr.get_color_frame():
            n += 1
    dur = pb.get_duration().total_seconds()
    pipe.stop()
    return n, dur


def record_one(path, args):
    try:
        if args.compress:
            pipe, cfg = rs.pipeline(), rs.config()
            cfg.enable_stream(rs.stream.depth, args.depth_res[0], args.depth_res[1], rs.format.z16, args.fps)
            cfg.enable_stream(rs.stream.color, args.color_res[0], args.color_res[1], rs.format.bgr8, args.fps)
            cfg.enable_record_to_file(path)
            dev = pipe.start(cfg).get_device()
            rec = dev.as_recorder()
        else:  # 압축 끔: 센서를 직접 열고 syncer로 짝지음. 컬러·깊이가 다 오기 시작한 뒤부터 워밍업을 센다
            pipe = rawrec.RawRecCamera(path, args.color_res, args.fps, depth_res=args.depth_res)
            dev, rec = pipe.get_device(), pipe.recorder
    except RuntimeError as e:
        sys.exit(f"카메라를 열지 못했습니다: {e} (Viewer 같은 다른 프로그램이 쓰고 있는지 확인)")
    rec.pause()  # 워밍업 프레임은 저장하지 않는다
    ds = dev.first_depth_sensor()
    if args.preset:
        ds.set_option(rs.option.visual_preset, float(int(getattr(rs.rs400_visual_preset, args.preset))))
    for _ in range(args.warmup):
        if not pipe.try_wait_for_frames(5000)[0]:
            sys.exit("카메라에서 프레임이 오지 않습니다")
    info = {
        "camera": dev.get_info(rs.camera_info.name),
        "serial": dev.get_info(rs.camera_info.serial_number),
        "firmware": dev.get_info(rs.camera_info.firmware_version),
        "usb": dev.get_info(rs.camera_info.usb_type_descriptor)
        if dev.supports(rs.camera_info.usb_type_descriptor) else "?",
        "visual_preset": ds.get_option_value_description(rs.option.visual_preset,
                                                         ds.get_option(rs.option.visual_preset)),
    }
    rec.resume()
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < args.seconds:
        if not pipe.try_wait_for_frames(5000)[0]:
            break
        n += 1
    rec = None
    pipe.stop()
    return info, n, time.perf_counter() - t0


def main():
    args = parse_args()
    if args.warmup is None:
        args.warmup = args.fps  # 1초어치 (12-08까지는 15프레임 고정)
    if args.preset and not hasattr(rs.rs400_visual_preset, args.preset):
        sys.exit(f"알 수 없는 preset: {args.preset}")
    folder = os.path.join(args.out, f"{dt.date.today():%Y%m%d}_{args.name}")
    os.makedirs(folder, exist_ok=True)
    names = ([f"P{i:02d}" for i in range(args.start, args.points + 1)] if args.points > 0 else [args.name])
    power = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True).stdout.strip().splitlines()
    print(f"녹화 폴더: {folder}")
    for i, nm in enumerate(names):
        path = os.path.join(folder, f"{nm}.db3")
        if args.points > 0:
            if args.gap > 0:
                for s in range(int(args.gap), 0, -1):
                    print(f"\r{nm}: 물체를 놓으세요. {s}초 뒤 녹화  ", end="", flush=True)
                    time.sleep(1)
                print()
            else:
                ans = input(f"{nm}: 물체를 놓고 Enter (q = 그만) > ")
                if ans.strip().lower() == "q":
                    break
        info, n, el = record_one(path, args)
        meta = {
            "scene": args.name, "point": nm if args.points > 0 else None,
            "recorded": dt.datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
            "power": power[0] if power else "?", "seconds": args.seconds,
            "depth": "%dx%d" % args.depth_res, "color": "%dx%d" % args.color_res, "fps": args.fps,
            "preset_requested": args.preset, "note": args.note, **info,
            "recorder": "pipeline (압축 켬)" if args.compress else "rawrec (압축 끔, 센서 직접 + syncer)",
            "frames_seen_while_recording": n,
        }
        nb, dur = count_bag(path)
        meta.update({"frames_in_bag": nb, "bag_duration_s": round(dur, 2),
                     "size_mb": round(os.path.getsize(path) / 1e6, 1)})
        with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print(f"{path}: 프레임 {nb}개, {dur:.1f}초, {meta['size_mb']}MB, USB {info['usb']}, "
              f"preset {info['visual_preset']}")
    print("끝. 다시 계산: python3 pos3d.py --bag", folder)


if __name__ == "__main__":
    main()

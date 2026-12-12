#!/usr/bin/env python3
"""압축을 끈 .db3 녹화용 카메라 열기 (rs.pipeline 대신). dashboard.py와 record_bag.py가 같이 쓴다.

왜: librealsense 2.59.2의 pipeline 녹화(enable_record_to_file)는 압축이 켜져 있고 끌 수 없다. Jetson에서 640x480 30fps를
압축하며 쓰면 5장에 1장이 빠진다 (12-08 측정). rs.recorder(path, device, False)로 압축을 끄고 센서를 직접 열면 빠지지 않는다.
센서를 직접 열면 컬러·깊이가 따로 오므로 rs.syncer로 짝지어 pipeline처럼 frameset을 돌려준다.

쓰기:
  cam = RawRecCamera(path, (640, 480), 30)     # 녹화기는 멈춘(pause) 상태로 시작한다 → 워밍업 뒤 cam.recorder.resume()
  ok, frames = cam.try_wait_for_frames(3000)   # 컬러·깊이가 다 있는 frameset만 돌려준다
  cam.stop()
"""
import time

import pyrealsense2 as rs


class RawRecCamera:
    def __init__(self, path, res, fps, compress=False, depth_res=None):
        devs = rs.context().query_devices()
        if len(devs) == 0:
            raise RuntimeError("RealSense 카메라가 없습니다")
        self.device = devs[0]
        self.recorder = rs.recorder(path, self.device, compress)
        self.recorder.pause()
        self.ds, self.cs = self.recorder.first_depth_sensor(), self.recorder.first_color_sensor()
        self.dprof = self._pick(self.ds, rs.stream.depth, rs.format.z16, depth_res or res, fps)
        self.cprof = self._pick(self.cs, rs.stream.color, rs.format.bgr8, res, fps)
        self.sync = rs.syncer()
        self.ds.open(self.dprof)
        self.cs.open(self.cprof)
        self.ds.start(self.sync)
        self.cs.start(self.sync)
        self.single = 0  # 짝이 안 맞아 버린 frameset 수 (컬러만 또는 깊이만)

    @staticmethod
    def _pick(sensor, stream, fmt, res, fps):
        for p in sensor.get_stream_profiles():
            v = p.as_video_stream_profile()
            if p.stream_type() == stream and p.format() == fmt and p.fps() == fps and (v.width(), v.height()) == tuple(res):
                return p
        raise RuntimeError(f"카메라에 {stream} {res[0]}x{res[1]} {fps}fps 설정이 없습니다 (USB 2.x면 15fps까지)")

    def get_device(self):
        return self.device

    def get_stream(self, stream):
        return self.cprof if stream == rs.stream.color else self.dprof

    def try_wait_for_frames(self, timeout_ms=3000):
        t_end = time.perf_counter() + timeout_ms / 1000.0
        while True:
            left = int((t_end - time.perf_counter()) * 1000)
            if left <= 0:
                return False, None
            ok, fs = self.sync.try_wait_for_frames(left)
            if not ok:
                return False, None
            if fs.get_depth_frame() and fs.get_color_frame():
                return True, fs
            self.single += 1

    def stop(self):
        for s in (self.ds, self.cs):
            try:
                s.stop()
            except RuntimeError:
                pass
        for s in (self.ds, self.cs):
            try:
                s.close()
            except RuntimeError:
                pass
        self.recorder = None  # 녹화기를 놓아야 파일이 닫힌다
        self.ds = self.cs = self.sync = None

#!/bin/bash
# Jetson 실시간 확인 웹 화면 끄기 (카메라도 놓는다). 녹화 중이면 녹화를 마무리하고 끈다.
cd "$(dirname "$0")" || exit 1
PID=$(cat logs/dashboard.pid 2>/dev/null)
if [ -z "$PID" ] || ! kill -0 "$PID" 2>/dev/null; then
  PID=$(pgrep -f "python3 dashboard.py" | head -1)
fi
if [ -z "$PID" ]; then
  echo "켜진 웹 화면이 없습니다"; rm -f logs/dashboard.pid; exit 0
fi
kill "$PID"
# 녹화 중이었다면 파일을 닫고 .json까지 쓰느라 시간이 걸린다 → 최대 45초 기다림
for _ in $(seq 1 45); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
if kill -0 "$PID" 2>/dev/null; then kill -9 "$PID"; echo "강제로 껐습니다 (PID $PID)"; else echo "웹 화면을 껐습니다 (PID $PID, 카메라 놓음)"; fi
rm -f logs/dashboard.pid

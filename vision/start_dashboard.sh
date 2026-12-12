#!/bin/bash
# Jetson 실시간 확인 웹 화면 켜기. 사용: ./start_dashboard.sh   (포트 바꾸기: PORT=8081 ./start_dashboard.sh, USB 2.x면: ./start_dashboard.sh --fps 15)
# 재부팅 뒤 자동 시작 (sudo 없음): crontab에 아래 한 줄
#   @reboot sleep 20 && $HOME/vision/start_dashboard.sh >> $HOME/vision/logs/cron.log 2>&1
cd "$(dirname "$0")" || exit 1
export PATH=/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH  # nvpmodel은 /usr/sbin (cron에는 없음)
export LD_LIBRARY_PATH=$HOME/.local/lib/python3.10/site-packages/nvidia/cu12/lib:$LD_LIBRARY_PATH
PORT=${PORT:-8080}
HOST=192.168.55.1
mkdir -p logs
echo "[$(date '+%F %T')] start_dashboard.sh"
if [ -f logs/dashboard.pid ] && kill -0 "$(cat logs/dashboard.pid)" 2>/dev/null; then
  echo "이미 켜져 있습니다: http://$HOST:$PORT (PID $(cat logs/dashboard.pid))"
  exit 0
fi
# 부팅 직후에는 USB 링크 주소(192.168.55.1)가 늦게 생긴다 → 생길 때까지 최대 3분 기다림
for i in $(seq 1 180); do
  ip -4 -o addr show | grep -q " $HOST/" && break
  [ "$i" = 1 ] && echo "$HOST 주소가 생기기를 기다립니다"
  sleep 1
done
if ! ip -4 -o addr show | grep -q " $HOST/"; then
  echo "$HOST 주소가 없습니다 (USB 케이블로 PC와 연결됐는지 확인). 시작하지 않습니다"; exit 1
fi
# 모델: 확정한 B1 seed 0 FP16 엔진(13ab57ec89)이 기본. 다른 모델은 --model 로 (예: ./start_dashboard.sh --model yolo11n.pt)
MODEL_ARGS=()
case " $* " in
  *" --model "*) ;;
  *) MODEL_ARGS=(--model ladderC/fp16/B1_s0_last.engine --precision fp16) ;;
esac
export YOLO_AUTOINSTALL=false
nohup setsid python3 dashboard.py --host "$HOST" --port "$PORT" "${MODEL_ARGS[@]}" "$@" > logs/dashboard.log 2>&1 < /dev/null &
echo $! > logs/dashboard.pid
for _ in $(seq 1 90); do
  if python3 -c "import urllib.request,sys; urllib.request.urlopen('http://$HOST:$PORT/api/status', timeout=2)" 2>/dev/null; then
    echo "웹 화면: http://$HOST:$PORT (PID $(cat logs/dashboard.pid), 로그 logs/dashboard.log)"
    exit 0
  fi
  if ! kill -0 "$(cat logs/dashboard.pid)" 2>/dev/null; then
    echo "시작하다 멈췄습니다. 로그:"; tail -20 logs/dashboard.log; rm -f logs/dashboard.pid; exit 1
  fi
  sleep 1
done
echo "90초 안에 뜨지 않았습니다. logs/dashboard.log 를 보세요"; tail -20 logs/dashboard.log; exit 1

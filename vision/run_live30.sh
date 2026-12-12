#!/bin/bash
# 30fps 전환 측정 1: 카메라 포함 FPS. 웹 화면은 꺼 둔 상태. 15fps(USB 3.2) 먼저, 그다음 30fps. 두 바퀴.
cd ~/vision/fps30 || exit 1
export LD_LIBRARY_PATH=$HOME/.local/lib/python3.10/site-packages/nvidia/cu12/lib:$LD_LIBRARY_PATH
export YOLO_AUTOINSTALL=false
mkdir -p logs
L=logs/live30.log
PT=../ladderC/weights/B1_s0_last.pt; FP=../ladderC/fp16/B1_s0_last.engine
echo "[$(date '+%F %T')] start; $(nvpmodel -q | head -1); governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor); pgrep dashboard: $(pgrep -f 'python3 dashboard.py' | tr '\n' ' ')" >> $L
sha1sum $PT $FP >> $L
tegrastats --interval 1000 --logfile logs/tegrastats_live30.log &
TS=$!
for round in 1 2; do
  for f in 15 30; do
    for m in pt:$PT fp16:$FP; do
      echo "[$(date '+%F %T')] live round $round fps $f ${m%%:*}" >> $L
      python3 live_fps30.py ${m#*:} 20 logs/live_${m%%:*}_${f}fps_r$round.json $f >> $L 2>&1
      sleep 3
    done
  done
done
kill $TS
echo "[$(date '+%F %T')] end" >> $L
echo done > logs/live30.done

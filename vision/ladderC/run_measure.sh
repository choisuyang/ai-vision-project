#!/bin/bash
# 사다리 C 측정 한 번에: 속도(bench_engine.py 그대로, 두 바퀴) → 카메라 포함 FPS → 정확도. 웹 화면은 꺼 둔 상태에서 돌린다.
cd ~/vision/ladderC || exit 1
export LD_LIBRARY_PATH=$HOME/.local/lib/python3.10/site-packages/nvidia/cu12/lib:$LD_LIBRARY_PATH
export YOLO_AUTOINSTALL=false
mkdir -p logs
L=logs/measure.log
PT=weights/B1_s0_last.pt; FP=fp16/B1_s0_last.engine; I8=int8/B1_s0_last.engine
NOTE="dashboard stopped, no display, MAXN_SUPER, governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor), jetson_clocks not set (no sudo)"
echo "[$(date '+%F %T')] start; $(nvpmodel -q | head -1); pgrep dashboard: $(pgrep -f 'python3 dashboard.py' | tr '\n' ' ')" >> $L
if [ ! -d bench_images ]; then
  python3 ../bench_engine.py --grab-bag ../bags/20261206_b0_box/b0_box.db3 ../bags/20261206_b0_mouse/b0_mouse.db3 ../bags/20261206_b0_thumbler/b0_thumbler.db3 --images bench_images >> $L 2>&1
fi
tegrastats --interval 1000 --logfile logs/tegrastats_bench.log &
TS=$!
for round in 1 2; do
  for m in $PT $FP $I8; do
    echo "[$(date '+%F %T')] bench round $round $m" >> $L
    python3 ../bench_engine.py --model $m --images bench_images --out bench --note "$NOTE; round $round" >> $L 2>&1
    sleep 5
  done
done
kill $TS
for m in pt:$PT fp16:$FP int8:$I8; do
  echo "[$(date '+%F %T')] live ${m%%:*}" >> $L
  python3 live_fps.py ${m#*:} 20 logs/live_${m%%:*}.json >> $L 2>&1
  sleep 3
done
echo "[$(date '+%F %T')] eval" >> $L
python3 eval_ladderC.py eval pt_pc_like=$PT pt_640=$PT@fixed fp16=$FP int8=$I8 >> logs/eval.log 2>&1
echo "[$(date '+%F %T')] end rc=$?" >> $L
echo done > logs/measure.done

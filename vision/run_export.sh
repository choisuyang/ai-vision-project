#!/bin/bash
cd ~/vision/ladderC || exit 1
export LD_LIBRARY_PATH=$HOME/.local/lib/python3.10/site-packages/nvidia/cu12/lib:$LD_LIBRARY_PATH
export YOLO_AUTOINSTALL=false
mkdir -p logs
for k in fp16 int8; do
  echo "[$(date '+%F %T')] export $k start" >> logs/export.log
  python3 export_engines.py $k > logs/export_$k.log 2>&1
  echo "[$(date '+%F %T')] export $k end rc=$?" >> logs/export.log
done
echo done > logs/export.done

#!/usr/bin/env bash
# pod4.sh — ROUND 4: the memory model's retrain, step by step, against ONE pod made by tools/rail.py (never any other pod).
#   tools/pod4.sh <ip> <port> <dataDir> push | start <arm> '<args>' | log <arm> | pull <arm>
# What leaves the laptop: public-domain book text (the train bin, as bytes), tools/train_memory.py and the round-3 memory model. No secret goes up.
set -euo pipefail
IP=$1; PORT=$2; DATA=$3; CMD=$4
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p $PORT root@$IP"
SCP="scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -P $PORT"
case $CMD in
  push)
    $SSH "mkdir -p /workspace/data /workspace/out"
    $SCP "$DATA/train.u8.gz" "$DATA/dev.u8" "$DATA/parity.u8" root@$IP:/workspace/data/
    $SCP tools/train_memory.py data/models/weave-text.json root@$IP:/workspace/
    $SSH "cd /workspace/data && gunzip -f train.u8.gz && ls -la" ;;
  start)
    ARM=$5; ARGS=$6
    $SSH -f "cd /workspace && nohup python ${SCRIPT:-train_memory.py} --init ${INIT:-weave-text.json} --data data --out out/$ARM.json $ARGS > $ARM.log 2>&1 < /dev/null &" ;;
  log) ARM=$5; $SSH "tail -n 12 /workspace/$ARM.log; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" ;;
  pull) ARM=$5; mkdir -p out4; $SCP "root@$IP:/workspace/out/$ARM*.json" out4/ ; $SCP root@$IP:/workspace/$ARM.log out4/ ;;
esac

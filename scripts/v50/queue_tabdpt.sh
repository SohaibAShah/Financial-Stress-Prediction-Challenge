#!/usr/bin/env bash
# Second TabDPT batch. Waits for the other project's GPU job to exit and the GPU to be idle, then runs variants one by one.
cd "$(dirname "$0")/../.." || exit 1
while pgrep -f 'train_aug40_when_free.sh' > /dev/null; do sleep 60; done
idle=0
while [ "$idle" -lt 4 ]; do
    if [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000 ]; then idle=$((idle + 1)); else idle=0; fi
    sleep 30
done
run() {
    echo "== $1 start $(date +%T)"
    timeout 2400 .venv/tabdpt/bin/python -u scripts/v50/train_tabdpt.py --tag "$@" --ens 3 || echo "== $1 FAILED (exit $?)"
}
run dpt_top20    --top 20 --seed 99
run dpt_top32    --top 32 --seed 5
run dpt_top16    --top 16 --seed 11
run dpt_top25b   --top 25 --seed 123
run dpt_top25_qn --top 25 --seed 77 --normalizer quantile-normal
run dpt_top25_c12k --top 25 --seed 314 --context 12288
echo "== batch done $(date +%T)"

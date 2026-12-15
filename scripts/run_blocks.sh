#!/usr/bin/env bash
# run_blocks.sh: generate and then score one or more blocks of experiments, one after the other.
#
#   bash scripts/run_blocks.sh configs/val_gamma.yaml [configs/other.yaml ...]
#
# Every step skips what is already on disk (finished batches, scored images), so the same command continues an
# interrupted block. Environment variables:
#   WTG_DATA, WTG_OUT   folders of the datasets and of the outputs (wtg/paths.py)
#   GEN_ARGS            extra arguments of generate.py (default: --compile, about 16 % faster U-Net)
#   TRIES               how many times a step is repeated after a crash (default 3), for unattended runs
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}     # the weights are in the cache: no network needed
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True           # less memory fragmentation with varying batch sizes
GEN_ARGS=${GEN_ARGS---compile}
TRIES=${TRIES:-3}

again() {                                                          # run a command until it succeeds, TRIES times at most
    local k
    for k in $(seq "$TRIES"); do
        "$@" && return 0
        echo "attempt $k of $TRIES failed: $*"; sleep 20
    done
    return 1
}

status=0
for block in "$@"; do
    echo "== $(date '+%d %b %H:%M') generate $block"
    again python scripts/generate.py "$block" $GEN_ARGS || status=1
    echo "== $(date '+%d %b %H:%M') evaluate $block"
    again python scripts/evaluate.py "$block" || status=1          # scores whatever was generated, even a partial block
done
echo "== $(date '+%d %b %H:%M') RUN_BLOCKS_DONE status=$status"
exit $status

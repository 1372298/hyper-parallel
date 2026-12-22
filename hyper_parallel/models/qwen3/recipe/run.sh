#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
cd "$REPO_ROOT"

if [[ "${1:-}" == --single ]]; then
    shift
    nproc="${NPROC_PER_NODE:-1}"
    parallel_args=()
else
    if [[ "${1:-}" == --distributed ]]; then
        shift
    fi
    nproc="${NPROC_PER_NODE:-8}"
    parallel_args=(--accelerator.tp_size=2 --accelerator.cp_size=2
                   '--model.config_overrides={ulysses_cp_size: 2}'
                   --fsdp_config.dp_shard_size=4 --training.global_batch_size=4)
fi

if [[ "${1:-}" == --mfu-experiment ]]; then
    shift
    : "${RISER_TRIAL_DIR:?Use examples/qwen3_mfu/run.sh replay}"
    exec python -m torch.distributed.run --standalone --nproc_per_node="$nproc" \
        examples/qwen3_mfu/tools/worker.py examples/training_demo/train_text.py \
        "$Q3_RUN_DIR/offline.yaml" "${parallel_args[@]}" "$@"
fi

exec torchrun --standalone --nproc_per_node="$nproc" \
    examples/training_demo/train_text.py "$SCRIPT_DIR/qwen3.yaml" "${parallel_args[@]}" "$@"

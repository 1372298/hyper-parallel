#!/usr/bin/env bash
# Opt-in Qwen3-0.6B experiments. Use the caller's activated Python environment.
set -euo pipefail
example="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$example/../.."
tools="$example/tools"
mode="${1:-help}"
case "$mode" in
    probe|packed) ;;
    prepare|dryrun|replay)
        : "${WIKITEXT_PREFIX:?Set WIKITEXT_PREFIX to the absolute indexed training prefix without .bin or .idx}"
        for ext in bin idx; do
            if [[ "$WIKITEXT_PREFIX" != /* || ! -r "$WIKITEXT_PREFIX.$ext" ]]; then
                echo "Missing input or non-absolute path $WIKITEXT_PREFIX.$ext" >&2
                exit 1
            fi
        done
        ;;
    *)
        echo "Usage: bash examples/qwen3_mfu/run.sh {probe|packed|prepare|dryrun|replay}"
        echo "Single chip: Q3_PROBE_DEVICE (default 0). Data: WIKITEXT_PREFIX. Replay: PEAK_TFLOPS per BF16 chip."
        [[ "$mode" == help || "$mode" == --help ]] && exit 0
        exit 2
        ;;
esac
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$tools:$PWD/.agent/skills/mfu-riser/scripts${PYTHONPATH:+:$PYTHONPATH}"
deadline=$(( $(date +%s) + 7200 ))
mkdir -p output/qwen3_mfu
Q3_RUN_DIR=$(mktemp -d "$PWD/output/qwen3_mfu/$mode.XXXXXXXX")
export Q3_RUN_DIR
echo "Experiment directory $Q3_RUN_DIR"
case "$mode" in
    probe) exec python "$tools/replay_probe.py" ;;
    packed) exec python "$tools/check_packed.py" ;;
    replay)
        : "${PEAK_TFLOPS:?Set the dense BF16 peak TFLOP/s of one logical chip on the target machine}"
        python -c 'import math
from settings import PEAK, check
check(math.isfinite(PEAK) and PEAK > 0, "Expected a positive finite PEAK_TFLOPS")'
        [[ "${CANN_VERSION:-}" == 9.2.0 ]] || { echo "Expected CANN_VERSION=9.2.0" >&2; exit 1; }
        Q3_DEVICE_MODEL=$(python "$tools/isolation.py" model)
        export Q3_DEVICE_MODEL Q3_PROBE_DEVICE=0
        ;;
esac

python "$tools/prepare.py"
if [[ "$mode" == prepare ]]; then
    exit 0
elif [[ "$mode" == dryrun ]]; then
    cp "$Q3_RUN_DIR/offline.yaml" "$Q3_RUN_DIR/dryrun.yaml"
    echo 'dry_run: {rank_id: 0}' >> "$Q3_RUN_DIR/dryrun.yaml"
    exec python -m torch.distributed.run --standalone --nproc_per_node=8 "$tools/host_mesh_dry.py" \
        "$Q3_RUN_DIR/dryrun.yaml" --accelerator.tp_size=2 --accelerator.cp_size=2 \
        '--model.config_overrides={ulysses_cp_size: 2}' --fsdp_config.dp_shard_size=4 --training.global_batch_size=8
fi

run="$Q3_RUN_DIR/series"
controller=(python "$tools/controller.py")
python "$tools/isolation.py" "$(( deadline - $(date +%s) - 210 ))"
"${controller[@]}" setup "$(( deadline - $(date +%s) ))" 6
"${controller[@]}" init --run-dir "$run" --config "$Q3_RUN_DIR/run.json"
trap '"${controller[@]}" report --run-dir "$run"; "${controller[@]}" status --run-dir "$run"' EXIT
"${controller[@]}" trial --run-dir "$run" --plan "$Q3_RUN_DIR/baseline.json"
for variant in reuse_mask confirm; do
    if [[ "$variant" == confirm ]] && ! python -c 'from settings import TASK, read
state = read(TASK / "series/controller.json")
raise SystemExit(state["best"] == state["baseline"])'; then
        echo "Candidate was not retained. Skipping confirmation."
        break
    fi
    plan=$(python "$tools/propose.py" "$run" "$variant")
    "${controller[@]}" trial --run-dir "$run" --plan "$plan"
done

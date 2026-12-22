# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Resolve the requested relative target from a verified frozen baseline for MFU Riser v1."""
from pathlib import Path
import sys

import mfu_riser
from settings import EXAMPLE, RECIPE, REPO, TASK, check, read, save, sha

LOAD_VERIFIED = mfu_riser.load_run


def relative_target(root: Path) -> tuple[dict, dict]:
    """Resolve the absolute target only from a verified baseline receipt."""
    config, state = LOAD_VERIFIED(root)
    if state["baseline"] is not None:
        name = state["baseline"]
        receipt = root / "trials" / name / "result.json"
        check(sha(receipt)==state["result_hashes"][name], "Baseline receipt changed")
        baseline = read(receipt)
        check(baseline["decision"]=="baseline", "Missing baseline")
        target = baseline["metrics"]["mfu_percent"] * (1 + config["relative_gain"])
        config = dict(config, target_mfu_percent=target)
    return config, state


def setup(seconds: int, trials: int, dest: Path) -> None:
    """Pin adapters, validation inputs and budgets for a new series."""
    stages = ["precheck","benchmark","profile","validate","cleanup"]
    scripts = [str(path) for path in sorted((EXAMPLE / "tools").glob("*.py"))]
    scripts.extend(str(EXAMPLE / f) for f in ("inputs.json", "boundaries.json", "prior.json", "run.sh"))
    validators = scripts + [str(TASK/f) for f in ("rows.json","expected.json","resolved.json",
                                               "workload.json","offline.yaml")]
    validators += [str(REPO/".agent/skills/mfu-riser/scripts"/f) for f in ("mfu_riser.py","riser_contract.py",
                                                                          "collect_state.py")]
    # The v1 controller requires a positive absolute target even before a baseline exists.
    # At baseline there is no decision against a target. Subsequent calls use the frozen formula.
    config = dict(schema="mfu-riser/v1", rsi_mode="acceptance", workload=read(TASK/"workload.json"),
                  min_measurement_steps=20, target_mfu_percent=100, relative_gain=.05,
                  target_rule="resolved by controller.py from validated initial baseline x 1.05; 100 ignored before it",
                  max_trials=trials, max_seconds=seconds, noise_fraction=.02, command_timeout_seconds=1100,
                  performance_policy=dict(validation_level="acceptance", tunable_workload_fields=[],
                                          low_mfu_threshold_percent=10, flops_accounting=dict(method="architecture_aware")),
                  criteria=dict(window=[11,30], loss_and_grad_norm="mean abs <=0.02 OR mean relative <=0.02 each",
                                first_loss_abs=1e-5, replay="exact including resumed updates 16-30",
                                exact_path="bitwise outputs and input gradients, identical scalar trajectory and parameter hashes",
                                bf16_rounded_path="module output and each input gradient relative L2 <=0.01, finite",
                                determinism="same seed, repeated trajectory, all ranks",
                                calibration="2% predeclared confirmation band. Report A/A when available."),
                  learning_repository=str(REPO), recipe_sha256=sha(RECIPE/"qwen3.yaml"),
                  offline_sha256=sha(TASK/"offline.yaml"), validator_files=validators,
                  commands={s:[sys.executable,str(EXAMPLE/"tools/adapter.py"),s] for s in stages})
    paths = ["hyper_parallel", "examples/training_demo/train_text.py", "examples/qwen3_mfu/model/config.json"]
    paths += [str(Path(p).relative_to(REPO)) for p in validators]
    plan = dict(kind="baseline", parent=None, workspace=str(REPO), source_paths=paths, actions=[])
    save(dest / "run.json",config)
    save(dest / "baseline.json",plan)


if __name__=="__main__":
    mfu_riser.load_run = relative_target
    if sys.argv[1] == "setup":
        dest = Path(sys.argv[4]) if len(sys.argv)>4 else TASK
        setup(int(sys.argv[2]),int(sys.argv[3]),dest)
    else:
        sys.exit(mfu_riser.main())

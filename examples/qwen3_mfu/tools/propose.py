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
"""Make an evidence-bound candidate or independent confirmation for a local MFU Riser series."""
import sys
from pathlib import Path
from settings import EXAMPLE, REPO, read, save, check

run = Path(sys.argv[1]).resolve()
trial = sys.argv[2]
state = read(run/"controller.json")
best = state["best"]
check(best and not state["pending"], "A validated parent is required")
parent = run/"trials"/best
receipt = read(parent/"result.json")
plan = receipt["plan"].copy()
plan["parent"] = best
if trial == "confirm":
    plan["kind"] = "confirm"
elif trial == "reuse_mask":
    check(not plan["actions"], "Intended for a dense reference")
    trace = read(parent/"profile/state.json")
    check(trace["valid"], "Invalid profile")
    kernels = [op for item in trace["operators"] for op in item["hotspots"]]
    masks = [op for op in kernels if any(term in op["operator"].lower() for term in
            ("logicalnot","logicalor","reduceany","bitwise","maskedfill","flashattention","less","select"))]
    check(masks, "Review profile for attention kernels first")
    action = EXAMPLE / "tools/variants/reuse_mask.py"
    base_ms = 1000*receipt["metrics"]["mean_step_seconds"]
    plan.update(kind="candidate",actions=[trial], operator_scope="equivalent_implementation",
        source_paths=plan["source_paths"]+[str(action.relative_to(REPO))],
        observation=f"Rank 0 and selected ranks, updates 11-12. Dense mask preparation in _fusion_attention.py. "
                    f"Profile kernel types {sorted(set(op['operator'] for op in masks))}.",
        mechanism="Reuse immutable explicit causal NPU masks and valid-row predicates within one Qwen3Model.forward. "
                  "Preserve the original FA, input and label tensors, gradients and distributed communication.",
        expected_effect= "Avoid 108 mask preparations per update. "
                        f"Need {base_ms*(1-1/1.05):.2f} ms to reach 5%. Exposed fraction unknown.",
        falsifier="Any scalar, parameter or derivative mismatch, fewer than 108 hits per update or negligible step gain.",
        compatibility="Torch 2.13 torch_npu CANN 9.2 BF16 GQA, 4/2 local heads, D128, S4096. "
                      "Scope reset on exit. Different storage, mutation and additive-mask fallback tested.",
        evidence=[str(parent/"profile/state.json"), str(parent/"probe.json")],
        knowledge=[str(REPO/".agent/skills/perf-playbook/references/feature-scenarios.md"),
                   str(REPO/".agent/skills/mfu-riser/references/acceptance.md")])
else:
    raise ValueError(trial)
save(run/f"{trial}-{len(state['attempts']):02d}.json",plan)
print(run/f"{trial}-{len(state['attempts']):02d}.json")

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
"""Compare attention representation only, on a single free device."""
import os

import torch

from probe import evaluate, isolation, latency, _npu_dense, mask, lengths
from settings import TASK, save, check
from isolation import inventory


def packed(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, keep: torch.Tensor, **kwargs: object) -> torch.Tensor:
    """Use document lengths instead of the equivalent dense block mask."""
    check(keep is mask, "Unexpected probe mask")
    opts = dict(kwargs, lengths=(tuple(lengths),tuple(lengths)))
    return _npu_dense(q, k, v, None, **opts)


isolation(packed)
results=[]
for left, right in zip(evaluate(_npu_dense),evaluate(packed),strict=True):
    diff = (left.float()-right.float())
    results.append(dict(rel=(diff.norm()/left.float().norm()).item(),maximum=diff.abs().max().item(),
                        equal=torch.equal(left,right)))
stats = {"baseline_ms": latency(_npu_dense), "packed_ms":latency(packed), "errors":results,
         "boundaries":lengths, "device":torch.npu.current_device()}
stats["occupancy"] = inventory((stats["device"],))["jobs"]
check([job["pid"] for job in stats["occupancy"]] == [os.getpid()], "Competing process on probe device")
print(stats)
save(TASK/"check_packed.json",stats)

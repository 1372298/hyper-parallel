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
"""Mask isolation and local operator checks before running the distributed job."""
import importlib
import os
from pathlib import Path
import statistics
import time
from typing import Callable

from settings import TASK, EXAMPLE, REPO, check, read, save, sha, digest
from isolation import inventory

DIR = Path(os.environ.get("RISER_TRIAL_DIR", TASK))
CTX = read(DIR/"context.json") if (DIR/"context.json").exists() else None
BINDING = {}
if CTX:
    BINDING.update(source_digest=digest({k:sha(REPO/k) for k in CTX["source_manifest"]}),
                   trial_token=os.environ["RISER_TRIAL_TOKEN"])
    check(CTX["source_digest"] == BINDING["source_digest"], "Stale precheck")

import torch
import torch_npu
import hyper_parallel
from hyper_parallel.components.ops.impl.attention import _npu_dense

check(Path(hyper_parallel.__file__).resolve().parent==REPO/"hyper_parallel", "Wrong HP")
device_id = int(os.environ.get("Q3_PROBE_DEVICE", "0"))
check(not inventory((device_id,))["jobs"], "NPU occupied")
torch.npu.set_device(device_id)
device = torch.device("npu", device_id)
torch.manual_seed(42)
torch.npu.manual_seed(42)
torch.use_deterministic_algorithms(True, warn_only=True)
torch.npu.matmul.allow_hf32 = False
boundaries = read(EXAMPLE / "boundaries.json")
lengths = boundaries[0]
mask = torch.zeros((1,1,4096,4096), dtype=torch.bool)
for begin, end in zip([0]+lengths, lengths):
    mask[:,:,begin:end,begin:end] = torch.ones(end-begin,end-begin,dtype=torch.bool).tril()
mask = mask.to(device)
inputs = tuple(torch.randn(1,h,4096,128,dtype=torch.bfloat16,device=device) for h in (4,2,2))
grad = torch.randn(1,4096,4,128,dtype=torch.bfloat16,device=device)
kwargs = dict(causal=True,scale=128**-.5,dropout=0.,window=None,lengths=None,query_offset=None)


def evaluate(fn: Callable, tensors: tuple = inputs, keep: torch.Tensor = mask,
             upstream: torch.Tensor = grad) -> tuple:
    """Return finite outputs and the three input derivatives."""
    values = [t.detach().requires_grad_() for t in tensors]
    y = fn(*values,keep,**kwargs)
    derivatives = torch.autograd.grad(y, values, upstream)
    result = (y.detach(),*derivatives)
    check(all(torch.isfinite(t).all().item() for t in result), "Nonfinite attention output or derivative")
    return result


def latency(fn: Callable) -> float:
    """Measure median synchronized forward and backward time after warmup."""
    times = []
    for i in range(13):
        values = [t.detach().requires_grad_() for t in inputs]
        torch.npu.synchronize()
        t0 = time.perf_counter()
        y = fn(*values,mask,**kwargs)
        torch.autograd.grad(y,values,grad)
        torch.npu.synchronize()
        if i >= 3:
            times.append(1e3 * (time.perf_counter()-t0))
    return statistics.median(times)


def isolation(fn: Callable) -> None:
    """Reject leakage of values or gradients between different documents."""
    cutoff = lengths[0]
    value = inputs[2].clone()
    value[:,:,:cutoff,:] += 3
    upstream = grad.clone()
    upstream[:,:cutoff] = 0
    old = evaluate(fn,upstream=upstream)
    changed = evaluate(fn,(*inputs[:2],value),upstream=upstream)
    check(torch.equal(old[0][:,cutoff:],changed[0][:,cutoff:]), "Cross-document value leak")
    check(not torch.equal(old[0][:,:cutoff],changed[0][:,:cutoff]), "Perturbation did not engage")
    check(all(torch.count_nonzero(g[:,:,:cutoff]).item()==0 for g in old[1:]), "Cross-document gradient leak")


if __name__ == "__main__":
    isolation(_npu_dense)
    result = dict(**BINDING, device=torch.npu.get_device_name(device_id), torch=torch.__version__,
                  torch_npu=torch_npu.__version__, hp=hyper_parallel.__file__, isolation=True,
                  reference_median_ms=latency(_npu_dense), shape=[list(t.shape) for t in inputs],
                  mask_ends=lengths, dtype="BF16", cutoff=lengths[0])
    if CTX and CTX["plan"]["actions"]:
        impl = importlib.import_module("variants." + CTX["plan"]["actions"][0])
        result.update(impl.precheck(evaluate, isolation, latency, _npu_dense, mask))
    save(DIR/"probe.json", result)
    print(result, flush=True)

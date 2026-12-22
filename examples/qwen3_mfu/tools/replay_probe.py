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
"""Independent attention A/B microbenchmark. This session never emits a distributed MFU."""
import os
import statistics
import sys
import time

import torch
import torch_npu
from settings import EXAMPLE, TASK, sha, check, save
from isolation import inventory
from probe import boundaries, evaluate, isolation, latency, _npu_dense, inputs, mask, grad, kwargs, device
from variants import reuse_mask as variant

destination = TASK / "attention.json"
report = dict(utc_seconds=time.time(), source={name: sha(EXAMPLE / name) for name in
              ("tools/probe.py", "tools/variants/reuse_mask.py", "boundaries.json", "tools/replay_probe.py")},
              env=dict(torch=torch.__version__, torch_npu=torch_npu.__version__, cann=os.getenv("CANN_VERSION"),
                       device=torch.npu.get_device_name(device.index)),
              rank_device=str(device), shape=[list(t.shape) for t in inputs], seed=42, command=sys.argv, pid=os.getpid())
report["checks"] = variant.precheck(evaluate,isolation,latency, _npu_dense, mask)
report["cases"] = []
report["observations"] = []


def check_device() -> None:
    """Check that only this probe occupies the requested logical chip."""
    jobs = inventory((device.index,))["jobs"]
    check(len(jobs)==1 and jobs[0]["pid"]==os.getpid(), "Competing process detected on probe device")
    report["observations"].append(jobs)


def suite() -> None:
    """Check a cache hit with distinct QKV tensors for every boundary pattern."""
    for index, ends in enumerate(boundaries):
        if index % 60 == 0:
            check_device()
        spans = torch.tensor([b-a for a,b in zip([0]+ends, ends)])
        ids = torch.arange(len(ends)).repeat_interleave(spans)
        keep = (ids[:,None] == ids).tril_()[None,None].to(device)
        tensors = tuple(torch.randn_like(t) for t in inputs)
        reference = evaluate(_npu_dense, tensors, keep)
        with variant.probe_scope() as calls:
            evaluate(_npu_dense, inputs, keep)
            actual = evaluate(_npu_dense, tensors, keep[..., :4096])
        matches = [torch.equal(a,b) for a,b in zip(actual,reference,strict=True)]
        check(all(matches) and calls=={"build":1,"reuse":1},f"Boundary mismatch at {index}")
        report["cases"].append(dict(row=index, segments=len(ends), exact=matches, calls=calls))


def repeated(fast: bool, qkv: list) -> float:
    """Time a 28-layer group, including initial context construction."""
    with variant.probe_scope(fast) as calls:
        torch.npu.synchronize()
        begin = time.perf_counter()
        outs = [_npu_dense(*xs,mask[..., :4096],**kwargs) for xs in qkv]
        for xs, y in reversed(list(zip(qkv,outs))):
            torch.autograd.grad(y, xs, grad)
        torch.npu.synchronize()
        ms = 1000*(time.perf_counter()-begin)
        check(not fast or calls=={"build":1,"reuse":27}, "Missing cache engagement")
        return ms


if __name__=="__main__":
    suite()
    qkv = [tuple(torch.randn_like(x).requires_grad_() for x in inputs) for _ in range(28)]
    pairs = []
    for i in range(24):
        times = {}
        for fast in ([False,True] if i%2==0 else [True,False]):
            times["reuse" if fast else "baseline"] = repeated(fast,qkv)
        if i>=4:
            pairs.append(times)
    check_device()
    report["groups_of_28_ms"] = pairs
    report["mean_ms"] = {k:statistics.mean(pair[k] for pair in pairs) for k in ("baseline","reuse")}
    report["median_ms"] = {k:statistics.median(pair[k] for pair in pairs) for k in ("baseline","reuse")}
    save(destination,report)
    print(destination,report["mean_ms"],report["median_ms"],len(report["cases"]))

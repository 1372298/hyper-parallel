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
"""Reuse identical dense NPU attention metadata within one Qwen3 forward pass."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import wraps
from typing import Callable, Iterator

import torch
from hyper_parallel.components.ops.impl import _fusion_attention as fa
from hyper_parallel.models.qwen3.modeling_qwen3 import Qwen3Model

_SCOPE = ContextVar("qwen3_mask_scope", default=None)
_ORIGINAL = fa._prepare_fusion_attention_context


def _cached(module, q, k, v, mask, options):
    cache = _SCOPE.get()
    if (cache is None or module is not None or mask is None or mask.dtype != torch.bool
            or q.device.type != "npu" or tuple(mask.shape) != (1,1,4096,4096)
            or tuple(q.shape) != (1,4,4096,128) or tuple(k.shape) != (1,2,4096,128)
            or v.shape != k.shape or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
            or not options.get("is_causal") or options.get("sliding_window") is not None
            or options.keys() - {"is_causal", "sliding_window"} or torch.is_inference_mode_enabled()):
        return _ORIGINAL(module, q, k, v, mask, options)
    key = (mask.device, mask.data_ptr(), mask.stride(), mask._version)
    counters = cache["counters"]
    if cache.get("key") == key:
        counters["reuse"] = counters.get("reuse", 0) + 1
        return replace(cache["context"], query=q, key=k, value=v)
    context = _ORIGINAL(module, q, k, v, mask, options)
    cache.update(key=key, source=mask, context=replace(context, query=None, key=None, value=None))
    counters["build"] = counters.get("build", 0) + 1
    return context


def install(counters: dict) -> None:
    """Install process-local hooks for a single training worker."""
    original = Qwen3Model.forward

    @wraps(original)
    def scoped(*args, **kwargs):
        token = _SCOPE.set({"counters":counters})
        try:
            return original(*args, **kwargs)
        finally:
            _SCOPE.reset(token)

    Qwen3Model.forward = scoped
    fa._prepare_fusion_attention_context = _cached


@contextmanager
def probe_scope(enabled: bool = True) -> Iterator[dict]:
    """Temporarily instrument one probe and restore the original implementation on exit."""
    calls = {}
    if not enabled:
        yield calls
        return
    token = _SCOPE.set({"counters": calls})
    previous = fa._prepare_fusion_attention_context
    fa._prepare_fusion_attention_context = _cached
    try:
        yield calls
    finally:
        fa._prepare_fusion_attention_context = previous
        _SCOPE.reset(token)


def precheck(evaluate: Callable, isolation: Callable, latency: Callable, dense: Callable,
             mask: torch.Tensor) -> dict:
    """Require parity on cache hits, replacement, mutation and additive mask fallback."""
    reference = evaluate(dense)
    with probe_scope() as calls:
        isolation(dense)
        results = evaluate(dense)
        if not all(torch.equal(a,b) for a,b in zip(reference,results,strict=True)):
            raise ValueError("Attention or derivative mismatch")
        local_ms = latency(dense)
        if calls["build"] != 1 or calls["reuse"] < 2:
            raise ValueError(f"Mask reuse did not engage {calls}")
        changed = mask.clone()
        changed[...,1,:] = False
        masked = evaluate(dense,keep=changed)
        changed[...,1,:2] = True
        updated = evaluate(dense,keep=changed)
        if calls["build"] != 3:
            raise ValueError("Replacement or mutation not recognized")
        fallback = evaluate(dense,keep=mask.to(torch.float32).logical_not().float().mul(-1e9))
    changed[...,1,:] = False
    expected = evaluate(dense,keep=changed)
    for before, after in ((masked,expected), (updated,reference), (fallback,reference)):
        if not all(torch.equal(a,b) for a,b in zip(before,after,strict=True)):
            raise ValueError("Mutation/fallback mismatch")
    return dict(exact=True, parity=True, fallback=True, calls=calls, median_ms=local_ms,
                required_calls=dict(reuse=108,build=4), metrics="bitwise y, dQ, dK, dV")

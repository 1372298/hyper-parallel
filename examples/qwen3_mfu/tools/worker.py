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
"""Launch the unmodified training demo after installing a rank-local measurement observer."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
from typing import Any

from settings import REPO, STEPS, check, digest, read, save, sha, workload

DIR = Path(os.environ["RISER_TRIAL_DIR"])
PHASE = os.environ["Q3_PHASE"]
OUT = DIR / PHASE
RANK = int(os.environ["RANK"])
TOKEN = os.environ["RISER_TRIAL_TOKEN"]
CTX = read(DIR / "context.json")
save(OUT / f"pid{RANK}.json", dict(pid=os.getpid(), token=TOKEN))
MANIFEST = {name: sha(REPO / name) for name in CTX["source_manifest"]}
SOURCE = digest(MANIFEST)
check(SOURCE == CTX["source_digest"] and TOKEN == CTX["trial_token"], "Source or trial mismatch at worker import")

# The source receipt above must precede every framework import.
import torch
import torch.distributed as dist
import torch_npu
import hyper_parallel
from hyper_parallel.trainer.text_trainer import TextTrainer
from hyper_parallel.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

check(Path(hyper_parallel.__file__).resolve().parent == REPO / "hyper_parallel", "Stale HP import")
ORIGINAL_INIT = TextTrainer.__init__
ORIGINAL_STEP = TextTrainer.train_step
ORIGINAL_MICRO = TextTrainer.on_micro_step_begin
ACTIONS = CTX["plan"]["actions"]
IMPL = importlib.import_module("variants." + ACTIONS[0]) if ACTIONS else None
BATCHES = []
COUNTS = {}
sys.argv.pop(0)


def weights(model: torch.nn.Module, tag: str) -> str:
    """Fingerprint local parameter shards between timed steps."""
    hashes = {}
    for name, value in model.named_parameters():
        local = value.to_local() if hasattr(value, "to_local") else value
        data = local.detach().contiguous().cpu()
        check(torch.isfinite(data).all().item(), "Nonfinite " + name)
        hashes[name] = dict(sha256=hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest(),
                            dtype=str(data.dtype), shape=list(data.shape), logical=list(value.shape))
    check(len(hashes) >= 28 * 7, "Incomplete model")
    save(OUT / f"{tag}{RANK}.json", hashes)
    return digest(hashes)


def tensor_sha(tensor: torch.Tensor) -> str:
    """Hash a contiguous copy of a training tensor."""
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def inspect_batch(batch: dict) -> dict:
    """Record actual inputs after sharding for comparison with the offline oracle."""
    ids, labels, pos = [batch[k].detach().long().reshape(-1) for k in ("input_ids", "shift_labels", "position_ids")]
    check(ids.numel() == labels.numel() == pos.numel() == 2048, "CP local length")
    mask = batch["attention_mask"]
    check(mask.dtype == torch.bool and list(mask.shape) == [1, 1, 4096, 4096], "Dense keep mask")
    check(torch.equal(labels, batch["labels"].long().reshape(-1)), "Labels changed")
    check(batch["loss_mask"].numel() == 2048 and bool((batch["loss_mask"] == 1).all()), "Unexpected padding")
    return dict(ids=tensor_sha(ids), labels=tensor_sha(labels), positions=tensor_sha(pos),
                mask=tensor_sha(mask), loss_mask=tensor_sha(batch["loss_mask"]), tokens=int(batch["token_count"]))


def initialize(self: TextTrainer, cfg: Any) -> None:
    """Wrap trainer initialization to capture model and environment receipts."""
    raw_cfg = cfg.to_dict()
    save(OUT / f"resolved{RANK}.json", raw_cfg)
    if IMPL:
        IMPL.install(COUNTS)
    ORIGINAL_INIT(self, cfg)
    base = self.base
    model = base.model
    device = torch.npu.current_device()
    mesh = base.mesh
    check(isinstance(model, Qwen3ForCausalLM), str(type(model)))
    check(device == RANK == dist.get_rank(), "Device or rank mismatch")
    device_name = torch.npu.get_device_name(device)
    measured = workload(cfg, dist.get_world_size(), base.num_micro_batches, os.environ["Q3_DEVICE_MODEL"])
    check(measured == CTX["config"]["workload"], f"Worker mismatch {measured!r}")
    check(cfg.model.load_base_model is False and not hasattr(model, "_hp_checkpoint_load_report"), "Not random init")
    check([mesh.dp_size, mesh.tp_size, mesh.cp_size, mesh.dp_shard_size] == [2, 2, 2, 4], "Wrong mesh")
    check(cfg.profiler.enable == (PHASE == "capture"), "Wrong capture state")
    check(cfg.training.seed == 42 and torch.are_deterministic_algorithms_enabled(), "Determinism not requested")
    shape = {k: getattr(base.model_config, k) for k in ("hidden_size", "intermediate_size", "num_hidden_layers",
             "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size", "tie_word_embeddings")}
    actual = dict(rank=RANK, pid=os.getpid(), device=device, device_name=device_name, source_digest=SOURCE,
                  trial_token=TOKEN, shape=shape, topology=[mesh.dp_rank, mesh.cp_rank, mesh.tp_rank],
                  initial=weights(model, "init"), hp=hyper_parallel.__file__, argv=sys.argv, workload=measured,
                  torch=torch.__version__, torch_npu=torch_npu.__version__, cann=os.environ["CANN_VERSION"],
                  profiler=cfg.profiler.enable, optim=type(base.optimizer).__name__, python=sys.executable,
                  semantics={k: raw_cfg[k] for k in ("model", "training", "fsdp_config", "accelerator", "dataset",
                                                     "dataloader", "optimizer", "lr_scheduler", "activation_checkpoint")})
    save(OUT / f"runtime{RANK}.json", actual)
    torch.npu.reset_peak_memory_stats()


def micro(self: TextTrainer, batch: dict) -> None:
    """Retain batch references for inspection after the synchronized boundary."""
    BATCHES.append(dict(batch))
    return ORIGINAL_MICRO(self, batch)


def step(self: TextTrainer, iterator: Any) -> dict:
    """Time one complete training update and audit the result outside the timed region."""
    base = self.base
    # Capture and resume are two parts of one 30-update untimed correctness replay.
    if PHASE == "capture" and base.state.global_step == 15:
        raise StopIteration
    BATCHES.clear()
    before = COUNTS.copy()
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()
    start = time.perf_counter()
    metrics = ORIGINAL_STEP(self, iterator)
    torch.npu.synchronize()
    duration = time.perf_counter() - start
    number = int(base.state.global_step)
    counters = torch.npu.memory_stats()
    schedulers = base.lr_scheduler if isinstance(base.lr_scheduler, list) else [base.lr_scheduler]
    group_lrs = [float(lr) for scheduler in schedulers for lr in scheduler.get_last_lr()]
    row = dict(step=number, loss=float(metrics["loss"]), grad_norm=float(metrics["grad_norm"]),
               time_s=duration, trial_token=TOKEN, rank=RANK, lr=group_lrs,
               batches=[inspect_batch(b) for b in BATCHES], source_digest=SOURCE,
               calls={k: v-before.get(k, 0) for k, v in COUNTS.items()},
               peak=torch.npu.max_memory_allocated(), reserved_peak=torch.npu.max_memory_reserved(),
               memory={k: counters.get(k) for k in ("allocated_bytes.all.current", "reserved_bytes.all.current",
                        "active_bytes.all.current", "inactive_split_bytes.all.current", "num_alloc_retries","num_ooms")})
    BATCHES.clear()
    if number in (1, 15, STEPS):
        row["parameters"] = weights(base.model, "after" + str(number) + "_")
    with (OUT / f"steps_rank{RANK}.jsonl").open("a") as handle:
        print(json.dumps(row, allow_nan=False), file=handle)
    return metrics


TextTrainer.__init__ = initialize
TextTrainer.train_step = step
TextTrainer.on_micro_step_begin = micro
if PHASE == "capture":
    factory = torch_npu.profiler.profile

    def profile_shapes(*args: Any, **kwargs: Any) -> Any:
        """Request shape information only during the separate profiling pass."""
        kwargs["record_shapes"] = True
        return factory(*args, **kwargs)

    torch_npu.profiler.profile = profile_shapes
runpy.run_path(sys.argv[0], run_name="__main__")
save(OUT / f"done{RANK}.json", dict(trial_token=TOKEN, source_digest=SOURCE, rank=RANK))

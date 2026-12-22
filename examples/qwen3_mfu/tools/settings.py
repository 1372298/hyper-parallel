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
"""Pinned 4K WikiText task and command line overrides for the distributed Qwen3 recipe."""
import hashlib
import json
import os
from pathlib import Path
import socket
from typing import Any

import yaml

EXAMPLE = Path(__file__).resolve().parents[1]
REPO = EXAMPLE.parents[1]
TASK = Path(os.environ["Q3_RUN_DIR"]).resolve()
RECIPE = REPO / "hyper_parallel/models/qwen3/recipe"
MODEL = EXAMPLE / "model"
DATA = Path(os.environ.get("WIKITEXT_PREFIX", "")).expanduser().resolve()
STEPS, FIRST = 30, 11
PEAK = float(os.environ.get("PEAK_TFLOPS", "0"))
CONVENTION = "6x active linear weights per token + 12x Q width per visible causal document pair per layer"
SCOPE = "max rank synchronized TextTrainer.train_step incl. data, clipping, AdamW, scheduler, logging, final device sync"


def digest(data: Any) -> str:
    """Fingerprint a JSON object using the controller convention."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path: Path) -> str:
    """Hash a source or input file."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path: Path, value: Any) -> None:
    """Publish complete JSON atomically for concurrent observers."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read(path: Path) -> Any:
    """Read a JSON artifact."""
    return json.loads(Path(path).read_text())


def check(condition: bool, message: str) -> None:
    """Reject an invalid experiment or receipt."""
    if not condition:
        raise ValueError(message)


def overrides() -> dict:
    """Build the offline recipe while inheriting optimization and initialization settings."""
    base = yaml.safe_load((RECIPE / "qwen3.yaml").read_text())
    training = {k: v for k, v in base["training"].items() if k not in ("epochs", "max_steps")}
    training.update(global_batch_size=8, train_iters=STEPS)
    dataset = dict(
        _target_="hyper_parallel.data.text.build_dataset.build_indexed_text_dataset",
        model_assets=dict(tokenizer=dict(
            _target_="hyper_parallel.data.text.build_tokenizer.AutoTokenizer.from_pretrained",
            tokenizer_type="pretokenized", vocab_size=151936, eod_token_id=1, pad_token_id=0)),
        data_path=str(DATA),
        data_config=dict(max_seq_len=4096, split="1, 0, 0", mock_data=False, distributed_walk=True,
                         low_level_dataset=dict(_target_="hyper_parallel.data.offline.dataset.GPTDataset"),
                         simple_blend="no", data_cache_path=str(TASK / "index_cache"),
                         labels_are_shifted=True, create_attention_mask_in_dataloader=True,
                         reset_attention_mask=True, create_ltor_fields_in_dataloader=False))
    loader = dict(_target_="hyper_parallel.data.batching.FixedBatchDataLoader",
                  collate_fn=dict(_target_="hyper_parallel.data.batching.build_default_collate_fn"),
                  get_batch=dict(_target_="hyper_parallel.data.batching.TextParallelBatch",
                                 source_type="offline", attention_mode="dense"), sampler_type="single")
    base.update(training=training, dataset=dataset, dataloader=loader)
    base["model"].update(pretrained_model_name_or_path=str(MODEL), load_base_model=False)
    return base


def workload(cfg: Any, world: int, accum: int, device_name: str) -> dict:
    """Describe the frozen workload independently at preparation and on each worker."""
    prefix = Path(cfg.dataset.data_path)
    return dict(model="Qwen3-0.6B HP", model_config_sha256=sha(Path(cfg.model.pretrained_model_name_or_path)/"config.json"),
                weights_id=f"random-init seed={cfg.training.seed} init={cfg.model_init_dtype}",
                dataset_id=[sha(prefix.with_suffix(ext)) for ext in (".bin", ".idx")],
                optimizer=cfg.to_dict()["optimizer"], lr_scheduler=cfg.to_dict()["lr_scheduler"],
                precision=cfg.model.torch_dtype, routing="native", global_batch_size=cfg.training.global_batch_size,
                micro_batch_size=cfg.training.micro_batch_size, sequence_length=cfg.dataset.data_config["max_seq_len"],
                gradient_accumulation_steps=accum, world_size=world, nodes=[socket.gethostname()],
                device=device_name, peak_tflops_per_device=PEAK, flops_convention=CONVENTION,
                timing_scope=SCOPE, train_steps=cfg.training.train_iters, window=[FIRST,STEPS],
                parallel=[cfg.accelerator.tp_size, cfg.accelerator.cp_size, cfg.fsdp_config.dp_shard_size,
                          cfg.model.config_overrides["ulysses_cp_size"], cfg.accelerator.pp_size])

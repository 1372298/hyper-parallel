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
"""Resolve the distributed recipe and verify the exact indexed train split offline."""
import hashlib
import os
import yaml
import numpy as np
from settings import EXAMPLE, TASK, STEPS, check, save, read, overrides, workload
from oracle import build
from hyper_parallel.trainer.config.parser import parse_training_args


recipe = TASK / "offline.yaml"
recipe.write_text(yaml.safe_dump(overrides(), sort_keys=False))
cli = [str(recipe), "--accelerator.tp_size=2", "--accelerator.cp_size=2",
       "--model.config_overrides={ulysses_cp_size: 2}", "--fsdp_config.dp_shard_size=4",
       "--training.global_batch_size=4", "--training.global_batch_size=8"]
cfg = parse_training_args(cli)
save(TASK / "resolved.json", cfg.to_dict())
description = workload(cfg, 8, 4, os.environ.get("Q3_DEVICE_MODEL", "unmeasured"))
for key, value in read(EXAMPLE / "inputs.json").items():
    check(description[key] == value, f"{key} mismatch, use the original offline split and Qwen3 config")
check(cfg.training.seed == 42 and cfg.training.global_batch_size == 8, "Unexpected training overrides")
save(TASK / "workload.json", description)
tok = cfg.dataset.model_assets.tokenizer.build(pretrained_model_name_or_path=cfg.model.pretrained_model_name_or_path)
ds = cfg.dataset.build(tokenizer=tok, training_config=cfg.training)[0]

rows = []
for i in range(STEPS * 8):
    row = ds[i]
    ids, labels = [np.asarray(row[key], dtype="<i8").reshape(-1) for key in ("input_ids", "labels")]
    check(ids.size == labels.size == 4096 and np.array_equal(ids[1:], labels[:-1]), "next-token shift")
    check(0 < ids.min() and 0 < labels.min() and max(ids.max(), labels.max()) < 151936, "vocabulary")
    ends = sorted(set((np.where(ids == 1)[0] + 1).tolist() + [4096]))
    parts = [dict(ids=hashlib.sha256(a.tobytes()).hexdigest(), labels=hashlib.sha256(b.tobytes()).hexdigest())
             for a, b in zip(np.split(ids, 2), np.split(labels, 2))]
    rows.append(dict(parts=parts, ends=ends))
check([r["ends"] for r in rows] == read(EXAMPLE / "boundaries.json"), "Document boundaries changed")
save(TASK / "rows.json", rows)
build()
print("Verified", len(rows), "rows")

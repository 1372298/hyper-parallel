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
"""Derive input signatures and useful work separately from Trainer runtime instrumentation."""
import hashlib
import numpy as np
from settings import EXAMPLE, MODEL, TASK, read, save, check


def sha_array(data: np.ndarray) -> str:
    """Hash the expected tensor bytes on the host."""
    return hashlib.sha256(data.tobytes()).hexdigest()


def build() -> None:
    """Compute reference signatures for both context-parallel slices of each row."""
    config = read(MODEL / "config.json")
    rows = read(TASK / "rows.json")
    result = []
    for index, row in enumerate(rows):
        keep = np.zeros((4096, 4096), dtype=np.bool_)
        pairs = 0
        start = 0
        for end in row["ends"]:
            length = end - start
            keep[start:end, start:end] = np.tri(length, dtype=np.bool_)
            start = end
            pairs += length * (length + 1) // 2
        check(start == 4096 and keep.sum() == pairs, "Invalid attention length")
        for cp, part in enumerate(row["parts"]):
            part.update(positions=sha_array(np.arange(cp * 2048, (cp + 1) * 2048, dtype="<i8")),
                        mask=sha_array(keep), tokens=2048, loss_mask=sha_array(np.ones(2048, dtype="<i8")))
        result.append(dict(row=index, pairs=pairs, parts=row["parts"]))
    save(TASK / "expected.json", result)
    check(work(result, config)[10]["components"]["head"] > 0, "Projection accounting")


def work(rows: list, config: dict) -> list:
    """Check the linear and visible attention work against the independent prior."""
    q = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    h, f, layers = (config[k] for k in ("hidden_size", "intermediate_size", "num_hidden_layers"))
    steps = []
    for n in range(30):
        group = rows[n * 8 : n * 8 + 8]
        tokens = sum(p["tokens"] for r in group for p in r["parts"])
        pairs = sum(r["pairs"] for r in group)
        components = dict(qkvo=6*tokens*layers*h*(2*q+2*kv), mlp=6*tokens*layers*h*f*3,
                          head=6*tokens*h*config["vocab_size"], attention=12*layers*q*pairs)
        check(sum(components.values()) == read(EXAMPLE / "prior.json")["predicted_useful_flops_by_step"][n],
              "FLOPs mismatch")
        steps.append(dict(step=n + 1, model_tokens=tokens, components=components, pairs=pairs))
    return steps


if __name__ == "__main__":
    build()

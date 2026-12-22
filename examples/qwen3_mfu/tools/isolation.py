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
"""Resolve physical NPU/chip pairs and admit only idle logical devices."""
from datetime import datetime
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from settings import TASK, check


@lru_cache(maxsize=1)
def _mapping() -> dict:
    raw = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=15)
    rows = re.findall(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.+?)\s*$", raw, re.MULTILINE)
    chips = {int(logic): ((int(npu), int(chip)), name) for npu, chip, logic, name in rows}
    check(chips and len(chips) == len(rows), "Unknown or ambiguous Chip Logic ID mapping")
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if visible is None:
        return chips
    order = [int(value) for value in visible.split(",")]
    check(len(set(order)) == len(order) and set(order) <= chips.keys(), "Invalid visible NPU list")
    return {i: chips[key] for i, key in enumerate(order)}


def inventory(devices: tuple[int, ...] = tuple(range(8))) -> dict:
    """Read health and processes on the requested runtime devices only."""
    chips = _mapping()
    check(set(devices) <= chips.keys(), f"Requested devices {devices} unavailable")
    selected = {chips[i][0]: i for i in devices}
    names = {chips[i][1] for i in devices}
    check(len(selected) == len(devices) and len(names) == 1, "Need distinct chips of one model")
    raw = subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)
    healthy = re.findall(r"\|\s*(\d+)\s+[^|\n]+\|\s*OK\s*\|", raw)
    check(all(str(npu) in healthy for npu, _ in selected), "Unhealthy or unknown NPU")
    check("Process id" in raw, "Cannot inspect NPU processes")
    jobs = []
    for line in raw.split("Process id", 1)[1].splitlines():
        if not re.match(r"^\s*\|\s*\d", line):
            continue
        match = re.match(r"^\s*\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|", line)
        check(match is not None, "Unsupported npu-smi process table")
        npu, chip, pid = map(int, match.groups())
        if (npu, chip) in selected:
            jobs.append(dict(npu=selected[npu, chip], pid=pid))
    return dict(time=datetime.now().astimezone().isoformat(), devices=devices, model=names.pop(), jobs=jobs)


def record(log: Path, data: dict) -> None:
    """Append one occupancy snapshot."""
    with log.open("a") as stream:
        print(json.dumps(data), file=stream)


def wait_free(log: Path, limit: float = 0) -> None:
    """Wait for a clean measurement window without disturbing other users."""
    end = time.monotonic() + limit
    while True:
        data = inventory()
        record(log, data)
        if not data["jobs"]:
            return
        remaining = end - time.monotonic()
        check(remaining > 0, "Exclusive devices unavailable")
        time.sleep(min(15, remaining))


if __name__ == "__main__":
    if sys.argv[1] == "model":
        print(inventory()["model"])
    else:
        wait_free(TASK / "wait.jsonl", float(sys.argv[1]))

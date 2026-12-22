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
"""Five-stage MFU Riser adapter. All trainer processes stay in the controller's process group."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from isolation import inventory, record, wait_free
from settings import EXAMPLE, TASK, REPO, RECIPE, FIRST, check, read, save, sha
from verify import verify, read_steps, inspect_trajectory

DIR = Path(os.environ["RISER_TRIAL_DIR"])
CTX = read(DIR / "context.json")
TOKEN = CTX["trial_token"]
STAGE = sys.argv[1]


def job_pid(pid: int) -> bool:
    """Check a process belongs to this controller before any cleanup signal."""
    try:
        env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\x00")
        return (f"RISER_TRIAL_TOKEN={TOKEN}".encode() in env and
                f"RISER_TRIAL_DIR={DIR}".encode() in env and
                any(v.startswith(b"Q3_PHASE=") for v in env))
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return False


def cleanup() -> None:
    """Release only workers with matching PID receipts and trial identity."""
    pids = set()
    for path in DIR.glob("*/pid*.json"):
        metadata = read(path)
        if metadata["token"] == TOKEN:
            pids.add(metadata["pid"])
    for attempt in range(8):
        owned = [p for p in pids if job_pid(p)]
        if not owned:
            break
        for pid in owned:
            try:
                os.kill(pid, signal.SIGTERM if attempt < 5 else signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(1)
    check(not any(job_pid(p) for p in pids), "Owned training workers remain")
    data = inventory()
    save(DIR / "release.json", data)
    check(not any(j["pid"] in pids or job_pid(j["pid"]) for j in data["jobs"]), "Owned devices unreleased")


def launch(phase: str, extra: list[str]) -> None:
    """Run one distributed phase and reject overlap with unrelated jobs."""
    out = DIR / phase
    out.mkdir()
    log = out / "occupancy.jsonl"
    wait_free(log, 90)
    argv = ["bash", str(RECIPE / "run.sh"), "--distributed", "--mfu-experiment",
            "--training.global_batch_size=8",
            f"--checkpoint.checkpoint_dir={DIR}/checkpoint", *extra]
    env = dict(os.environ, Q3_PHASE=phase, NPROC_PER_NODE="8", PYTHONUNBUFFERED="1")
    public = ("Q3_PHASE", "PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "CANN_VERSION", "VIRTUAL_ENV",
              "ENV_USE_TORCH_VERSION", "OMP_NUM_THREADS", "NPROC_PER_NODE", "ASCEND_HOME_PATH",
              "HCCL_DETERMINISTIC", "PYTORCH_NPU_ALLOC_CONF", "ASCEND_RT_VISIBLE_DEVICES", "HF_HUB_OFFLINE")
    save(out / "launch.json", dict(argv=argv, env={k:env.get(k) for k in public}, cwd=str(REPO),
                                   worker=str(EXAMPLE/"tools/worker.py"), trial_token=TOKEN))
    start = time.monotonic()
    print(phase, argv, flush=True)
    with (out / "stdout.log").open("w") as std, subprocess.Popen(
            argv, env=env, cwd=REPO, stdout=std, stderr=subprocess.STDOUT) as proc:
        try:
            while proc.poll() is None:
                data = inventory()
                known = {read(p)["pid"] for p in out.glob("pid*.json") if p.stat().st_size}
                other = [j for j in data["jobs"] if j["pid"] not in known and not job_pid(j["pid"])]
                record(log, dict(data, other=other))
                check(not other, f"Contention {other}")
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            proc.terminate()
            raise
        check(proc.returncode == 0, f"{phase} failed, see {out}/stdout.log")
    save(out / "duration.json", {"launch_seconds":time.monotonic()-start})
    wait_free(log, 45)


def precheck() -> None:
    """Validate the frozen recipe and run the local operator probe."""
    wait_free(DIR / "admission.jsonl", 180)
    check(sha(RECIPE/"qwen3.yaml") == CTX["config"]["recipe_sha256"], "Recipe changed")
    check(sha(TASK/"offline.yaml") == CTX["config"]["offline_sha256"], "Offline recipe changed")
    check(CTX["config"]["workload"] == read(TASK/"workload.json"), "Workload changed")
    check(inventory()["model"] == CTX["config"]["workload"]["device"], "Device model changed")
    check(os.environ.get("CANN_VERSION") == "9.2.0", "CANN version")
    argv = [sys.executable, str(EXAMPLE/"tools/probe.py")]
    save(DIR/"precheck-launch.json", dict(argv=argv, cwd=str(REPO), python=sys.executable,
         env={k:os.getenv(k) for k in ("CANN_VERSION","ASCEND_HOME_PATH","VIRTUAL_ENV","PYTHONPATH","PATH")}))
    subprocess.run(argv, check=True, cwd=REPO)
    wait_free(DIR / "admission.jsonl", 180)


def profile() -> None:
    """Profile selected ranks in a separate pass and continue from the update-15 checkpoint."""
    metrics = [read_steps(DIR/"benchmark", i) for i in range(8)]
    slow = max(range(8), key=lambda i: sum(r["time_s"] for r in metrics[i][FIRST-1:]))
    ranks = sorted({0, slow, 7 if slow == 0 else 0})
    save(DIR / "selected.json", dict(slowest=slow, profiled=ranks, window=[11,12]))
    launch("capture", ["--profiler.enable=true", "--profiler.start_step=11", "--profiler.stop_step=12",
           "--profiler.warmup_steps=1", "--profiler.memory=false", "--profiler.level=1",
           f"--profiler.rank_ids={json.dumps(ranks)}", f"--profiler.output_path={DIR}/trace",
           "--checkpoint.save_ckpt=true", "--checkpoint.save_steps=15", "--checkpoint.save_epochs=0"])
    command = [sys.executable, str(REPO/".agent/skills/mfu-riser/scripts/collect_state.py"),
               "--prof-dir",str(DIR/"trace/profile"), "--out",str(DIR/"profile"),
               "--prior",str(EXAMPLE/"prior.json"), "--capture-metadata",str(DIR/"capture/done0.json")]
    subprocess.run(command, check=True)
    launch("resume", ["--checkpoint.restore_from=LATEST"])


if STAGE == "precheck":
    precheck()
elif STAGE == "benchmark":
    launch("benchmark", [])
    inspect_trajectory(DIR, CTX)
elif STAGE == "profile":
    profile()
elif STAGE == "validate":
    verify(DIR, CTX)
elif STAGE == "cleanup":
    cleanup()
else:
    raise ValueError(STAGE)

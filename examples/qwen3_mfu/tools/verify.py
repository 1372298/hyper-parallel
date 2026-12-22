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
"""Verify all-rank trajectories, useful work, engagement, profile, determinism and DCP continuation."""
import itertools
import json
import math
from pathlib import Path
from statistics import mean

from oracle import work
from settings import TASK, MODEL, STEPS, FIRST, PEAK, check, digest, read, sha, save


def read_steps(folder: Path, rank: int) -> list[dict]:
    """Read all optimizer updates for a single rank."""
    return [json.loads(s) for s in (folder/f"steps_rank{rank}.jsonl").read_text().splitlines()]


def metric_errors(rows: list, reference: list) -> dict:
    """Compare identical windows for loss and pre-clipping gradient norm."""
    report = {}
    for name in ("loss", "grad_norm"):
        err = [abs(a[name] - b[name]) for a,b in zip(rows, reference, strict=True)]
        rel = [v / max(abs(b[name]), 1e-12) for v, b in zip(err, reference)]
        report[name] = dict(first_abs=err[0], max_abs=max(err), mae=mean(err[FIRST-1:]), mre=mean(rel[FIRST-1:]),
                            all_mae=mean(err), all_mre=mean(rel))
    return report


def inspect_trajectory(folder: Path, ctx: dict) -> tuple[list, list]:
    """Validate workload, topology, steps and all microbatch signatures."""
    expected = read(TASK / "expected.json")
    arch = read(MODEL / "config.json")
    reference = read(TASK / "resolved.json")
    statuses, data, coverage = [], [], set()
    model_name = read(folder / "benchmark/runtime0.json")["device_name"]
    for rank in range(8):
        out = folder / "benchmark"
        runtime = read(out / f"runtime{rank}.json")
        done = read(out / f"done{rank}.json")
        for r in (runtime,done):
            check((r["rank"], r["source_digest"], r["trial_token"]) == (rank,ctx["source_digest"],ctx["trial_token"]),
                  f"Stale evidence rank {rank}")
        check(runtime["device_name"] == model_name, "Heterogeneous device models")
        check(runtime["workload"] == ctx["config"]["workload"] and not runtime["profiler"], "Benchmark conditions")
        check(runtime["torch"].startswith("2.13.0") and runtime["torch_npu"].startswith("2.13.0") and
              runtime["cann"] == "9.2.0", "Environment mismatch")
        check(all(v == arch[k] for k,v in runtime["shape"].items()), "Model geometry mismatch")
        for key, actual in runtime["semantics"].items():
            check(actual == reference[key], f"Unexpected {key} change")
        dp, cp, tp = runtime["topology"]
        coverage.add((dp,cp,tp))
        rows = read_steps(out, rank)
        check([row["step"] for row in rows] == list(range(1,STEPS+1)), "Incomplete update window")
        for row in rows:
            step = row["step"]
            check(row["trial_token"] == ctx["trial_token"] and row["rank"] == rank and
                  row["source_digest"] == ctx["source_digest"], "Step binding mismatch")
            check(all(math.isfinite(row[k]) and row[k] > 0 for k in ("loss","grad_norm","time_s")), "Invalid metrics")
            check(len(row["batches"]) == 4 and row["lr"], "Microbatch or optimizer count")
            for i, batch in enumerate(row["batches"]):
                index = (step-1)*8 + i*2 + dp
                target = expected[index]["parts"][cp]
                diff = [k for k in target if target[k] != batch.get(k)]
                check(not diff, f"Input r{rank} step {step} micro {i} sample {index} mismatch {diff}")
        check(runtime["initial"] != rows[14]["parameters"], "Unchanged weights after 15 updates")
        check(runtime["initial"] == digest(read(out / f"init{rank}.json")), "Weight hash")
        statuses.append(dict(rank=rank,source_digest=runtime["source_digest"],steps_completed=len(rows)))
        data.append(rows)
    check(coverage == set(itertools.product(range(2), repeat=3)), "Incomplete TP/CP/DP coverage")
    return statuses, data


def verify(folder: Path, ctx: dict) -> None:
    """Bind benchmark, split replay, candidate and profiler evidence into one measurement."""
    statuses, data = inspect_trajectory(folder, ctx)
    checks = {}
    output = folder / "benchmark"
    trial = ctx["trial_token"]
    action = ctx["plan"]["actions"]
    shape = read(output/"runtime0.json")["shape"]
    reference = None
    if action:
        baseline_id = read(folder.parents[1]/"controller.json")["baseline"]
        reference = folder.parent / baseline_id / "benchmark"
        probe = read(folder/"probe.json")
        check(probe["trial_token"] == trial and probe["source_digest"] == ctx["source_digest"], "Probe binding")
        check(probe["parity"] and probe["fallback"], "Local candidate check failed")
        for rank in range(8):
            for rec in data[rank]:
                for key, expected in probe["required_calls"].items():
                    check(rec["calls"].get(key) == expected, f"Engagement failure {rank} {key} {rec['calls']}")
    reports = []
    device_seconds = 0
    for phase in ("benchmark", "capture", "resume"):
        phases = folder / phase
        occupied = [json.loads(line) for line in (phases/"occupancy.jsonl").read_text().splitlines()]
        known = {read(phases/f"pid{r}.json")["pid"] for r in range(8)}
        check(len(known)==8 and any(len(event["jobs"]) == 8 for event in occupied), "Missing device coverage")
        check(all(job["pid"] in known for event in occupied for job in event["jobs"]), "Contention")
        device_seconds += 8*read(phases/"duration.json")["launch_seconds"]
    for rank, rows in enumerate(data):
        baseline = read_steps(reference,rank) if reference else rows
        rt = read(output/f"runtime{rank}.json")
        if reference:
            ref = read(reference/f"runtime{rank}.json")
            check(rt["device_name"] == ref["device_name"], "Different device from baseline")
            check(rt["initial"] == ref["initial"] and rt["topology"] == ref["topology"], "Initialization mismatch")
            for a, b in zip(rows, baseline, strict=True):
                check(a["batches"] == b["batches"] and a["lr"] == b["lr"], "Input or LR mismatch")
        replay = []
        for phase,steps in (("capture",range(1,16)), ("resume",range(16,31))):
            out = folder / phase
            meta = read(out/f"runtime{rank}.json")
            check(meta["device_name"] == rt["device_name"], "Replay device mismatch")
            check(meta["initial"] == rt["initial"] and meta["workload"] == rt["workload"]
                  and meta["semantics"] == rt["semantics"] and meta["topology"] == rt["topology"]
                  and meta["profiler"] == (phase=="capture"), f"{phase} mismatch")
            check(read(out/f"done{rank}.json") == read(output/f"done{rank}.json"), "Replay incomplete")
            part = read_steps(out,rank)
            check([r["step"] for r in part]==list(steps), "Resume skipped/repeated steps")
            replay.extend(part)
        for record, other in zip(rows,replay,strict=True):
            for key in ("rank","step","trial_token","source_digest","batches","lr","loss","grad_norm","parameters","calls"):
                check(record.get(key)==other.get(key), f"Replay diverges on rank {rank} step {record['step']} {key}")
        errors = metric_errors(rows, baseline)
        reports.append(dict(rank=rank, errors=errors, initial=rt["initial"], deterministic_steps=30,
                            resumed_updates=15, max_bytes=max(r["peak"] for r in rows)))
        for name, report in errors.items():
            check(report["mae"] <= .02 or report["mre"] <= .02, f"{name} error {report}")
            if name=="loss":
                check(report["first_abs"] <= 1e-5, f"First loss differs {report}")
        if action and read(folder/"probe.json")["exact"]:
            check(all(e["max_abs"] == 0 for e in errors.values()), "Exact implementation trajectory differs")
            check(all(a.get("parameters")==b.get("parameters") for a,b in zip(rows,baseline)), "Parameter drift")
    def evidence(key, details):
        path = folder / (key+".json")
        save(path, details)
        checks[key] = dict(passed=True, evidence=path.name, sha256=sha(path))
    workload = ctx["config"]["workload"]
    binding = dict(trial_token=trial, source_digest=ctx["source_digest"])
    evidence("real_weights", dict(**binding, ranks=reports, raw="benchmark/init{rank}.json", init=workload["weights_id"]))
    evidence("all_ranks_complete", dict(**binding, runtime=statuses))
    evidence("input_equivalence", dict(**binding, parts_checked=8*30*4, reference=sha(TASK/"expected.json"),
                                       fields=list(data[0][0]["batches"][0]), exact=True))
    evidence("model_semantics", dict(**binding, workload=workload, shape=shape,
                                    objective="token weighted shifted labels, four microbatches, causal document isolation"))
    evidence("finite_loss_grad", dict(**binding, metrics=[[r["loss"],r["grad_norm"]] for r in data[0]],
                                      checked_ranks=8, checked_steps=30))
    evidence("numerical_equivalence",dict(**binding, compared_to=str(reference) if reference else "DCP split replay",
                                         ranks=reports, criteria=ctx["config"]["criteria"]))
    selection = read(folder/"selected.json")
    state = read(folder/"profile/state.json")
    check(state["valid"] and len(state["profiling"])==len(selection["profiled"]), "Trace coverage")
    if action:
        evidence("candidate_active",dict(**binding, probe=probe, calls=data[0][0]["calls"], checked_updates=240))
    times = [[r["time_s"] for r in rows] for rows in data]
    evidence("timing_boundary",dict(**binding, scope=workload["timing_scope"],seconds=times, profile=selection,
                                    occupancy_files=["benchmark","capture","resume"]))
    audits = work(read(TASK/"expected.json"),shape)[FIRST-1:]
    evidence("independent_flops",dict(**binding, steps=audits, convention=workload["flops_convention"],
             model_config_sha256=workload["model_config_sha256"], geometry=shape,
             input_oracle_sha256=sha(TASK/"expected.json")))
    samples = []
    for entry in audits:
        s = entry["step"]
        duration = max(t[s-1] for t in times)
        count = sum(entry["components"].values())
        samples.append(dict(step=s, time_s=duration, model_tokens=entry["model_tokens"], model_flops=count,
                            mfu_percent=100*count/(duration*8*PEAK*1e12)))
    allocation = dict(device_seconds=device_seconds, evidence="allocation.json")
    save(folder/"allocation.json", dict(**binding, **allocation, scope="8 x elapsed seconds for three torchrun jobs"))
    allocation["sha256"] = sha(folder/"allocation.json")
    payload = dict(schema="mfu-riser-measurement/v1", trial_token=trial, validation_level="acceptance",
                   workload=read(output/"runtime0.json")["workload"], profiler_during_benchmark=False,
                   runtime=statuses, samples=samples, checks=checks, profile_state="profile/state.json", allocation=allocation)
    save(folder/"measurement.json", payload)

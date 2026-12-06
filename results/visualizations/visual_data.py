"""Read saved reports and reproduce the small, deterministic periodic fixture."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from serving_sim.scenarios import periodic_allocator, scenario_for
from serving_sim.schema import Completion, ReplicaStateChange
from serving_sim.simulator import simulate

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
MODELS = {"small": "1.5B", "large": "7B"}
SCHEDULERS = {"fifo": "FIFO", "deadline": "Deadline-aware"}
POLICIES = ("reactive", "forecast")
STARTUP_CASES = ("observed_min", "observed_median", "observed_max")


def report(name):
    return json.loads((RESULTS / "reports" / f"{name}.json").read_text())


def periodic():
    fixture = scenario_for("periodic", 0)
    requests = {entry.request.request_id: entry.request for entry in fixture.trace}
    second = requests["second-pulse"]
    outcomes = {}
    for policy, allocator in zip(
        POLICIES, (fixture.allocator, periodic_allocator(fixture.config))
    ):
        result = simulate(fixture.trace, fixture.config, fixture.window, allocator)
        completions = {
            event.request_id: event.time_us
            for event in result.events
            if isinstance(event, Completion)
        }
        times = {
            event.state: event.time_us
            for event in result.events
            if isinstance(event, ReplicaStateChange)
            and event.model_id == second.model_id
            and event.state in {"warming", "ready"}
        }
        outcomes[policy] = {
            **times,
            "completion": completions[second.request_id],
            "missed": sum(
                completions.get(key, float("inf")) > request.deadline_us
                for key, request in requests.items()
            ),
        }
    return second, outcomes


def timing_errors():
    timing = report("timing-batch")
    errors = {}
    for name, key in (
        ("Linear", "linear_baseline_holdout_groups"),
        ("Batch-aware", "holdout_groups"),
    ):
        values = defaultdict(list)
        for row in timing[key]:
            values[row["model"], row["offered_concurrency"]].append(
                abs(row["relative_error"]) * 100
            )
        errors[name] = {group: median(data) for group, data in values.items()}
    return errors


def serial_swaps():
    swaps = {}
    for run in ("serial", "serial-repeat"):
        path = RESULTS / "runs" / run / "measurements.jsonl"
        rows = (json.loads(line) for line in path.read_text().splitlines())
        swaps[run] = {
            (row["previous_model"], row["model"]): row["swap_to_ready_s"]
            for row in rows
            if row["event"] == "ready" and row["swap_to_ready_s"] is not None
        }
    return swaps

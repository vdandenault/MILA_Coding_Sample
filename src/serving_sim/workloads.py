from collections.abc import Iterable
from random import Random
from typing import Literal

from serving_sim.schema import ReplayRequest, Request, RunWindow

Pattern = Literal["steady", "staggered", "overlapping", "drop"]
WORKLOAD_WINDOW = RunWindow(arrival_cutoff_us=60_000_000, drain_us=5_000_000)


def synthetic_trace(pattern: Pattern, seed: int) -> tuple[ReplayRequest, ...]:
    """Generate an offline two-model trace with seeded arrival times and token lengths."""
    burst_windows = {
        "steady": (None, None),
        "staggered": ((10, 20), (30, 40)),
        "overlapping": ((10, 30), (20, 40)),
        "drop": ((0, 20), (0, 20)),
    }
    model_windows = burst_windows[pattern]
    rng = Random(seed)
    trace = []
    for second in range(WORKLOAD_WINDOW.arrival_cutoff_us // 1_000_000):
        for model_id, burst in zip(("small", "large"), model_windows):
            count = 8 if burst and burst[0] <= second < burst[1] else 2
            for index in range(count):
                arrival_us = second * 1_000_000 + rng.randrange(1_000_000)
                trace.append(ReplayRequest(
                    request=Request(
                        request_id=f"{model_id}-{second}-{index}",
                        model_id=model_id,
                        arrival_us=arrival_us,
                        prompt_tokens=rng.randint(32, 512),
                        deadline_us=arrival_us + 2_000_000,
                    ),
                    output_tokens=rng.randint(8, 96),
                ))
    return tuple(sorted(trace, key=lambda row: (row.request.arrival_us, row.request.request_id)))


def policy_requests(trace: Iterable[ReplayRequest]) -> Iterable[Request]:
    """Project replay records to their public fields in arrival order."""
    return (row.request for row in trace)

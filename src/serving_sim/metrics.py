import math
from collections.abc import Iterable
from dataclasses import dataclass

from serving_sim.schema import (
    Completion,
    Event,
    FirstToken,
    Rejection,
    Request,
    RunWindow,
)


@dataclass(frozen=True)
class Latency:
    count: int
    p95_us: int | None
    p99_us: int | None


@dataclass(frozen=True)
class Metrics:
    arrivals: int
    on_time: int
    late: int
    rejected: int
    unfinished: int
    ttft: Latency
    end_to_end: Latency

    @property
    def deadline_miss_rate(self) -> float | None:
        if self.arrivals:
            return (self.late + self.rejected + self.unfinished) / self.arrivals
        return None


def _latency(samples: list[int]) -> Latency:
    if not samples:
        return Latency(0, None, None)
    samples.sort()
    count = len(samples)
    return Latency(
        count=count,
        p95_us=samples[math.ceil(0.95 * count) - 1],
        p99_us=samples[math.ceil(0.99 * count) - 1],
    )


def summarize(
    requests: Iterable[Request], events: Iterable[Event], window: RunWindow
) -> tuple[Metrics, dict[str, Metrics]]:
    """Return overall and per-model metrics for the same arrivals and run end."""
    arrivals: dict[str, Request] = {}
    for request in requests:
        if request.arrival_us >= window.arrival_cutoff_us:
            continue
        if request.request_id in arrivals:
            raise ValueError(f"duplicate request ID: {request.request_id}")
        arrivals[request.request_id] = request

    first_tokens: dict[str, int] = {}
    terminal_events: dict[str, Completion | Rejection] = {}
    for event in events:
        if event.time_us > window.end_us or not isinstance(event, (FirstToken, Completion, Rejection)):
            continue
        request = arrivals.get(event.request_id)
        if request is None:
            continue
        if event.time_us < request.arrival_us:
            raise ValueError(f"event precedes arrival: {event.request_id}")
        if isinstance(event, FirstToken):
            if event.request_id in first_tokens:
                raise ValueError(f"duplicate first token: {event.request_id}")
            first_tokens[event.request_id] = event.time_us
        else:
            if event.request_id in terminal_events:
                raise ValueError(f"duplicate terminal event: {event.request_id}")
            terminal_events[event.request_id] = event

    def summarize_group(group: Iterable[Request]) -> Metrics:
        on_time = late = rejected = unfinished = 0
        ttft, end_to_end = [], []
        for request in group:
            first = first_tokens.get(request.request_id)
            terminal = terminal_events.get(request.request_id)
            if first is not None:
                if isinstance(terminal, Rejection) or (terminal is not None and first > terminal.time_us):
                    raise ValueError(f"first token inconsistent with outcome: {request.request_id}")
                ttft.append(first - request.arrival_us)
            if isinstance(terminal, Completion):
                end_to_end.append(terminal.time_us - request.arrival_us)
                if terminal.time_us <= request.deadline_us:
                    on_time += 1
                else:
                    late += 1
            elif isinstance(terminal, Rejection):
                rejected += 1
            else:
                unfinished += 1
        return Metrics(
            arrivals=on_time + late + rejected + unfinished,
            on_time=on_time,
            late=late,
            rejected=rejected,
            unfinished=unfinished,
            ttft=_latency(ttft),
            end_to_end=_latency(end_to_end),
        )

    models: dict[str, list[Request]] = {}
    for request in arrivals.values():
        models.setdefault(request.model_id, []).append(request)
    return summarize_group(arrivals.values()), {
        model_id: summarize_group(group) for model_id, group in models.items()
    }

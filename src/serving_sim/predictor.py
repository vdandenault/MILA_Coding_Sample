from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import accumulate
from math import ceil

from serving_sim.schema import ReplayRequest, Request

PROMPT_BOUNDARIES = (64, 256, 1024, 4096, 16384)


@dataclass(frozen=True)
class RemainingLengths:
    totals: tuple[int, ...]
    sums: tuple[int, ...]
    start: int
    generated: int

    @property
    def mean(self) -> float:
        return (self.sums[-1] - self.sums[self.start]) / (len(self.totals) - self.start) - self.generated

    def quantile(self, probability: float) -> int:
        """Return the nearest-rank remaining length."""
        rank = max(1, ceil(probability * (len(self.totals) - self.start)))
        return self.totals[self.start + rank - 1] - self.generated

    def exceeds(self, tokens: int) -> float:
        """Return the probability that more than this many tokens remain."""
        end = bisect_right(self.totals, tokens + self.generated, lo=self.start)
        return (len(self.totals) - end) / (len(self.totals) - self.start)


@dataclass(frozen=True)
class _LengthSamples:
    totals: tuple[int, ...]
    sums: tuple[int, ...]

    @classmethod
    def build(cls, values: Iterable[int]) -> "_LengthSamples":
        totals = tuple(sorted(values))
        return cls(totals, tuple(accumulate(totals, initial=0)))

    def remaining(self, generated: int, minimum: int) -> RemainingLengths | None:
        start = bisect_right(self.totals, generated) if generated else 0
        if len(self.totals) - start < minimum:
            return None
        return RemainingLengths(self.totals, self.sums, start, generated)


@dataclass(frozen=True)
class LengthPredictor:
    by_bucket: dict[tuple[str, int], _LengthSamples]
    by_model: dict[str, _LengthSamples]
    pooled: _LengthSamples
    prompt_boundaries: tuple[int, ...]
    min_bucket_samples: int

    @classmethod
    def fit(
        cls, records: Iterable[ReplayRequest],
        prompt_boundaries: tuple[int, ...] = PROMPT_BOUNDARIES, min_bucket_samples: int = 8,
    ) -> "LengthPredictor":
        """Fit empirical length distributions using completed training requests."""
        if tuple(sorted(set(prompt_boundaries))) != prompt_boundaries or any(
            boundary <= 0 for boundary in prompt_boundaries
        ) or min_bucket_samples <= 0:
            raise ValueError("predictor needs increasing positive boundaries and a positive sample minimum")
        buckets: dict[tuple[str, int], list[int]] = defaultdict(list)
        models: dict[str, list[int]] = defaultdict(list)
        pooled = []
        for record in records:
            request = record.request
            bucket = bisect_right(prompt_boundaries, request.prompt_tokens)
            buckets[request.model_id, bucket].append(record.output_tokens)
            models[request.model_id].append(record.output_tokens)
            pooled.append(record.output_tokens)
        if not pooled:
            raise ValueError("length prediction needs at least one training request")
        return cls(
            {key: _LengthSamples.build(values) for key, values in buckets.items()},
            {key: _LengthSamples.build(values) for key, values in models.items()},
            _LengthSamples.build(pooled),
            prompt_boundaries,
            min_bucket_samples,
        )

    def predict(self, request: Request, generated: int, conditional: bool = True) -> RemainingLengths:
        """Condition on an unfinished request having emitted its current prefix."""
        model = self.by_model.get(request.model_id, self.pooled)
        if not conditional:
            return RemainingLengths(model.totals, model.sums, start=0, generated=0)
        bucket = bisect_right(self.prompt_boundaries, request.prompt_tokens)
        samples = self.by_bucket.get((request.model_id, bucket))
        if samples is not None:
            estimate = samples.remaining(generated, minimum=self.min_bucket_samples)
            if estimate is not None:
                return estimate
        for group in (model, self.pooled):
            estimate = group.remaining(generated, minimum=1)
            if estimate is not None:
                return estimate
        return RemainingLengths((1,), (0, 1), start=0, generated=0)


def calibration(
    predictor: LengthPredictor, records: Iterable[ReplayRequest], conditional: bool = True,
    prefixes: tuple[int, ...] = (0, 16, 64, 256),
) -> list[dict]:
    """Measure held-out quantile coverage at several visible prefix lengths."""
    groups: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0, 0])
    for record in records:
        request = record.request
        for prefix in prefixes:
            if prefix and record.output_tokens <= prefix:
                continue
            actual = record.output_tokens - prefix
            estimate = predictor.predict(request, prefix, conditional)
            counts = groups[request.model_id, prefix]
            counts[0] += 1
            counts[1] += actual <= estimate.quantile(0.5)
            counts[2] += actual <= estimate.quantile(0.9)
    return [
        {"model_id": model, "generated_tokens": prefix, "samples": count,
         "p50_coverage": p50 / count, "p90_coverage": p90 / count}
        for (model, prefix), (count, p50, p90) in sorted(groups.items())
    ]

from dataclasses import dataclass
from typing import Protocol

from serving_sim.predictor import LengthPredictor, RemainingLengths
from serving_sim.schema import Request


@dataclass(frozen=True)
class Progress:
    request: Request
    prefilled: int = 0
    generated: int = 0

    @property
    def prompt_left(self) -> int:
        return self.request.prompt_tokens - self.prefilled


@dataclass(frozen=True)
class BatchPlan:
    admit: str | None
    prefill: tuple[str, int] | None
    decode: tuple[str, ...]


@dataclass(frozen=True)
class BatchObservation:
    now_us: int
    active: tuple[Progress, ...]
    waiting: tuple[Request, ...]
    kv_free_tokens: int
    output_reserve_tokens: int
    chunk_tokens: int
    prefill_us_per_token: int
    decode_us_per_token: int
    decode_us_per_extra_token: int | None = None

    def fits(self, request: Request) -> bool:
        """Check the reservation independently of realized output length."""
        return request.prompt_tokens + self.output_reserve_tokens <= self.kv_free_tokens

    def duration(self, plan: BatchPlan) -> int:
        """Compute the deterministic duration used by all schedulers."""
        chunk = plan.prefill[1] if plan.prefill is not None else 0
        decode_count = len(plan.decode)
        decode_us = decode_count * self.decode_us_per_token
        if decode_count and self.decode_us_per_extra_token is not None:
            decode_us = self.decode_us_per_token + (decode_count - 1) * self.decode_us_per_extra_token
        return chunk * self.prefill_us_per_token + decode_us


@dataclass(frozen=True)
class BatchScore:
    plan: BatchPlan
    duration_us: int
    max_miss_probability: float
    violation: float


@dataclass(frozen=True)
class BatchChoice:
    plan: BatchPlan
    scores: tuple[BatchScore, ...] = ()
    enforced_progress: str | None = None


class Scheduler(Protocol):
    def choose(self, observation: BatchObservation) -> BatchChoice:
        """Select the next batch from public request and replica state."""


@dataclass(frozen=True)
class FixedChunkScheduler:
    earliest_deadline_first: bool = False

    def choose(self, observation: BatchObservation) -> BatchChoice:
        """Pick a queue head and advance every request ready to decode."""
        prefill = next((item for item in observation.active if item.prompt_left), None)
        admit = None
        decode = tuple(item.request.request_id for item in observation.active if not item.prompt_left)
        if prefill is None and observation.waiting:
            head = observation.waiting[0]
            if self.earliest_deadline_first:
                head = min(observation.waiting, key=lambda request: request.deadline_us)
            if observation.fits(head):
                admit = head.request_id
                if head.prompt_tokens:
                    prefill = Progress(head)
                else:
                    decode += (admit,)
        step = None if prefill is None else (
            prefill.request.request_id, min(prefill.prompt_left, observation.chunk_tokens)
        )
        return BatchChoice(BatchPlan(admit, step, decode))


@dataclass(frozen=True)
class DeadlineScheduler:
    predictor: LengthPredictor
    risk_budget: float = 0.1
    max_wait_us: int = 1_000_000
    conditional: bool = True
    explain: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.risk_budget <= 1 or self.max_wait_us <= 0:
            raise ValueError("risk budget must be in [0, 1] and maximum wait must be positive")

    def choose(self, observation: BatchObservation) -> BatchChoice:
        """Compare bounded batch candidates using chance constraints and age."""
        ongoing = next((item for item in observation.active if item.prompt_left), None)
        waiting = tuple(Progress(request) for request in observation.waiting)
        estimates = {
            item.request.request_id: self.predictor.predict(item.request, item.generated, self.conditional)
            for item in (*observation.active, *waiting)
        }

        def slack(item: Progress) -> tuple[float, int, str]:
            request = item.request
            service = (
                item.prompt_left * observation.prefill_us_per_token
                + estimates[request.request_id].mean * observation.decode_us_per_token
            )
            return (request.deadline_us - observation.now_us - service, request.arrival_us, request.request_id)

        admissible = [item for item in waiting if ongoing is None and observation.fits(item.request)]
        shortlist = sorted(admissible, key=slack)[:3]
        oldest = min(
            (*observation.active, *admissible),
            key=lambda item: item.request.arrival_us,
            default=None,
        )
        forced = None
        if oldest is not None and observation.now_us - oldest.request.arrival_us >= self.max_wait_us:
            forced = oldest.request.request_id
            if oldest in admissible and oldest not in shortlist:
                shortlist.append(oldest)

        affected = {
            item.request.request_id: item
            for item in (*observation.active, *sorted(waiting, key=slack)[:3], *shortlist)
        }
        decoders = sorted((item for item in observation.active if not item.prompt_left), key=slack)
        decoders.sort(key=lambda item: item.request.request_id != forced)
        decode_ids = tuple(item.request.request_id for item in decoders)
        sizes = {min(size, len(decode_ids)) for size in (0, 1, 4, len(decode_ids))}
        subsets = [decode_ids[:size] for size in sorted(sizes)]
        plans = []
        for item in (None, *(shortlist if ongoing is None else (ongoing,))):
            admit = item.request.request_id if item is not None and item is not ongoing else None
            chunks = (0,)
            if item is not None and item.prompt_left:
                chunks = tuple(sorted({
                    min(item.prompt_left, max(1, observation.chunk_tokens // divisor))
                    for divisor in (1, 2, 4)
                }))
            for chunk in chunks:
                prefill = (item.request.request_id, chunk) if item is not None and chunk else None
                for subset in subsets:
                    decode = (*subset, admit) if admit is not None and not chunk else subset
                    if not prefill and not decode:
                        continue
                    if forced is not None and forced not in decode and (
                        prefill is None or prefill[0] != forced
                    ):
                        continue
                    plans.append(BatchPlan(admit, prefill, decode))

        if not plans:
            return BatchChoice(BatchPlan(None, None, ()))
        scores = tuple(self._score(observation, plan, affected, estimates) for plan in plans)
        best = min(scores, key=self._rank)
        return BatchChoice(best.plan, scores if self.explain else (), forced)

    def _score(
        self, observation: BatchObservation, plan: BatchPlan,
        affected: dict[str, Progress], estimates: dict[str, RemainingLengths],
    ) -> BatchScore:
        duration = observation.duration(plan)
        prefill_id, chunk = plan.prefill or (None, 0)
        ongoing = next((item for item in observation.active if item.prompt_left), None)
        blocked_prefill = ongoing or affected.get(plan.admit)
        admission_wait = 0
        if blocked_prefill is not None:
            admission_wait = max(0, blocked_prefill.prompt_left - chunk)
        active_ids = {item.request.request_id for item in observation.active}
        risks = []
        for request_id, item in affected.items():
            prompt_left = item.prompt_left - (chunk if request_id == prefill_id else 0)
            if request_id != plan.admit and request_id not in active_ids:
                prompt_left += admission_wait
            slack = item.request.deadline_us - observation.now_us - duration
            decode_budget = (
                (slack - prompt_left * observation.prefill_us_per_token)
                // observation.decode_us_per_token
            )
            risk = 1.0 if decode_budget < 0 else estimates[request_id].exceeds(
                decode_budget + (request_id in plan.decode)
            )
            risks.append(risk)
        violation = sum(max(risk - self.risk_budget, 0) for risk in risks)
        return BatchScore(plan, duration, max(risks), violation)

    @staticmethod
    def _rank(score: BatchScore) -> tuple[float, int, int, float]:
        chunk = score.plan.prefill[1] if score.plan.prefill is not None else 0
        return score.violation, -len(score.plan.decode), -chunk, score.max_miss_probability

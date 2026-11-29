# Implementation plan

The first milestone is a reproducible CPU-only run that shows how a cold start causes deadline misses. Add one control decision at a time, then use live GPU measurements to test whether the simulation captures the trade-offs that matter. Hardware and model choices are in the [README](README.md#hardware-models-and-live-experiments).

## 1. Define the experiment contract

- Define a request record with ID, model ID, arrival time, prompt length, and deadline. Keep the realized output length in private simulator state. Define a shared event schema for request arrivals, first tokens, completions, batch steps, and replica state changes.
- Generate seeded traces with steady demand, staggered and overlapping bursts, and demand drops. Include hand-checkable cases with one GPU and two models. Keep raw public traces and replay adapters separate so the tiny scenarios run entirely offline.
- Define deadline miss rate over all arrivals, counting late, rejected, and unfinished requests as misses. Record TTFT from arrival to first token and report how many requests contribute to each latency percentile. Use the same arrival cutoff and bounded drain window across policies.

**Done when** a tiny trace, its expected outcomes, and the metrics can be checked by hand.

## 2. Build the CPU simulator and baseline

- Implement a discrete-event loop for arrivals, batch completions, controller ticks, and replica readiness. Begin with one model and one ready GPU, deterministic batch times, FIFO admission, and fixed-size prefill chunks. Track prefill progress, decode progress, and KV-cache allocation and release.
- Add a second model, per-model queues, and free, warming, ready, and draining GPU states. Enforce the GPU cap and minimum replica lifetime. Keep lifecycle rules and action validation in the simulator so both allocation controllers face the same constraints.
- Add the reactive backlog-threshold allocator. Run a case in which one GPU serves two models and a switch must wait for both the old replica to drain and the new replica to load. Add a two-GPU case in which a model temporarily uses both GPUs.

**Done when** the baseline produces deterministic request and replica logs. Tests cover compatible routing, cold-start delay, drain behavior, and GPU and KV-cache limits.

## 3. Improve scheduling with placement fixed

- Start with earliest-deadline-first as a diagnostic baseline. Train a simple remaining-length distribution by model and prompt-length bucket. Condition it on how many tokens the request has already emitted. Check predictive calibration on validation windows.
- Use the estimated time remaining and deadline slack to rank requests. Enumerate a small set of chunk sizes and batch candidates. Filter by KV-cache capacity and estimate deadline risk for affected requests from the remaining-length distribution. If every feasible batch exceeds the risk budget, choose the one with the smallest predicted violation. Check that long requests are not routinely starved.
- Compare against FIFO and fixed chunking on the same arrivals with fixed replica placement. Hold the length distribution constant in an ablation to measure how much the predictor contributes.

**Done when** fixed-placement results show where deadline-aware batching helps or hurts, and logs explain the batches chosen in a small trace.

## 4. Add forecast-based replica allocation

- Start with a recent-rate forecast per model, then evaluate a seasonal forecast for periodic bursts. Fit a simple queue and service model from training rollouts for each scheduler. Use it to estimate deadline misses under different allocations.
- With two models and a small GPU pool, enumerate a bounded set of candidate start, keep, and retire plans. Carry pending warmups and drains across planning steps. Set the planning horizon to cover startup delays and score plans by predicted per-model deadline violations and loading GPU-seconds. Apply only the first action, then replan.
- Tune thresholds, forecasts, and planning settings on validation windows. Run the two schedulers crossed with both allocators on held-out workloads. Save paired outcomes and the time spent loading models.

**Done when** all four pairings run from the same experiment configuration and trace, with each policy's decisions and resulting state available for inspection.

## 5. Calibrate on one GPU

- Serve the 1.5B model in vLLM, then repeat with the 7B model. Pin software and model revisions, begin with one request at a time, and increase context length and concurrency within the memory budget.
- Measure prefill, decode, peak memory, and time from worker launch to readiness with local weights. Repeat startups and swaps, logging whether the process, filesystem cache, and compilation artifacts were warm. Time network download separately from replica readiness.
- Feed measured timings or profiles into the simulator. Check single-model replay and a sequential two-model swap on workloads outside the calibration set. Report timing error by batch size and token lengths and repeat key simulations across plausible startup durations.

**Done when** both models can serve and swap on one GPU and measured startup and service profiles can be reproduced from a saved benchmark configuration.

## 6. Run live two-GPU experiments

- Start on one Linux host. Use a dispatcher and replica supervisor that expose the same observation fields and lifecycle decisions as the simulator. Drain a replica before reusing its GPU, and route new requests only after readiness.
- Compare reactive and forecast-based allocation with the same engine scheduler first. For live batching, wire deadline and length features into an instrumented vLLM scheduler class. Verify the chosen prefill and decode actions in engine logs before claiming a live scheduling comparison. [vLLM scheduler configuration](https://docs.vllm.ai/en/latest/configuration/engine_args/)
- Replay identical timestamped synthetic workloads across policies. Log actual token counts, request latencies, replica states, GPU residency, and available energy telemetry. Repeat runs and compare live results with simulation at the same offered load. Once single-host replay is repeatable, use Kubernetes to measure any additional scheduling and pod startup delay.

**Done when** a saved configuration reproduces the live allocator comparison, with measurements of deadline misses, cold starts, and GPU use. Include a live batching comparison when the engine follows the intended policy and logs confirm its decisions.

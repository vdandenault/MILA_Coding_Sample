# Deadline-Aware Scheduling and Replica Allocation for Multi-Model LLM Serving

**IFT6162 project proposal · Mila application coding sample**

Can better batching free enough capacity to avoid model swaps, and when does preloading a model still pay off? This project will build a trace-driven simulator for multiple language models sharing a limited GPU pool. It will evaluate how the choice of models to keep ready interacts with the choice of requests to serve at each GPU iteration. The initial experiments will use two generative models and a small GPU pool.

## System model

The simulator models a Kubernetes inference service with **N GPUs and M models**. Each replica serves one model and occupies one GPU. Replica counts vary by model, and warming, ready, and draining replicas all count toward the pool limit. Each request carries a model ID, an arrival time, a prompt length, and a completion deadline. Requests wait in per-model queues and can be dispatched only to a compatible ready replica. Once admitted, a request stays on that replica and retains its KV cache until completion.

Starting a replica reserves a GPU during model loading. When the pool is full, switching a GPU from model A to model B first requires retiring A's replica. It stops admitting requests, finishes its active work, and releases the GPU. Model B can serve only after its cold start. When a burst is expected, preloading B can prevent its deadline misses while reducing the capacity available to A. Periodic replica decisions follow the Kubernetes autoscaling control pattern. [Kubernetes Horizontal Pod Autoscaling](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)

| Decision loop | Observations | Actions |
| --- | --- | --- |
| Replica allocation at fixed control intervals | Per-model backlogs, deadline slack, recent arrivals and completions, and replica states and elapsed startup times | Keep, start, retire, or switch replicas within the GPU cap and minimum run times. |
| Request scheduling at GPU batch boundaries | Compatible waiting requests, deadlines, prompt lengths, prefill and decode progress, and KV-cache occupancy | Dispatch and prioritize requests, select decode work, and size prefill chunks within each replica's KV-cache budget. |

## Control policies

The system is a **stochastic optimal control problem**. Arrivals and output lengths are uncertain, and decisions change future queues, GPU availability, and memory occupancy. Replica allocation plans over several control intervals. Request scheduling uses a queueing Markov decision process with beliefs about remaining output lengths. Both controllers use learned predictions to choose actions. A reinforcement learning variant could train a policy directly from the outcomes of simulated decisions.

**Replica allocation.** Compare a reactive per-model backlog threshold policy with forecast-based model predictive control (MPC). The reactive policy uses backlog to nominate additions and removals under the shared cap. MPC forecasts per-model demand and estimates service rates and deadline risk from training rollouts for each scheduler. It evaluates feasible replica plans over a horizon long enough to account for cold starts, applies the first action, and replans at the next interval. It minimizes GPU time spent loading models subject to per-model deadline miss targets. If every plan is predicted to violate those targets, it chooses the plan with the smallest predicted violation. [KIS-S, Zhang et al. (2025)](https://arxiv.org/abs/2507.07932)

**Request scheduling.** Compare first-come, first-served (FCFS) dispatch with fixed-size prefill chunks against deadline-aware batching. The learned scheduler estimates a distribution of remaining generation length from the model ID, prompt length, and tokens generated so far. It updates that estimate as generation progresses, then uses it to prioritize requests by deadline slack and form batches under a chance constraint on missing latency targets. Both policies obey the same KV-cache limits. [Sarathi-Serve, Agrawal et al. (2024)](https://arxiv.org/abs/2403.02310) · [Efficient LLM Scheduling by Learning to Rank, Fu et al. (2024)](https://arxiv.org/abs/2408.15792)

## Simulator and workloads

- Use Vidur's GPU iteration timing model for batches and add replica lifecycle events to the same simulation clock. Use available profiling data to check batch timings, and measure or sweep cold-start durations. Estimate energy using power assumptions for warming, serving, and idle GPUs. [Vidur](https://github.com/microsoft/vidur)
- Use Azure LLM inference traces for arrival times and token lengths, splitting them chronologically for training, validation, and testing. Use BurstGPT for a held-out workload. Generate additional per-model traffic patterns using periodic bursts and Azure Functions invocation counts paired with LLM token lengths. Document how requests and deadline targets are assigned to the simulated models. [Azure LLM Inference Traces](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md) · [BurstGPT](https://github.com/hpmll/burstgpt) · [Azure Functions Trace](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md)

## Evaluation

1. **Isolate both decisions.** Compare the two schedulers with a fixed per-model placement and the two allocation policies with FCFS scheduling. Then run all four pairings on steady traffic, predictable bursts, and bursts that overlap across models.
2. **Compare full trajectories.** Replay the same arrivals, deadlines, realized output lengths, hardware profiles, and initial placement for each run. Treat arrivals and output lengths as exogenous. The simulator uses realized lengths to end generation. Policies see only observations available at decision time and use their own resulting queue and replica history. Use a shared arrival cutoff and account for work and resource use during drain.
3. **Measure deadlines and resource use.** The primary metric is the deadline miss rate, overall and per model. Count rejected and unfinished requests as misses. Report on-time completions, model switches, GPU-seconds spent loading, and p95 and p99 time to first token and end-to-end latency. Report modeled energy and on-time completions per joule. If the scenario allows GPUs to be released and billed on demand, also report allocated GPU-seconds and estimated serving cost.
4. **Make results reproducible.** Save configurations, seeds, trace windows, and request, batch, and replica events. Test GPU accounting through drain and reload, model-compatible routing, KV-cache release, deadline accounting, and the information visible to each controller.

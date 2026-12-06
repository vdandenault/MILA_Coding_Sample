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

## Data

From the repository root, install the package in a Python 3.10 or later virtual environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Use `serving-sim replay` to export Azure replay windows.

### Download Azure LLM Inference Trace 2024

Azure released two CSVs, about 1.83 GB total. Each row gives a UTC arrival timestamp and the numbers of context and generated tokens. The traces are available under CC BY. Cite Stojkovic et al., *DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency* (HPCA 2025). [Dataset documentation and license](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md) · [DynamoLLM paper](https://arxiv.org/abs/2408.00741)

```sh
mkdir -p data/raw/azure-llm-2024 data/replay
base_url=https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024
for workload in code conv; do
    file="AzureLLMInferenceTrace_${workload}_1week.csv"
    target="data/raw/azure-llm-2024/$file"
    curl --fail --location --retry 3 --continue-at - \
        --output "$target.part" "$base_url/$file" && mv "$target.part" "$target"
done
```

| Trace | Requests |
| --- | ---: |
| Code | 16,803,695 |
| Conversation | 27,303,999 |

The `data/` directory holds local inputs and scratch runs. Portable experiment results are checked in under [`results/`](results/step-05/README.md).

### Build a replay

```sh
mkdir -p data/replay
serving-sim replay code --model-id small --deadline-budget-us 2000000 \
    --duration-us 10000000 > data/replay/azure-code-10s.jsonl
serving-sim replay conversation --model-id large --deadline-budget-us 2000000 \
    --duration-us 10000000 > data/replay/azure-conversation-10s.jsonl
```

These examples assign the code and conversation streams to `small` and `large` respectively, with a two-second completion budget for both. Model IDs and budgets are experiment inputs. Each command extracts a half-open window relative to the first timestamp of its source file, optionally advanced by `--start-us`. Arrival times are rebased to the start of that window and request IDs retain their source row numbers. The examples use independent clocks. For chronological splits within a source, use disjoint start offsets and durations.

Each JSONL record contains a public `request` and its realized `output_tokens` for the simulator. Pass only the public request to policies. Arrival times, deadlines, and event times are integer microseconds on the replay clock.

### Check the contract offline

```sh
python -m unittest discover -s tests -v
```

`serving_sim.workloads.synthetic_trace` takes a seed and one of `steady`, `staggered`, `overlapping`, or `drop`. Each generated trace has a 60-second arrival window and a five-second drain.

The hand-written check starts with the small model on a single GPU. It drains through time 4, and the large model warms from 4 to 8. Arrivals before time 12 count, and events through time 15 count.

| Request | Arrival | Deadline | First token | Completion | Outcome |
| --- | ---: | ---: | ---: | ---: | --- |
| a | 0 | 4 | 4 | 4 | On time |
| b | 1 | 8 | 10 | 12 | Late |
| c | 2 | 11 | | | Rejected at 2 |
| d | 10 | 15 | 14 | 16 | Unfinished at run end |
| e | 12 | 17 | | | Outside arrival window |

The expected miss rate is 3/4 overall, 0/1 for the small model, and 3/3 for the large model. Time to first token uses three samples (4, 9, 4 μs), including the unfinished request. End-to-end latency uses two samples (4, 11 μs). Nearest-rank p95 and p99 are 9 μs for time to first token and 11 μs for end-to-end latency.

## Run the CPU simulator

With the package installed, run any of these offline scenarios.

```sh
serving-sim run single
serving-sim run swap
serving-sim run swap --zero-startup
serving-sim run scale
serving-sim run overlapping --seed 7
```

Each run writes one JSON document to stdout with the configuration, request and replica events, deadline and latency metrics, and peak reserved KV tokens per GPU. The seeded scenarios are `steady`, `staggered`, `overlapping`, and `drop`.

In `single`, the first token is emitted at 5 μs and the request completes at its 7 μs deadline. In `swap`, the small model drains until 7 μs. The large model warms from 7 to 11 μs and finishes its request at 15 μs, missing its 12 μs deadline. With zero startup time, the same request finishes at 11 μs. In `scale`, a burst triggers a second replica of the small model and both GPUs serve requests before one retires.

The baseline admits requests in FIFO order within each model. A batch can prefill one fixed-size chunk and decode one token for each eligible active request. It reserves KV capacity for the prompt and the configured maximum output length, releasing the reservation on completion. Batch duration is the sum of the configured per-token costs for the work in the batch. These timing profiles are illustrative.

The reactive allocator uses waiting queue depth and counts pending starts when it decides whether to add capacity. It can transfer an eligible GPU from a model with an empty queue. The old replica finishes its admitted work before the replacement begins loading. The simulator enforces minimum ready time, GPU capacity, and model-compatible routing.

### Compare schedulers with fixed placement

```sh
serving-sim run scheduling --scheduler fifo
serving-sim run scheduling --scheduler edf
serving-sim run scheduling --scheduler deadline

mkdir -p data/replay
serving-sim compare > data/replay/scheduler-comparison.json
serving-sim compare --mixed-deadlines > data/replay/scheduler-comparison-mixed.json
```

In the tiny `scheduling` trace, the urgent request completes at 9 μs under FIFO and 5 μs under EDF and deadline-aware batching. Its deadline is 5 μs. The deadline-aware event log includes each candidate batch, its predicted miss risk, and the selected alternative. Use `--explain` to include these decisions in other `run` scenarios, and `--fixed-placement` for one ready replica per model.

`compare` fixes one replica per model and runs FIFO, EDF, and two versions of deadline-aware batching on the same held-out arrivals. EDF chooses the next admission by deadline and keeps the same fixed batching as FIFO. The uniform two-second deadline budget makes EDF and FIFO order requests identically within a model. `--mixed-deadlines` gives every fourth arrival a one-second budget.

The first 60 seconds of each Azure source are used for training, the next 20 seconds for validation, and the next 10 seconds for testing. These offsets are relative to each source's first row. Code traffic is assigned to the small model and conversation traffic to the large model. The report includes p50 and p90 prediction coverage by model and generated prefix, plus held-out deadline and latency metrics by model and realized output length.

The conditioned predictor uses the model, a prompt-length bucket, and the observed generated prefix. The `deadline-static` comparison holds the remaining-length distribution fixed per model. The scheduler compares a bounded set of KV-feasible prefill and decode choices. It estimates risk using the candidate batch duration and each request's remaining service. It minimizes total excess above the per-request risk budget when no candidate satisfies it. An age threshold gives the oldest feasible request progress. Profiles and deadline budgets are illustrative, and estimated risk uses an approximation of future contention.

### Search experiment settings

The [Azure experiment config](src/serving_sim/configs/azure.yaml) defines the chronological windows, model and GPU profiles, deadlines, predictor settings, scheduler parameters, and report buckets. The small hand-checkable scenarios keep their settings in code alongside their traces.

Run a Hydra grid search over risk budget and maximum prefill chunk size. Every trial fits on the training window and reports validation deadline miss rate. Choose settings on validation before using `compare` on the test window. [Hydra multirun](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/multi-run/)

```sh
serving-sim sweep -m scheduler.risk_budget=0.05,0.1 simulation.prefill_chunk_tokens=64,128
```

Each trial records `resolved_config.yaml`, `metrics.json`, and Hydra's configuration and overrides under `data/runs/`. Evaluate a selected trial with `serving-sim compare --config PATH/TO/resolved_config.yaml`. Run these commands from the repository root when using the default relative dataset path. [Hydra run directories](https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/)

Use MLflow to compare trials in a local run table. Each tracked trial records scheduler and predictor parameters, validation metrics, the resolved YAML, and the full metrics report. The current predictor fits in one pass, so validation metrics are logged at step zero. [MLflow Tracking](https://mlflow.org/docs/latest/tracking/)

```sh
python -m pip install -e '.[mlflow]'
export MLFLOW_DISABLE_TELEMETRY=true
serving-sim sweep -m tracking.mlflow=true scheduler.risk_budget=0.05,0.1
mlflow server --backend-store-uri sqlite:///data/runs/mlflow/tracking.db --host 127.0.0.1
```

Open `http://127.0.0.1:5000` and select `serving-sim-validation`. The database and artifacts are stored under `data/runs/mlflow/`.

TensorBoard remains available for plotting scalar metrics. [TensorBoard guide](https://www.tensorflow.org/tensorboard/get_started)

```sh
python -m pip install -e '.[tracking]'
serving-sim sweep -m tracking.tensorboard=true scheduler.risk_budget=0.05,0.1
tensorboard --logdir data/runs
```

## Compare replica allocators

The `periodic` fixture has one GPU and two models. The first large-model pulse arrives at 3 μs and the second at 23 μs. The seasonal forecaster uses the observed first pulse and a configured 20-tick period. The expected outcome is one late request with the forecast allocator and two with the reactive allocator.

```sh
mkdir -p data/replay
serving-sim run periodic --allocator reactive > data/replay/periodic-reactive.json
serving-sim run periodic --allocator forecast > data/replay/periodic-forecast.json
```

For Azure, tune on validation first. The forecast sweep varies the horizon and recent arrival window. The reactive sweep varies the backlog threshold. Add `tracking.mlflow=true` to either sweep to log trials locally.

```sh
serving-sim sweep -m allocation.tune=true allocation.name=forecast \
  allocation.horizon_ticks=10,20 allocation.lookback_ticks=3,5
serving-sim sweep -m allocation.tune=true allocation.name=reactive \
  allocation.backlog_threshold=2,3,5
```

Each sweep saves trial configs and scores under `data/runs/`. To evaluate the default settings on held-out Azure traffic, run:

```sh
serving-sim compare-allocation > data/replay/allocation-test.json
```

Choose the trial with the lowest validation `objective` in each sweep's `metrics.json`. Use lower `metrics.loading_gpu_seconds` to break ties. Pass the two selected configs before opening the test window.

```sh
serving-sim compare-allocation \
  --config path/to/forecast/resolved_config.yaml \
  --reactive-config path/to/reactive/resolved_config.yaml \
  > data/replay/allocation-test.json
```

The reactive trial supplies its backlog threshold. All four pairings share the same data, timing profiles, initial placement, and scheduler parameters. Use `--split validation` to inspect these pairings before evaluating the test window.

The planner estimates per-model deadline misses for keeping, starting, retiring, or swapping one replica and replans after each action. It carries forward pending loads and drains, using average service work from a fixed-placement training rollout for each scheduler. Future arrivals use the configured deadline budget. The queue estimate treats GPUs as independent servers and approximates batching and drain time. The report includes decision scores, replica transitions, request outcomes by ID, forecast error, and measured simulated GPU-seconds spent warming.

## Development

Set `SERVING_SIM_LOG_LEVEL` to `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` for CLI and sweep diagnostics. The default is `INFO`. Console logs go to stderr, and JSON and JSONL reports go to stdout. Hydra also saves a log in each trial directory.

Ruff is the project linter. Install the development extra and run it from the repository root.

```sh
python -m pip install -e '.[dev]'
ruff check .
```

Use absolute imports throughout the package. Put imports at the top of each Python file, grouped into standard library, third-party, and local imports. Keep file headers free of comments and module docstrings. Put documentation in function or method docstrings, with class docstrings for shared behavior.

Prefer keyword arguments at call sites when they make the call clearer. Keep parameters usable by position or by keyword unless the API requires keyword-only arguments.

## Hardware, models, and live experiments

| Stage | Planned environment | What it will measure |
| --- | --- | --- |
| CPU-only simulation | Python environment on a laptop or workstation, seeded synthetic traces, and GPU timing profiles | Policy behavior under controlled loads, deadline misses, GPU occupancy, and estimated energy |
| Single-GPU profiling | Linux host with an NVIDIA GPU and a CUDA-compatible driver for the pinned vLLM release | Model startup, prefill and decode timing, KV-cache use, and repeatable model swaps |
| Live multi-model replay | Two matching NVIDIA GPUs on one Linux host, with one GPU per replica. Add Kubernetes once the single-host benchmark is repeatable. | Deadline performance and model swaps under contention, including one model temporarily using both GPUs |

- **GPU memory and storage.** Plan for 24 GB of VRAM per GPU for short-context tests and 48 GB per GPU for more room to sweep context length and concurrency. Treat these as sizing targets and verify the actual capacity in a smoke test. At BF16, the 7B model's 7.61 billion parameters require about 15 GB for weights alone, with additional memory needed for the runtime and KV cache. Start with a 2,048-token context cap and low concurrency. Allow roughly 50 GB of free local SSD space for the two checkpoints, runtime images, and benchmark logs. [7B model specifications](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) · [vLLM GPU requirements](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)
- **Open-weight models.** Start with `Qwen/Qwen2.5-1.5B-Instruct` for smoke tests and add `Qwen/Qwen2.5-7B-Instruct` for the two-model benchmark. Both are Apache 2.0 checkpoints on Hugging Face. Pin the model and tokenizer revisions, serving runtime, dtype, context limit, and generation settings for each run. [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- **Live replay data.** Generate seeded synthetic prompts and per-model arrival schedules for steady load, staggered bursts, and overlapping bursts. Replay the same prompts, request times, deadlines, and generation settings across policies. For trace-shaped runs, use the public traces to set arrival patterns and length targets. Record realized token counts from the live engine.
- **Serving and measurement.** Use vLLM workers, a load generator that timestamps first and final tokens, and a controller that records when replicas start, become ready, and release their GPUs. Prefetch weights to local disk and measure startup from process launch to readiness. Record first-time downloads separately. Keep the engine scheduler fixed for the first live allocator comparison, then use an engine-level scheduler hook to test the batching policy. Where GPU telemetry is available, capture power or energy with NVIDIA DCGM. For Kubernetes runs, use GPU-enabled workers and request one GPU per replica. [vLLM scheduler configuration](https://docs.vllm.ai/en/latest/configuration/engine_args/) · [Kubernetes GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) · [NVIDIA DCGM Exporter](https://github.com/NVIDIA/dcgm-exporter)

See [PLAN.MD](PLAN.MD) for the implementation milestones and criteria for moving from simulation to hardware.

### Start single-GPU calibration

On a Linux host with a dedicated NVIDIA GPU, install the benchmark extra in a fresh virtual environment. Match the host driver and vLLM wheel using the [vLLM 0.11.2 GPU installation guide](https://docs.vllm.ai/en/v0.11.2/getting_started/installation/gpu/). The benchmark uses physical GPU index 0 by default. Set `--gpu` to the index shown by `nvidia-smi` if needed.

```sh
python -m pip install -e '.[benchmark]'
serving-sim-benchmark download --model small --output data/calibration/fetch-small
serving-sim-benchmark run --model small --output data/calibration/smoke-small
```

After the 1.5B smoke run, fetch the 7B weights and run both models on the same device.

```sh
serving-sim-benchmark download --model large --output data/calibration/fetch-large
serving-sim-benchmark run --output data/calibration/serial-both
```

The [default config](src/serving_sim/configs/benchmark.yaml) pins the model and tokenizer commits, BF16, and a 2,048-token context limit. It starts each model at least twice and switches in both directions without overlapping replicas. Each launch includes a warmup and a prompt/output length grid at concurrency one. To change settings, edit a copy of the YAML and pass `--config path/to/config.yaml`. To repeat a run, pass its saved `config.yaml` and use a new output directory. Set `filesystem_cache` to the observed condition for that run, such as `warm` after reading the local weights. The default records it as `unknown`. The default uses eager execution and gives each launch a fresh vLLM cache directory.

- `downloads.jsonl` records snapshot fetch durations separately. A fetch can reuse files already present in the Hugging Face cache. The benchmark resolves local snapshots before timing worker startup.
- `environment.json` records the GPU and software versions. `measurements.jsonl` records process launch to readiness, GPU release, and swap time from the start of shutdown through the next model becoming ready. Readiness includes localhost polling and model identity verification.
- Request rows contain raw token counts, client end-to-end time, and vLLM's TTFT, prefill, and decode measurements. Decode time per token uses the tokens emitted after the first token. `memory-*.jsonl` records sampled device-wide memory use, including vLLM's reserved KV cache. The sampled maximum can miss short spikes. [vLLM 0.11.2 metrics](https://docs.vllm.ai/en/v0.11.2/design/metrics/)
- `vllm-*.log` contains the server output for each launch. The run keeps completed records and logs if a later launch or request fails.

Set `concurrency: [1, 2, 4]` to add synchronized request groups to the prompt and output grid. Each group uses the same token lengths for every request. Its measurement row contains client latency per request, group completion time, and sums of the engine histogram timings. Concurrency is the number of submitted requests. Actual vLLM batches can vary between engine iterations. Set `prewarm_weights: true` to read local weight shards before every launch, outside the startup timer. The readiness rows record this read and whether the CUDA compilation cache directory already contained entries.

Collect a second run with disjoint prompt and output length pairs to validate simulator timing. The calibration command fits the serial token costs and uses concurrent groups to fit the marginal cost of each extra decoder in an iteration. The report compares both timing models against the same held-out groups and checks swap readiness. Additional startup measurements can be supplied with `--startup-run`. Pass `--azure-dir` to include the Step 4 baseline and startup sensitivity cases on the original test window. Add `--extended-azure` to replay the next 60 seconds of in-context Azure requests with the measured startup range and the original deadline budget.

```sh
python -m serving_sim.calibration \
    --sweep results/step-05/runs/sweep \
    --holdout results/step-05/runs/holdout-batch \
    --startup-run results/step-05/runs/serial \
    --startup-run results/step-05/runs/serial-repeat \
    --azure-dir data/raw/azure-llm-2024 \
    --output data/calibration/timing-report.json
```

## Evaluation

1. **Isolate both decisions.** Compare the two schedulers with a fixed per-model placement and the two allocation policies with FCFS scheduling. Then run all four pairings on steady traffic, predictable bursts, and bursts that overlap across models.
2. **Compare full trajectories.** Replay the same arrivals, deadlines, realized output lengths, hardware profiles, and initial placement for each run. Treat arrivals and output lengths as exogenous. The simulator uses realized lengths to end generation. Policies see only observations available at decision time and use their own resulting queue and replica history. Use a shared arrival cutoff and bounded drain window, and account for work and resource use during drain.
3. **Measure deadlines and resource use.** The primary metric is the deadline miss rate, overall and per model. Count rejected and unfinished requests as misses. Report on-time completions, model switches, GPU-seconds spent loading, and p95 and p99 time to first token and end-to-end latency. Report modeled energy and on-time completions per joule. If the scenario allows GPUs to be released and billed on demand, also report allocated GPU-seconds and estimated serving cost.
4. **Make results reproducible.** Save configurations, seeds, trace windows, and request, batch, and replica events. Test GPU accounting through drain and reload, model-compatible routing, KV-cache release, deadline accounting, and the information visible to each controller.

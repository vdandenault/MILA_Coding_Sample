# Next steps

## Stopping point

Step 5 is complete for the tested single-GPU configuration. Both Qwen models served and swapped in both directions, the saved config reproduced the serial measurements, and the batch-aware timing fit achieved median absolute completion-time errors below 8% through concurrency four on fresh held-out requests. The calibrated 60-second Azure replay found a tie between reactive and forecast allocation under the original two-second deadlines. Step 6 is next. The [Step 5 results index](results/step-05/README.md) lists the saved files and reproduction commands.

## Step 4 · CPU simulator baseline

Step 4 is complete for the current CPU simulator. The periodic fixture confirmed that the forecast allocator can preload a replica before a known burst. The Hydra sweeps selected a forecast horizon of 10 ticks, a lookback of 5 ticks, and a reactive backlog threshold of 2.

The 447-request held-out comparison is preserved as the `step4_baseline` case in the [allocator report](results/step-05/reports/allocator-short.json), including the resolved settings.

| Scheduler | Reactive miss rate | Forecast miss rate |
| --- | ---: | ---: |
| FIFO | 51.9% | 48.1% |
| Deadline-aware | 50.6% | 46.5% |

Forecasting reduced simulated loading from 4.4 to 0.9 GPU-seconds. Under deadline-aware scheduling, the small-model miss rate went from 56.2% to 0%, and the large-model miss rate went from 46.6% to 79.4%. Keep the per-model outcomes alongside the aggregate result.

## Step 5 · Calibrate on one GPU

### Completed · Serial benchmark

The original run and rerun each completed five launches and 90 measured requests on an NVIDIA RTX PRO 4000 Blackwell using vLLM 0.11.2, BF16, and a 2,048-token context limit. Both runs used prompt lengths of 128, 512, and 1,024 tokens and output lengths of 16 and 64 tokens at concurrency one.

| Model | Startup to readiness, original → rerun | Median prefill, original → rerun | Median decode per token, original → rerun | Sampled peak VRAM, original → rerun |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B-Instruct | 33.1–33.7 → 33.3–34.9 s | 17.41 → 17.29 ms | 13.76 → 13.32 ms | 22.00 → 22.22 GiB |
| Qwen2.5-7B-Instruct | 35.7–38.7 → 35.0–35.9 s | 71.79 → 71.31 ms | 26.32 → 26.12 ms | 21.93 → 21.93 GiB |

Swap time from shutdown to readiness was 39.68 → 36.96 s for 1.5B to 7B and 34.31 → 34.30 s for 7B to 1.5B. The first 1.5B smoke launch reached readiness in 58.6 s, and its first warmup request took about 92 s. Request medians exclude warmups. The serial runs used eager execution and a fresh vLLM cache for each launch. Filesystem cache state was recorded as unknown.

- The [saved config](results/step-05/runs/serial/config.yaml) records both model and tokenizer revisions. The [environment metadata](results/step-05/runs/serial-repeat/environment.json) records the hardware and software versions.
- The [original measurements](results/step-05/runs/serial/measurements.jsonl), [rerun measurements](results/step-05/runs/serial-repeat/measurements.jsonl), and [smoke measurements](results/step-05/runs/smoke-1p5b/measurements.jsonl) include startup, request, and GPU release records. The [1.5B download](results/step-05/runs/download-1p5b/downloads.jsonl) and [7B download](results/step-05/runs/download-7b/downloads.jsonl) were timed separately.

### Completed · Concurrency sweep and held-out timing

The benchmark measured 252 calibration requests at concurrency 1, 2, and 4 and recorded weight prewarming and CUDA cache state. The simulator fits a serial decode cost and a marginal cost for each additional decoder in an iteration. Validation used 168 fresh requests with prompt lengths of 192, 640, and 896 tokens and output lengths of 20 and 40 tokens. [Sweep config](results/step-05/runs/sweep/config.yaml) · [Sweep measurements](results/step-05/runs/sweep/measurements.jsonl) · [Held-out config](results/step-05/runs/holdout-batch/config.yaml) · [Held-out measurements](results/step-05/runs/holdout-batch/measurements.jsonl)

| Offered concurrency | 1.5B median absolute error, linear → batch-aware | 7B median absolute error, linear → batch-aware |
| --- | ---: | ---: |
| 1 | 1.8% → 1.8% | 1.6% → 1.6% |
| 2 | 82.5% → 1.3% | 83.5% → 2.3% |
| 4 | 245.4% → 7.7% | 211.8% → 5.5% |

The held-out 1.5B → 7B swap took 40.2 s live and 35.9 s in the simulator. The report includes errors by token lengths and offered concurrency, as well as simulated decode batch sizes. The validation range extends through concurrency four. [Batch timing report](results/step-05/reports/timing-batch.json)

### Completed · Calibrated allocator comparison

The original 447-request Azure test plus drain lasted 15 seconds, which ended before the measured model startups could finish. The next 60-second Azure window admitted 1,661 requests within the calibrated 2,048-token context limit and excluded 1,229 longer requests. Reactive and forecast tied within each scheduler across the measured startup range. The earlier per-model trade-off did not recur in this replay. [Original-window sensitivity](results/step-05/reports/allocator-short.json) · [Extended allocator report](results/step-05/reports/allocator-extended.json)

| Scheduler | Overall miss rate | 1.5B miss rate | 7B miss rate |
| --- | ---: | ---: | ---: |
| FIFO | 96.2% | 91.3% | 100% |
| Deadline-aware | 98.2% | 95.9% | 100% |

Each pairing spent 35.0–38.6 GPU-seconds loading across the low, median, and high startup cases.

## Step 6 · Live two-GPU experiments

- On one Linux host with two matching NVIDIA GPUs, compare live reactive and forecast allocation using the same vLLM scheduler and identical replay inputs. Report overall and per-model miss rates, startup and swap times, and GPU-seconds spent loading.
- Instrument live batching and compare live and simulated timings at the same offered load. Add Kubernetes after the single-host replay is repeatable.
- If the allocator's per-model targets change, tune on validation and reserve a fresh test window for the revised policy.

See [PLAN.MD](PLAN.MD) for milestones and the [README](README.md#hardware-models-and-live-experiments) for the hardware and model setup.

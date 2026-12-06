# Next steps

## Stopping point

Step 4 is complete for the current CPU simulator. The periodic fixture confirmed that the forecast allocator can preload a replica before a known burst. The Hydra sweeps selected a forecast horizon of 10 ticks, a lookback of 5 ticks, and a reactive backlog threshold of 2.

The held-out [allocation report](data/replay/allocation-test.json) covers 447 Azure requests. The selected configs are [forecast trial 1](data/runs/allocation.hCWFBY/forecast/1/resolved_config.yaml) and [reactive trial 0](data/runs/allocation.hCWFBY/reactive/0/resolved_config.yaml).

| Scheduler | Reactive miss rate | Forecast miss rate |
| --- | ---: | ---: |
| FIFO | 51.9% | 48.1% |
| Deadline-aware | 50.6% | 46.5% |

Forecasting reduced simulated loading from 4.4 to 0.9 GPU-seconds. Under deadline-aware scheduling, the small-model miss rate went from 56.2% to 0%, and the large-model miss rate went from 46.6% to 79.4%. Keep the per-model outcomes alongside the aggregate result.

## Step 5 · Calibrate on one GPU

1. Build a configurable vLLM benchmark on one Linux host with an NVIDIA GPU. Start with one request at a time on Qwen2.5-1.5B-Instruct, then repeat on Qwen2.5-7B-Instruct. Save the model and tokenizer revisions, software versions, GPU, dtype, and context limit.
2. Measure startup-to-readiness with local weights, prefill time, decode time per token, and peak GPU memory. Repeat startups and a sequential model swap. Record filesystem cache and compilation state, and measure download time separately.
3. Sweep prompt length, output length, and concurrency within the measured memory budget. Save the raw measurements with the benchmark config and use them to build simulator timing profiles.
4. Check simulated timing against a single-model replay and a two-model swap outside the calibration set. Report errors by token lengths and batch size. Rerun the allocator comparison across plausible startup durations and check whether the per-model trade-off persists.

This milestone is complete when a saved config reproduces the measurements and both models can serve and swap on the same GPU.

## After calibration

- If we change the allocator's per-model targets, tune on validation and reserve a fresh test window for the revised policy. Report miss rates by model and GPU-seconds spent loading.
- Move to step 6 once single-GPU calibration is repeatable. Compare live reactive and forecast allocation on one two-GPU host with the same engine scheduler. Instrument live batching and add Kubernetes after the single-host replay is repeatable.

See [PLAN.MD](PLAN.MD) for milestones and the [README](README.md#hardware-models-and-live-experiments) for the hardware and model setup.

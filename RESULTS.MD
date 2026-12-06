# Results through Step 5

The calibrated Azure replay performed poorly under the **2-second request deadline**. More than 96% of requests missed their deadline in every scheduler–allocator pairing. Forecast allocation tied reactive allocation across all tested startup timings, and none of the 923 requests for the 7B model finished on time. The single-GPU benchmarks did produce a substantially better model of concurrent completion times.

## Step 4 · CPU simulator baseline

The periodic fixture showed that a forecast could preload a replica before a predictable burst. Across four requests, the reactive allocator missed two deadlines and the forecast allocator missed one.

On the 447-request held-out Azure replay with baseline simulator timings, forecasting gave a modest overall improvement with both schedulers.

| Scheduler | Reactive miss rate | Forecast miss rate |
| --- | ---: | ---: |
| FIFO | 51.9% | 48.1% |
| Deadline-aware | 50.6% | 46.5% |

With deadline-aware scheduling, the small-model miss rate fell from 56.2% to 0%, while the large-model miss rate rose from 46.6% to 79.4%. Forecasting reduced loading from 4.4 to 0.9 GPU-seconds with either scheduler. [Step 4 baseline and short-window report](results/reports/allocator-short.json)

## Step 5 · Single-GPU measurements

Both Qwen2.5 models served requests and swapped in both directions on an NVIDIA RTX PRO 4000 Blackwell. Readiness took 33.1–35.9 seconds for the 1.5B model and 35.0–38.6 seconds for the 7B model across the calibration samples. The held-out 1.5B → 7B swap took 40.2 seconds live and 35.9 seconds in simulation.

The batch-aware fit used 252 calibration requests and was evaluated on 168 fresh requests through offered concurrency four. At concurrency four, median absolute group completion-time error fell from 245.4% to 7.7% for the 1.5B model and from 211.8% to 5.5% for the 7B model. [Timing report](results/reports/timing-batch.json) · [Benchmark runs](results/README.md#runs)

## Step 5 · Calibrated Azure replay

With measured startup timings, the original 10-second arrival window plus 5-second drain ended before a new replica could become ready. The next 60-second window replayed 1,661 requests and excluded 1,229 that exceeded the calibration’s 2,048-token context limit. These are simulator outcomes using timing measured on the GPU.

| Scheduler | On-time requests | Overall miss rate | 1.5B miss rate | 7B miss rate |
| --- | ---: | ---: | ---: | ---: |
| FIFO | 64 / 1,661 | 96.2% | 91.3% | 100% |
| Deadline-aware | 30 / 1,661 | 98.2% | 95.9% | 100% |

Each row applies to both allocators at the low, median, and high measured startup settings. All pairings spent 35.0–38.6 GPU-seconds loading. Miss rates count late, rejected, and unfinished requests. [Extended replay report](results/reports/allocator-extended.json)

Step 6 will test reactive and forecast allocation live on two GPUs. The results above establish the simulator baseline for that comparison. [Step 6 plan](NEXT_STEPS.MD#step-6--live-two-gpu-experiments) · [Visual walkthrough](results/visualizations/index.html)

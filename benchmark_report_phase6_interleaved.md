# OpenVINO A/B Benchmark Report

## Locked Execution Controls
- **Baseline:** `base_r1`
- **Device:** `CPU` | **INFERENCE_NUM_THREADS:** `4` | **PERFORMANCE_HINT:** `THROUGHPUT`
- **Async Requests / Streams:** `4` / `4` | **Core Limit:** `None`
- **Warmup / Timed Iterations:** `30` / `300`
- **Max Eval Images:** `ALL` | **Eval Classes:** `ALL`

## Host CPU Probe
- **CPU:** `Intel(R) Core(TM) i7-14700K` (OpenVINO: `Intel(R) Core(TM) i7-14700K`)
- **Cores (physical / logical):** `12` / `12` | **INT8 Support:** `True` | **VNNI Support:** `None`
- **OpenVINO Capabilities:** `FP32, INT8, BIN, EXPORT_IMPORT`

## Model Metrics
Latency is end-to-end per submitted frame (including queue wait in throughput mode); FPS is total timed frames divided by timed wall time.

| Model | Variant | Precision | PPP | mAP@0.5:0.95 | mAP@0.5 | AP_small | AP_med | AP_large | Mean (ms) | P50 (ms) | P95 (ms) | FPS | CPU % | CPU-s/100f | Peak RSS (MB) | Disk (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base_r1 | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 42.29 | 39.56 | 57.98 | 117.16 | 395.4% | 3.375 | 330.6 | 3.43 |
| cand_r1 | v9-t-c15 | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 35.96 | 33.19 | 50.74 | 137.67 | 398.7% | 2.896 | 333.6 | 2.86 |
| base_r2 | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 42.76 | 41.10 | 59.16 | 116.03 | 396.4% | 3.417 | 329.1 | 3.43 |
| cand_r2 | v9-t-c15 | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 35.69 | 32.38 | 53.76 | 138.62 | 395.6% | 2.854 | 329.6 | 2.86 |
| base_r3 | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 42.57 | 39.10 | 61.25 | 116.42 | 395.3% | 3.396 | 322.2 | 3.43 |
| cand_r3 | v9-t-c15 | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 36.09 | 34.86 | 47.72 | 136.92 | 389.4% | 2.844 | 323.4 | 2.86 |

## Automated Go / No-Go Verdict
### `cand_r1` vs `base_r1` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+12.50%` | CPU-s/100f reduction: `+14.20%` | Peak RSS vs baseline: `100.89%`
- Failed criteria:
  - Peak RSS 100.9% of baseline > 100.0%
### `base_r2` vs `base_r1` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `-2.02%` | CPU-s/100f reduction: `-1.24%` | Peak RSS vs baseline: `99.54%`
- Failed criteria:
  - Neither Latency P95 speedup (-2.02%) nor CPU-sec/100f reduction (-1.24%) reached >= +10.0%
### `cand_r2` vs `base_r1` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+7.29%` | CPU-s/100f reduction: `+15.43%` | Peak RSS vs baseline: `99.68%`
### `base_r3` vs `base_r1` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `-5.63%` | CPU-s/100f reduction: `-0.62%` | Peak RSS vs baseline: `97.45%`
- Failed criteria:
  - Neither Latency P95 speedup (-5.63%) nor CPU-sec/100f reduction (-0.62%) reached >= +10.0%
### `cand_r3` vs `base_r1` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+17.70%` | CPU-s/100f reduction: `+15.74%` | Peak RSS vs baseline: `97.80%`

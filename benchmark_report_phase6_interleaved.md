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
| base_r1 | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 42.38 | 40.46 | 58.17 | 116.98 | 397.9% | 3.401 | 331.5 | 3.43 |
| cand_r1 | v9-t-c15 | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 36.49 | 32.50 | 55.61 | 135.45 | 392.2% | 2.896 | 327.0 | 2.87 |
| base_r2 | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 42.37 | 41.69 | 55.47 | 116.81 | 395.4% | 3.385 | 332.2 | 3.43 |
| cand_r2 | v9-t-c15 | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 36.57 | 32.68 | 54.55 | 135.74 | 395.9% | 2.917 | 327.9 | 2.87 |
| base_r3 | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 42.11 | 39.92 | 57.67 | 117.58 | 393.2% | 3.344 | 324.1 | 3.43 |
| cand_r3 | v9-t-c15 | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 36.70 | 34.82 | 52.20 | 134.81 | 394.6% | 2.927 | 329.8 | 2.87 |

## Automated Go / No-Go Verdict
### `cand_r1` vs `base_r1` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+4.39%` | CPU-s/100f reduction: `+14.85%` | Peak RSS vs baseline: `98.63%`
### `base_r2` vs `base_r1` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+4.65%` | CPU-s/100f reduction: `+0.46%` | Peak RSS vs baseline: `100.19%`
- Failed criteria:
  - Neither Latency P95 speedup (+4.65%) nor CPU-sec/100f reduction (+0.46%) reached >= +10.0%
  - Peak RSS 100.2% of baseline > 100.0%
### `cand_r2` vs `base_r1` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+6.22%` | CPU-s/100f reduction: `+14.24%` | Peak RSS vs baseline: `98.91%`
### `base_r3` vs `base_r1` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+0.86%` | CPU-s/100f reduction: `+1.68%` | Peak RSS vs baseline: `97.76%`
- Failed criteria:
  - Neither Latency P95 speedup (+0.86%) nor CPU-sec/100f reduction (+1.68%) reached >= +10.0%
### `cand_r3` vs `base_r1` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+10.27%` | CPU-s/100f reduction: `+13.93%` | Peak RSS vs baseline: `99.49%`

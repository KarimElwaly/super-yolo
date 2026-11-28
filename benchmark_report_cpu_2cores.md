# OpenVINO A/B Benchmark Report

## Locked Execution Controls
- **Baseline:** `sliced15_int8_2c`
- **Device:** `CPU` | **INFERENCE_NUM_THREADS:** `2` | **PERFORMANCE_HINT:** `THROUGHPUT`
- **Async Requests / Streams:** `2` / `2` | **Core Limit:** `2`
- **Warmup / Timed Iterations:** `30` / `200`
- **Max Eval Images:** `ALL` | **Eval Classes:** `ALL`

## Host CPU Probe
- **CPU:** `Intel(R) Core(TM) i7-14700K` (OpenVINO: `Intel(R) Core(TM) i7-14700K`)
- **Cores (physical / logical):** `12` / `12` | **INT8 Support:** `True` | **VNNI Support:** `None`
- **OpenVINO Capabilities:** `FP32, INT8, BIN, EXPORT_IMPORT`

## Model Metrics
Latency is end-to-end per submitted frame (including queue wait in throughput mode); FPS is total timed frames divided by timed wall time.

| Model | Variant | Precision | PPP | mAP@0.5:0.95 | mAP@0.5 | AP_small | AP_med | AP_large | Mean (ms) | P50 (ms) | P95 (ms) | FPS | CPU % | CPU-s/100f | Peak RSS (MB) | Disk (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sliced15_int8_2c | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 48.16 | 39.30 | 64.72 | 61.93 | 197.4% | 3.188 | 248.6 | 3.43 |
| n32_s9_int8_2c | v9-t-c15 | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 40.81 | 34.78 | 55.00 | 73.03 | 196.3% | 2.688 | 249.3 | 2.86 |

## Automated Go / No-Go Verdict
### `n32_s9_int8_2c` vs `sliced15_int8_2c` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+15.02%` | CPU-s/100f reduction: `+15.69%` | Peak RSS vs baseline: `100.27%`
- Failed criteria:
  - Peak RSS 100.3% of baseline > 100.0%

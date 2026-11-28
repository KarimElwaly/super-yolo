# OpenVINO A/B Benchmark Report

## Locked Execution Controls
- **Baseline:** `sliced15_int8_4c`
- **Device:** `CPU` | **INFERENCE_NUM_THREADS:** `4` | **PERFORMANCE_HINT:** `THROUGHPUT`
- **Async Requests / Streams:** `4` / `4` | **Core Limit:** `4`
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
| sliced15_int8_4c | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 40.58 | 33.16 | 64.61 | 122.41 | 394.9% | 3.227 | 327.6 | 3.43 |
| n32_s9_int8_4c | v9-t-c15 | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 34.62 | 28.17 | 55.50 | 143.36 | 393.1% | 2.742 | 326.7 | 2.86 |

## Automated Go / No-Go Verdict
### `n32_s9_int8_4c` vs `sliced15_int8_4c` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+14.11%` | CPU-s/100f reduction: `+15.01%` | Peak RSS vs baseline: `99.73%`

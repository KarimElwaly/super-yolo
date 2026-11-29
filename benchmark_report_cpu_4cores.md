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
| sliced15_int8_4c | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 40.55 | 34.23 | 63.72 | 122.51 | 393.4% | 3.211 | 321.8 | 3.43 |
| n32_r18_p3_4c | v9-t-c15 | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 35.44 | 28.77 | 56.48 | 138.52 | 387.4% | 2.797 | 328.9 | 2.87 |

## Automated Go / No-Go Verdict
### `n32_r18_p3_4c` vs `sliced15_int8_4c` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+11.36%` | CPU-s/100f reduction: `+12.89%` | Peak RSS vs baseline: `102.20%`
- Failed criteria:
  - Peak RSS 102.2% of baseline > 100.0%

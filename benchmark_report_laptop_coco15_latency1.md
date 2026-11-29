# OpenVINO A/B Benchmark Report

## Locked Execution Controls
- **Baseline:** `v9t-fused-fp16`
- **Device:** `CPU` | **INFERENCE_NUM_THREADS:** `4` | **PERFORMANCE_HINT:** `LATENCY`
- **Async Requests / Streams:** `1` / `1` | **Core Limit:** `None`
- **Warmup / Timed Iterations:** `30` / `200`
- **Max Eval Images:** `ALL` | **Eval Classes:** `ALL`

## Host CPU Probe
- **CPU:** `13th Gen Intel(R) Core(TM) i7-13650HX` (OpenVINO: `13th Gen Intel(R) Core(TM) i7-13650HX`)
- **Cores (physical / logical):** `14` / `20` | **INT8 Support:** `True` | **VNNI Support:** `None`
- **OpenVINO Capabilities:** `FP32, INT8, BIN, EXPORT_IMPORT`

## Model Metrics
Latency is end-to-end per submitted frame (including queue wait in throughput mode); FPS is total timed frames divided by timed wall time.

| Model | Variant | Precision | PPP | mAP@0.5:0.95 | mAP@0.5 | AP_small | AP_med | AP_large | Mean (ms) | P50 (ms) | P95 (ms) | FPS | CPU % | CPU-s/100f | Peak RSS (MB) | Disk (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v9t-fused-fp16 | v9-t | FP16 | Yes | N/A | N/A | N/A | N/A | N/A | 33.11 | 32.43 | 36.69 | 30.20 | 372.3% | 12.328 | 215.8 | 4.71 |
| v9t-fused-int8-80 | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 17.59 | 17.18 | 19.89 | 56.85 | 357.6% | 6.289 | 238.3 | 3.49 |
| v9t-sliced15-640-static | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 16.54 | 16.29 | 18.17 | 60.44 | 365.5% | 6.047 | 233.5 | 3.43 |
| v9t-sliced15-640-vm | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 18.13 | 17.90 | 19.79 | 55.14 | 370.0% | 6.711 | 239.3 | 3.43 |
| v9t15-n32-r18-p3 | v9-t-c15 | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 16.00 | 15.87 | 17.30 | 62.50 | 366.7% | 5.867 | 238.7 | 2.87 |
| v9t15-n32-s9 | v9-t-c15 | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 15.70 | 15.54 | 17.35 | 63.67 | 388.0% | 6.094 | 239.9 | 2.86 |
| v9t-sliced15-512 | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 13.11 | 13.08 | 14.35 | 76.26 | 346.1% | 4.539 | 232.2 | 3.39 |
| v9t-sliced15-480 | v9-t | INT8 | Yes | N/A | N/A | N/A | N/A | N/A | 11.84 | 11.38 | 16.09 | 84.40 | 320.5% | 3.797 | 231.5 | 3.38 |

## Automated Go / No-Go Verdict
### `v9t-fused-int8-80` vs `v9t-fused-fp16` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+45.78%` | CPU-s/100f reduction: `+48.99%` | Peak RSS vs baseline: `110.45%`
### `v9t-sliced15-640-static` vs `v9t-fused-fp16` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+50.47%` | CPU-s/100f reduction: `+50.95%` | Peak RSS vs baseline: `108.21%`
### `v9t-sliced15-640-vm` vs `v9t-fused-fp16` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+46.07%` | CPU-s/100f reduction: `+45.56%` | Peak RSS vs baseline: `110.91%`
### `v9t15-n32-r18-p3` vs `v9t-fused-fp16` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+52.86%` | CPU-s/100f reduction: `+52.41%` | Peak RSS vs baseline: `110.63%`
### `v9t15-n32-s9` vs `v9t-fused-fp16` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+52.71%` | CPU-s/100f reduction: `+50.57%` | Peak RSS vs baseline: `111.21%`
### `v9t-sliced15-512` vs `v9t-fused-fp16` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+60.89%` | CPU-s/100f reduction: `+63.18%` | Peak RSS vs baseline: `107.64%`
### `v9t-sliced15-480` vs `v9t-fused-fp16` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `N/A` | AP_small delta: `N/A` | P95 latency speedup: `+56.14%` | CPU-s/100f reduction: `+69.20%` | Peak RSS vs baseline: `107.31%`

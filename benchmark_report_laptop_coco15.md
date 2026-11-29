# OpenVINO A/B Benchmark Report

## Locked Execution Controls
- **Baseline:** `v9t-fused-fp16`
- **Device:** `CPU` | **INFERENCE_NUM_THREADS:** `4` | **PERFORMANCE_HINT:** `THROUGHPUT`
- **Async Requests / Streams:** `4` / `4` | **Core Limit:** `None`
- **Warmup / Timed Iterations:** `30` / `200`
- **Max Eval Images:** `500` | **Eval Classes:** `person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, cell phone`

## Host CPU Probe
- **CPU:** `13th Gen Intel(R) Core(TM) i7-13650HX` (OpenVINO: `13th Gen Intel(R) Core(TM) i7-13650HX`)
- **Cores (physical / logical):** `14` / `20` | **INT8 Support:** `True` | **VNNI Support:** `None`
- **OpenVINO Capabilities:** `FP32, INT8, BIN, EXPORT_IMPORT`

## Model Metrics
Latency is end-to-end per submitted frame (including queue wait in throughput mode); FPS is total timed frames divided by timed wall time.

| Model | Variant | Precision | PPP | mAP@0.5:0.95 | mAP@0.5 | AP_small | AP_med | AP_large | Mean (ms) | P50 (ms) | P95 (ms) | FPS | CPU % | CPU-s/100f | Peak RSS (MB) | Disk (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v9t-fused-fp16 | v9-t | FP16 | Yes | 40.96% | 56.21% | 25.46% | 45.02% | 63.18% | 148.99 | 131.25 | 210.93 | 33.21 | 390.2% | 11.750 | 509.3 | 4.71 |
| v9t-fused-int8-80 | v9-t | INT8 | Yes | 40.94% | 56.39% | 23.97% | 44.94% | 63.19% | 62.96 | 51.62 | 99.75 | 78.63 | 397.4% | 5.055 | 539.2 | 3.49 |
| v9t-sliced15-640-static | v9-t | INT8 | Yes | 40.94% | 56.39% | 23.97% | 44.94% | 63.19% | 60.69 | 49.66 | 95.90 | 81.53 | 396.2% | 4.859 | 525.6 | 3.43 |
| v9t-sliced15-640-vm | v9-t | INT8 | Yes | 40.85% | 55.34% | 25.84% | 42.67% | 61.02% | 69.53 | 56.73 | 111.16 | 71.44 | 394.0% | 5.516 | 659.6 | 3.43 |
| v9t15-n32-r18-p3 | v9-t-c15 | INT8 | Yes | 40.33% | 56.83% | 22.58% | 46.19% | 56.65% | 60.21 | 49.21 | 95.69 | 82.43 | 392.2% | 4.758 | 649.6 | 2.87 |
| v9t15-n32-s9 | v9-t-c15 | INT8 | Yes | 41.05% | 56.36% | 22.49% | 45.16% | 56.64% | 58.52 | 47.74 | 93.17 | 84.83 | 391.7% | 4.617 | 650.5 | 2.86 |
| v9t-sliced15-512 | v9-t | INT8 | Yes | 40.99% | 56.83% | 20.50% | 47.06% | 64.06% | 42.03 | 35.93 | 62.77 | 116.65 | 402.8% | 3.453 | 512.7 | 3.39 |
| v9t-sliced15-480 | v9-t | INT8 | Yes | 39.07% | 54.95% | 16.28% | 46.20% | 63.06% | 34.09 | 28.79 | 51.64 | 142.42 | 402.8% | 2.828 | 510.2 | 3.38 |

## Per-Class AP@0.5:0.95
| Class | v9t-fused-fp16 | v9t-fused-int8-80 | v9t-sliced15-640-static | v9t-sliced15-640-vm | v9t15-n32-r18-p3 | v9t15-n32-s9 | v9t-sliced15-512 | v9t-sliced15-480 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| person | 53.57% | 53.19% | 53.19% | 50.12% | 50.55% | 50.33% | 49.68% | 47.98% |
| bicycle | 27.72% | 26.38% | 26.38% | 17.86% | 20.70% | 19.09% | 23.45% | 19.02% |
| car | 38.98% | 39.75% | 39.75% | 39.07% | 39.88% | 38.20% | 34.16% | 33.19% |
| motorcycle | 50.91% | 53.41% | 53.41% | 39.75% | 42.86% | 43.80% | 47.49% | 46.25% |
| airplane | 76.98% | 74.62% | 74.62% | 77.39% | 76.14% | 74.99% | 72.51% | 64.91% |
| bus | 51.04% | 49.59% | 49.59% | 55.80% | 56.49% | 51.53% | 52.30% | 46.91% |
| train | 54.62% | 55.73% | 55.73% | 59.26% | 54.79% | 52.62% | 57.41% | 54.72% |
| truck | 20.21% | 19.72% | 19.72% | 15.61% | 17.94% | 18.43% | 18.86% | 17.10% |
| boat | 17.24% | 16.82% | 16.82% | 17.42% | 17.91% | 21.88% | 13.73% | 14.00% |
| traffic light | 15.60% | 16.87% | 16.87% | 16.27% | 17.90% | 17.70% | 14.29% | 12.12% |
| fire hydrant | 59.53% | 59.22% | 59.22% | 58.46% | 55.61% | 55.59% | 62.04% | 61.41% |
| stop sign | 50.80% | 49.17% | 49.17% | 55.34% | 69.39% | 74.83% | 74.01% | 69.26% |
| parking meter | 38.70% | 40.52% | 40.52% | 48.13% | 35.09% | 45.71% | 36.29% | 39.51% |
| bench | 15.51% | 16.04% | 16.04% | 19.81% | 13.93% | 13.99% | 16.58% | 16.35% |
| cell phone | 42.94% | 42.99% | 42.99% | 42.41% | 35.77% | 37.10% | 42.08% | 43.34% |

## Automated Go / No-Go Verdict
### `v9t-fused-int8-80` vs `v9t-fused-fp16` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `-0.022 pp` | AP_small delta: `-1.488 pp` | P95 latency speedup: `+52.71%` | CPU-s/100f reduction: `+56.98%` | Peak RSS vs baseline: `105.87%`
- Failed criteria:
  - AP_small delta -1.488% < -1.000%
### `v9t-sliced15-640-static` vs `v9t-fused-fp16` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `-0.022 pp` | AP_small delta: `-1.488 pp` | P95 latency speedup: `+54.54%` | CPU-s/100f reduction: `+58.64%` | Peak RSS vs baseline: `103.21%`
- Failed criteria:
  - AP_small delta -1.488% < -1.000%
### `v9t-sliced15-640-vm` vs `v9t-fused-fp16` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `-0.109 pp` | AP_small delta: `+0.377 pp` | P95 latency speedup: `+47.30%` | CPU-s/100f reduction: `+53.06%` | Peak RSS vs baseline: `129.52%`
- Failed criteria:
  - Peak RSS 129.5% of baseline > 115.0%
### `v9t15-n32-r18-p3` vs `v9t-fused-fp16` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `-0.627 pp` | AP_small delta: `-2.881 pp` | P95 latency speedup: `+54.63%` | CPU-s/100f reduction: `+59.51%` | Peak RSS vs baseline: `127.54%`
- Failed criteria:
  - mAP@0.5:0.95 delta -0.627% < -0.500%
  - AP_small delta -2.881% < -1.000%
  - Peak RSS 127.5% of baseline > 115.0%
### `v9t15-n32-s9` vs `v9t-fused-fp16` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `+0.097 pp` | AP_small delta: `-2.971 pp` | P95 latency speedup: `+55.83%` | CPU-s/100f reduction: `+60.70%` | Peak RSS vs baseline: `127.72%`
- Failed criteria:
  - AP_small delta -2.971% < -1.000%
  - Peak RSS 127.7% of baseline > 115.0%
### `v9t-sliced15-512` vs `v9t-fused-fp16` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `+0.036 pp` | AP_small delta: `-4.959 pp` | P95 latency speedup: `+70.24%` | CPU-s/100f reduction: `+70.61%` | Peak RSS vs baseline: `100.66%`
- Failed criteria:
  - AP_small delta -4.959% < -1.000%
### `v9t-sliced15-480` vs `v9t-fused-fp16` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `-1.888 pp` | AP_small delta: `-9.180 pp` | P95 latency speedup: `+75.52%` | CPU-s/100f reduction: `+75.93%` | Peak RSS vs baseline: `100.17%`
- Failed criteria:
  - mAP@0.5:0.95 delta -1.888% < -0.500%
  - AP_small delta -9.180% < -1.000%

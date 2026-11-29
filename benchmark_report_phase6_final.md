# OpenVINO A/B Benchmark Report

## Locked Execution Controls
- **Baseline:** `sliced15_int8`
- **Device:** `CPU` | **INFERENCE_NUM_THREADS:** `4` | **PERFORMANCE_HINT:** `THROUGHPUT`
- **Async Requests / Streams:** `4` / `4` | **Core Limit:** `None`
- **Warmup / Timed Iterations:** `30` / `300`
- **Max Eval Images:** `ALL` | **Eval Classes:** `person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, cell phone`

## Host CPU Probe
- **CPU:** `Intel(R) Core(TM) i7-14700K` (OpenVINO: `Intel(R) Core(TM) i7-14700K`)
- **Cores (physical / logical):** `12` / `12` | **INT8 Support:** `True` | **VNNI Support:** `None`
- **OpenVINO Capabilities:** `FP32, INT8, BIN, EXPORT_IMPORT`

## Model Metrics
Latency is end-to-end per submitted frame (including queue wait in throughput mode); FPS is total timed frames divided by timed wall time.

| Model | Variant | Precision | PPP | mAP@0.5:0.95 | mAP@0.5 | AP_small | AP_med | AP_large | Mean (ms) | P50 (ms) | P95 (ms) | FPS | CPU % | CPU-s/100f | Peak RSS (MB) | Disk (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sliced15_int8 | v9-t | INT8 | Yes | 41.28% | 57.28% | 18.12% | 41.60% | 62.55% | 42.41 | 38.38 | 61.16 | 116.95 | 395.9% | 3.385 | 1794.6 | 3.43 |
| n32_r18_p3_fp16 | v9-t-c15 | FP16 | Yes | 39.83% | 56.56% | 17.45% | 41.50% | 59.35% | 70.35 | 65.17 | 97.86 | 70.47 | 396.4% | 5.625 | 1699.5 | 3.59 |
| n32_r18_p3_int8 | v9-t-c15 | INT8 | Yes | 39.61% | 56.43% | 17.45% | 40.96% | 59.23% | 37.06 | 35.23 | 53.71 | 133.13 | 394.5% | 2.963 | 1728.1 | 2.87 |

## Per-Class AP@0.5:0.95
| Class | sliced15_int8 | n32_r18_p3_fp16 | n32_r18_p3_int8 |
|---|---:|---:|---:|
| person | 51.22% | 51.80% | 51.55% |
| bicycle | 24.56% | 24.26% | 24.47% |
| car | 38.47% | 39.01% | 38.78% |
| motorcycle | 36.34% | 37.38% | 37.26% |
| airplane | 61.83% | 60.18% | 59.95% |
| bus | 64.66% | 62.66% | 62.59% |
| train | 63.76% | 59.65% | 59.18% |
| truck | 31.23% | 29.82% | 29.90% |
| boat | 23.46% | 22.46% | 22.52% |
| traffic light | 19.74% | 20.71% | 20.74% |
| fire hydrant | 60.13% | 55.87% | 55.97% |
| stop sign | 59.12% | 55.35% | 54.50% |
| parking meter | 37.69% | 35.75% | 34.51% |
| bench | 19.78% | 18.39% | 18.19% |
| cell phone | 27.25% | 24.19% | 24.09% |

## Automated Go / No-Go Verdict
### `n32_r18_p3_fp16` vs `sliced15_int8` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `-1.448 pp` | AP_small delta: `-0.671 pp` | P95 latency speedup: `-60.01%` | CPU-s/100f reduction: `-66.15%` | Peak RSS vs baseline: `94.70%`
- Failed criteria:
  - mAP@0.5:0.95 delta -1.448% < -0.500%
  - mAP@0.5 delta -0.720% < -0.500%
  - Neither Latency P95 speedup (-60.01%) nor CPU-sec/100f reduction (-66.15%) reached >= +10.0%
### `n32_r18_p3_int8` vs `sliced15_int8` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `-1.667 pp` | AP_small delta: `-0.668 pp` | P95 latency speedup: `+12.18%` | CPU-s/100f reduction: `+12.46%` | Peak RSS vs baseline: `96.29%`
- Failed criteria:
  - mAP@0.5:0.95 delta -1.667% < -0.500%
  - mAP@0.5 delta -0.847% < -0.500%

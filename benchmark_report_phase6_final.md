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
| sliced15_int8 | v9-t | INT8 | Yes | 41.28% | 57.28% | 18.12% | 41.60% | 62.55% | 43.29 | 39.62 | 62.73 | 114.52 | 394.2% | 3.443 | 1810.2 | 3.43 |
| stg2b_ep14_fp16 | v9-t-c15 | FP16 | Yes | 39.30% | 55.60% | 16.73% | 39.30% | 59.76% | 66.21 | 59.61 | 97.97 | 74.46 | 392.5% | 5.271 | 1681.8 | 3.57 |
| stg2b_ep14_int8 | v9-t-c15 | INT8 | Yes | 39.16% | 55.32% | 16.77% | 39.55% | 59.61% | 35.85 | 34.34 | 49.16 | 138.33 | 394.8% | 2.854 | 1695.1 | 2.86 |

## Per-Class AP@0.5:0.95
| Class | sliced15_int8 | stg2b_ep14_fp16 | stg2b_ep14_int8 |
|---|---:|---:|---:|
| person | 51.22% | 51.17% | 50.91% |
| bicycle | 24.56% | 22.17% | 22.26% |
| car | 38.47% | 37.96% | 37.71% |
| motorcycle | 36.34% | 37.61% | 36.92% |
| airplane | 61.83% | 58.01% | 58.02% |
| bus | 64.66% | 61.96% | 61.73% |
| train | 63.76% | 61.33% | 60.61% |
| truck | 31.23% | 29.81% | 29.76% |
| boat | 23.46% | 21.80% | 21.62% |
| traffic light | 19.74% | 19.55% | 19.81% |
| fire hydrant | 60.13% | 55.50% | 55.86% |
| stop sign | 59.12% | 54.17% | 53.93% |
| parking meter | 37.69% | 36.06% | 36.23% |
| bench | 19.78% | 19.07% | 19.08% |
| cell phone | 27.25% | 23.26% | 23.00% |

## Automated Go / No-Go Verdict
### `stg2b_ep14_fp16` vs `sliced15_int8` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `-1.986 pp` | AP_small delta: `-1.394 pp` | P95 latency speedup: `-56.18%` | CPU-s/100f reduction: `-53.10%` | Peak RSS vs baseline: `92.90%`
- Failed criteria:
  - mAP@0.5:0.95 delta -1.986% < -0.500%
  - mAP@0.5 delta -1.679% < -0.500%
  - AP_small delta -1.394% < -1.000%
  - Neither Latency P95 speedup (-56.18%) nor CPU-sec/100f reduction (-53.10%) reached >= +10.0%
### `stg2b_ep14_int8` vs `sliced15_int8` -> **ROLLBACK (Keep Vanilla)**
- mAP@0.5:0.95 delta: `-2.116 pp` | AP_small delta: `-1.347 pp` | P95 latency speedup: `+21.63%` | CPU-s/100f reduction: `+17.09%` | Peak RSS vs baseline: `93.64%`
- Failed criteria:
  - mAP@0.5:0.95 delta -2.116% < -0.500%
  - mAP@0.5 delta -1.962% < -0.500%
  - AP_small delta -1.347% < -1.000%

# OpenVINO A/B Benchmark Report

## Locked Execution Controls
- **Baseline:** `v9t-fused-fp16`
- **Device:** `CPU` | **INFERENCE_NUM_THREADS:** `4` | **PERFORMANCE_HINT:** `THROUGHPUT`
- **Async Requests / Streams:** `4` / `4` | **Core Limit:** `None`
- **Warmup / Timed Iterations:** `30` / `200`
- **Max Eval Images:** `ALL` | **Eval Classes:** `person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, cell phone`

## Host CPU Probe
- **CPU:** `Intel(R) Core(TM) i7-14700K` (OpenVINO: `Intel(R) Core(TM) i7-14700K`)
- **Cores (physical / logical):** `12` / `12` | **INT8 Support:** `True` | **VNNI Support:** `None`
- **OpenVINO Capabilities:** `FP32, INT8, BIN, EXPORT_IMPORT`

## Model Metrics
Latency is end-to-end per submitted frame (including queue wait in throughput mode); FPS is total timed frames divided by timed wall time.

| Model | Variant | Precision | PPP | mAP@0.5:0.95 | mAP@0.5 | AP_small | AP_med | AP_large | Mean (ms) | P50 (ms) | P95 (ms) | FPS | CPU % | CPU-s/100f | Peak RSS (MB) | Disk (MB) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v9t-fused-fp16 | v9-t | FP16 | Yes | 41.51% | 57.56% | 17.97% | 42.42% | 62.52% | 87.97 | 77.09 | 136.62 | 56.46 | 394.8% | 6.992 | 1783.8 | 4.71 |
| v9t-fused-int8-prot | v9-t | INT8 | Yes | 41.28% | 57.28% | 18.12% | 41.60% | 62.55% | 43.11 | 37.25 | 66.58 | 114.16 | 393.3% | 3.445 | 1782.5 | 3.49 |
| v9t-sliced15-fp16 | v9-t | FP16 | Yes | 41.51% | 57.56% | 17.97% | 42.42% | 62.52% | 86.77 | 81.67 | 119.05 | 57.15 | 396.9% | 6.945 | 1761.0 | 4.68 |
| v9t-sliced15-int8-prot | v9-t | INT8 | Yes | 41.28% | 57.28% | 18.12% | 41.60% | 62.55% | 42.08 | 40.23 | 57.10 | 117.57 | 394.0% | 3.352 | 1794.8 | 3.43 |

## Per-Class AP@0.5:0.95
| Class | v9t-fused-fp16 | v9t-fused-int8-prot | v9t-sliced15-fp16 | v9t-sliced15-int8-prot |
|---|---:|---:|---:|---:|
| person | 51.54% | 51.22% | 51.54% | 51.22% |
| bicycle | 24.58% | 24.56% | 24.58% | 24.56% |
| car | 38.71% | 38.47% | 38.71% | 38.47% |
| motorcycle | 36.63% | 36.34% | 36.63% | 36.34% |
| airplane | 62.31% | 61.83% | 62.31% | 61.83% |
| bus | 65.13% | 64.66% | 65.13% | 64.66% |
| train | 63.73% | 63.76% | 63.73% | 63.76% |
| truck | 31.46% | 31.23% | 31.46% | 31.23% |
| boat | 23.91% | 23.46% | 23.91% | 23.46% |
| traffic light | 19.78% | 19.74% | 19.78% | 19.74% |
| fire hydrant | 60.36% | 60.13% | 60.36% | 60.13% |
| stop sign | 59.66% | 59.12% | 59.66% | 59.12% |
| parking meter | 36.65% | 37.69% | 36.65% | 37.69% |
| bench | 20.45% | 19.78% | 20.45% | 19.78% |
| cell phone | 27.78% | 27.25% | 27.78% | 27.25% |

## Automated Go / No-Go Verdict
### `v9t-fused-int8-prot` vs `v9t-fused-fp16` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `-0.231 pp` | AP_small delta: `+0.146 pp` | P95 latency speedup: `+51.27%` | CPU-s/100f reduction: `+50.73%` | Peak RSS vs baseline: `99.93%`
### `v9t-sliced15-fp16` vs `v9t-fused-fp16` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `+0.000 pp` | AP_small delta: `+0.001 pp` | P95 latency speedup: `+12.86%` | CPU-s/100f reduction: `+0.67%` | Peak RSS vs baseline: `98.72%`
### `v9t-sliced15-int8-prot` vs `v9t-fused-fp16` -> **PASS (Adopt Upgraded)**
- mAP@0.5:0.95 delta: `-0.231 pp` | AP_small delta: `+0.146 pp` | P95 latency speedup: `+58.20%` | CPU-s/100f reduction: `+52.07%` | Peak RSS vs baseline: `100.62%`

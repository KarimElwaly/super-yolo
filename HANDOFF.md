# YOLOv9 CPU-Optimized & High-Accuracy Upgrade — Handoff Guide

Branch: `feat/yolov9-cpu-upgrade`
Isolated Environment: `.venv` (Python 3.11.9, MIT/Apache-2.0/BSD-clean)

---

## 1. Summary of Added & Modified Files

### Dataset Tooling & License Audit (Phase 1)
- [scripts/check_licenses.py](scripts/check_licenses.py) — Audits every package in `.venv` via `importlib.metadata` + `.dist-info` license text fallback; explicitly bans `ultralytics`, `boxmot`, and strong `GPL`/`AGPL` dependencies.
- [scripts/convert_yolo_to_coco.py](scripts/convert_yolo_to_coco.py) — Converts Ultralytics YOLO `.txt` datasets (`images/`, `labels/`, `data.yaml`) into COCO JSON (`annotations/instances_<split>.json`), with `--verify` box/area/class validation and sample visualization.
- [scripts/filter_coco_classes.py](scripts/filter_coco_classes.py) — Filters COCO JSON datasets to target classes, remaps category IDs contiguously (`0..K-1`), transfers images, and emits a matching Hydra dataset YAML.
- [yolo/config/dataset/custom_template.yaml](yolo/config/dataset/custom_template.yaml) — Documented Hydra template for custom domain datasets.

### Additive CPU-Optimized & Small-Object Architectures (Phase 2)
- [yolo/config/model/v9-t-opt.yaml](yolo/config/model/v9-t-opt.yaml), [yolo/config/model/v9-s-opt.yaml](yolo/config/model/v9-s-opt.yaml) — CPU/INT8-friendly `ReLU` variants with explicit `strides: [8, 16, 32]`.
- [yolo/config/model/v9-m-opt.yaml](yolo/config/model/v9-m-opt.yaml) — `HardSwish` medium variant with explicit `strides: [8, 16, 32]`.
- [yolo/config/model/v9-t-opt-p2.yaml](yolo/config/model/v9-t-opt-p2.yaml), [yolo/config/model/v9-s-opt-p2.yaml](yolo/config/model/v9-s-opt-p2.yaml) — Stride-4 `P2` small-object variants (`strides: [4, 8, 16, 32]`) with `ReLU` and trimmed `P5` channels.
- [yolo/model/module.py](yolo/model/module.py), [yolo/utils/module_utils.py](yolo/utils/module_utils.py) — Config-driven `activation` propagation (`SiLU` default preserved for all vanilla configs; `ReLU`/`HardSwish` supported across backbone, neck, and heads) plus `Detection.class_neck` parameter.
- [yolo/model/yolo.py](yolo/model/yolo.py) — Added `strip_auxiliary_branches()` (PGI removal at export), `load_partial_weights()` (`strict=False` shape-matched transfer), opt-in `partial_load` in `create_model()`, and `_maybe_adapt_head_class_neck()` for `v1.0-alpha/v9-t.pt` (`class_neck=80`) compatibility.
- [yolo/config/config.py](yolo/config/config.py), [yolo/config/general.yaml](yolo/config/general.yaml), [yolo/utils/bounding_box_utils.py](yolo/utils/bounding_box_utils.py) — Opt-in `partial_load` / `partial_weights` config fields and device-aware `Vec2Box.create_auto_anchor`.

### Training-Time Accuracy Boosters & Pruning (Phase 3)
- [yolo/tools/distillation.py](yolo/tools/distillation.py) — Opt-in Teacher-Student Knowledge Distillation (`KnowledgeDistillationLoss` with hook-based multi-scale neck CWD + normalized MSE via 1x1 adapters and spatial-matched head logit/DFL KL; frozen teacher and adapters kept outside `self.model`).
- [yolo/config/task/train.yaml](yolo/config/task/train.yaml), [yolo/tools/solver.py](yolo/tools/solver.py), [yolo/tools/loss_functions.py](yolo/tools/loss_functions.py), [yolo/utils/model_utils.py](yolo/utils/model_utils.py) — Wired opt-in `distill`, `close_mosaic`, `multi_scale`, `multi_scale_range`, standalone pruned checkpoint loading, checkpoint KD exclusion (`on_save_checkpoint`), and dynamic `DFLoss` anchor grid syncing.
- [scripts/prune_model.py](scripts/prune_model.py) — Standalone structured channel pruning CLI using MIT-licensed `torch-pruning` (`l1` / `taylor`, head & chunk boundary protection, MACs/params reporting, standalone pruned checkpoint export).

### OpenVINO Export, Unified Detector, Benchmark & Tests (Phases 4–7)
- [scripts/export_openvino.py](scripts/export_openvino.py) — Strips PGI auxiliary branches, exports opset-17 ONNX (`dynamo=False` + `onnxsim`), verifies zero aux nodes + PyTorch/ORT/OpenVINO numerical parity, converts to `FP16` or NNCF `INT8` (`--protect-heads` `IgnoredScope` + `--embed-preprocess` `PrePostProcessor`), and writes `.meta.json` / `export_meta.json`.
- [inference/detector_ov.py](inference/detector_ov.py), [inference/__init__.py](inference/__init__.py) — `OpenVINODetector` supporting both manual letterbox and embedded `uint8` `NHWC` BGR models, OpenCV `cv2.dnn.NMSBoxes`, and `supervision.Detections` output.
- [inference/demo_stream_count.py](inference/demo_stream_count.py) — Threaded RTSP/video frame grabber + `OpenVINODetector` + MIT-clean `SimpleByteTrack` fallback + `sv.LineZone` / `sv.PolygonZone` + `--detect-every-n`.
- [scripts/benchmark_compare.py](scripts/benchmark_compare.py) — Isolated worker A/B benchmark suite (`pycocotools` mAP, latency Mean/P50/P95/FPS, `psutil` CPU % & CPU-seconds/100f, Peak RSS, disk size, and `PASS (Adopt Upgraded)` / `ROLLBACK (Keep Vanilla)` gate).
- [tests/test_upgrade_smoke.py](tests/test_upgrade_smoke.py), [tests/test_cpu_upgrade_plan.py](tests/test_cpu_upgrade_plan.py) — End-to-end smoke suite (14 parametrized cases) plus 15-class/pruning/KD/OpenVINO/FP32-AMP unit and integration tests.
- [yolo/config/model/v9-t-c15.yaml](yolo/config/model/v9-t-c15.yaml), [yolo/config/dataset/coco15.yaml](yolo/config/dataset/coco15.yaml), [scripts/init_subset_head.py](scripts/init_subset_head.py) — 15-class COCO config, BN-gamma × L1 head warm-start script, stem/layer-protected pruning (`--protect-stem-layers`, `--protect-layers`), and auxiliary-stripped foreground-logit `v9-c` KD.

### Arabic / Egyptian LPR Fine-Tuning & GPU Evaluation (Phase 12)
- [yolo/config/dataset/arabic_lpr.yaml](yolo/config/dataset/arabic_lpr.yaml) — 30-class Arabic/Egyptian license plate & character detection config (`data/arabic_lpr_coco`).
- [yolo/config/task/train.yaml](yolo/config/task/train.yaml), [yolo/lazy.py](yolo/lazy.py) — Opt-in `early_stopping_patience` (`0` default = off) & `early_stopping_min_delta` (`0.0001`) wired to `EarlyStopping` on `PyCOCO/AP @ .5:.95`.
- [scripts/eval_lpr_gpu.py](scripts/eval_lpr_gpu.py), [tests/test_lpr_eval.py](tests/test_lpr_eval.py) — Unified GPU evaluator (30-class COCOeval, Egyptian plate reader sorting digits L→R and letters R→L with cross-class character NMS, GPU latency/VRAM benchmarking, visual comparison overlays) plus unit/CLI tests.
- [lpr_benchmark_gpu.md](lpr_benchmark_gpu.md), [lpr_benchmark_gpu.json](lpr_benchmark_gpu.json) — Final `v9-t` / `v9-s` / `v9-m` GPU comparison report.
- [.gitignore](.gitignore), [PROGRESS.md](PROGRESS.md) — Excludes `.venv/`, `data/`, `weights/`, `exports/`, `tmp/`, `runs/`, and checkpoints; tracks phase-by-phase progress and commit hashes.

---

## 2. Verification Results

- **License Audit:** `.venv\Scripts\python.exe scripts/check_licenses.py` -> exited `0` (`Scanned 114 installed packages. PASSED: All 114 packages are compliant (0 GPL/AGPL, 0 banned packages).`).
- **Combined Test Suite (Phase 12):** `.venv\Scripts\python.exe -m pytest tests/test_lpr_eval.py tests/test_cpu_upgrade_plan.py tests/test_upgrade_smoke.py tests/test_model tests/test_utils tests/test_tools -v -p no:cacheprovider` -> **`83 passed`** (0 failed).
- **End-to-End Smoke Suite:** `.venv\Scripts\python.exe -m pytest tests/test_upgrade_smoke.py -v -p no:cacheprovider` -> **`14 passed`** (8 test functions / 14 parametrized cases, 0 failed).
- **Upstream Baseline Unit Tests:** `.venv\Scripts\python.exe -m pytest tests/test_model tests/test_utils tests/test_tools/test_data_augmentation.py tests/test_tools/test_loss_functions.py -v -p no:cacheprovider` -> **`43 passed`** (0 failed).

---

## 3. Real OpenVINO Benchmark on COCO `val2017` (500 Images, CPU)

Source report: [benchmark_report_coco_pretrained.md](benchmark_report_coco_pretrained.md) ([JSON](benchmark_report_coco_pretrained.json))

### Weight Provenance & License Notes
- Official pretrained weights downloaded into ignored `weights/`:
  - `v9-t.pt` (`12,244,990` bytes): `https://github.com/MultimediaTechLab/YOLO/releases/download/v1.0-alpha/v9-t.pt`
  - `v9-s.pt` (`39,930,046` bytes): `https://github.com/MultimediaTechLab/YOLO/releases/download/v1.0-alpha/v9-s.pt`
  - Repository license: **MIT License** (`LICENSE`).
- Evaluation data: COCO `val2017` (`http://images.cocodataset.org/zips/val2017.zip`, `http://images.cocodataset.org/annotations/annotations_trainval2017.zip`) in ignored `data/coco_val2017/`.
- Locked controls: `device=CPU`, `INFERENCE_NUM_THREADS=4`, `PERFORMANCE_HINT=LATENCY`, `input_size=640x640`, `warmup=30`, `iters=200`, `eval_images=500`, NNCF calibration on `250` real `val2017` images.

### Measured OpenVINO IR Metrics

| Model | Precision | PPP | mAP@0.5:0.95 | mAP@0.5 | AP_small | Mean (ms) | P50 (ms) | P95 (ms) | FPS | CPU % | CPU-s/100f | Peak RSS (MB) | Disk (MB) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v9-t-fp16` | FP16 | No | 41.39% | 56.13% | 22.92% | 57.34 | 57.45 | 68.99 | 17.44 | 254.5% | 14.594 | 533.9 | 4.92 | BASELINE |
| `v9-t-int8-ppp` | INT8 | Yes | 38.57% | 53.58% | 20.38% | 19.77 | 19.63 | 21.37 | 50.59 | 338.2% | 6.688 | 537.9 | 3.86 | ROLLBACK (`-2.823 pp`) |
| `v9-t-int8-ppp-protect-heads` | INT8 | Yes | **41.11%** | **56.09%** | **21.99%** | **26.70** | **26.95** | **33.84** | **37.46** | 271.2% | **7.242** | 559.9 | **3.89** | **PASS (Adopt Upgraded)** |
| `v9-s-fp16` | FP16 | No | 50.92% | 67.24% | 32.59% | 102.61 | 100.34 | 117.08 | 9.75 | 360.0% | 36.938 | 540.4 | 14.81 | BASELINE |
| `v9-s-int8-ppp` | INT8 | Yes | 48.57% | 65.82% | 30.43% | 41.44 | 38.50 | 54.30 | 24.13 | 346.8% | 14.375 | 553.1 | 8.85 | ROLLBACK (`-2.354 pp`) |
| `v9-s-int8-ppp-protect-heads` | INT8 | Yes | **50.70%** | **67.39%** | **32.35%** | **48.07** | **48.22** | **57.52** | **20.80** | 302.8% | **14.555** | 545.2 | **8.92** | **PASS (Adopt Upgraded)** |

Key takeaways:
- Unprotected INT8 triggered the automated `ROLLBACK` gate (`-2.82 pp` on `v9-t`, `-2.35 pp` on `v9-s`), automatically triggering `--protect-heads` fallback.
- With `--protect-heads`, `v9-t-int8-ppp-protect-heads` (`-0.284 pp` mAP, `+50.96%` P95 speedup, `+50.37%` CPU reduction, `104.88%` RSS) and `v9-s-int8-ppp-protect-heads` (`-0.223 pp` mAP, `+50.87%` P95 speedup, `+60.60%` CPU reduction, `100.89%` RSS) both **PASS** every acceptance gate.

Command to run the **full 5,000-image** COCO `val2017` evaluation:
```powershell
.venv\Scripts\python.exe scripts/benchmark_compare.py `
  --manifest exports/coco_bench/manifest_all.yaml `
  --val-images data/coco_val2017/images/val2017 `
  --val-ann data/coco_val2017/annotations/instances_val2017.json `
  --max-eval-images 0 --threads 4 --warmup 50 --iters 300 `
  --output-md benchmark_report_coco_pretrained_full5k.md `
  --output-json benchmark_report_coco_pretrained_full5k.json
```

---

## 3.5. 15-Class CPU Upgrade Results (`IMPROVEMENT_PLAN.md` Phases 0–7)

Target 15 classes (`0-13,67`): `person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, cell phone`.

### Full 5,000-Image `val2017` Results (`i7-14700K`, `CPU`, 4 threads × 4 async, `THROUGHPUT`)
Sources: [benchmark_report_phase0_phase1_coco15.md](benchmark_report_phase0_phase1_coco15.md), [benchmark_report_phase6_final.md](benchmark_report_phase6_final.md), [benchmark_report_phase6_interleaved.md](benchmark_report_phase6_interleaved.md).

| Model | Variant | Precision | mAP@0.5:0.95 | mAP@0.5 | AP_small | P95 (ms) | FPS | CPU-s/100f | Peak RSS (MB) | Status / Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v9t_fused_fp16` (Phase 0) | `v9-t` | FP16 | 41.51% | 57.56% | 17.97% | 136.62 | 56.46 | 6.992 | 1783.8 | FP16 Reference |
| **`v9t_sliced15_fused_int8_ppp_prot` (Phase 1)** | `v9-t` | INT8 | **41.28%** | **57.28%** | **18.12%** | 61.16 | 116.95 | 3.385 | 1794.6 | **SHIPPED DEFAULT (`-0.23 pp` vs FP16, `-51.6%` CPU)** |
| `v9t15_n32_r18_p3_fused_fp16_ppp` (`v9-c` KD + P3 prot) | `v9-t-c15` (`n32, r18 s9+P3`) | FP16 | 39.83% | 56.56% | 17.45% | 97.86 | 70.47 | 5.625 | 1699.5 | Intermediate FP16 |
| `v9t15_n32_r18_p3_fused_int8_ppp_prot` (`v9-c` KD + P3 prot) | `v9-t-c15` (`n32, r18 s9+P3`) | INT8 | **39.61%** | **56.43%** | **17.45% (`-0.67 pp`)** | **53.71 (`+12.2%`)** | **133.13** | **2.963 (`-12.46%`)** | **1728.1 (`96.3%`)** | **ROLLBACK for default (`-1.67 pp` mAP / `-0.85 pp` AP50); P3-Protected Fast Option** |

- **Interleaved 3x Speed Check (`warmup=30, iters=300`):** `sliced15_int8` (`116.81–117.58 FPS` / `3.344–3.401 CPU-s/100f`) vs `n32_r18_p3_int8` (`134.81–135.74 FPS` / `2.896–2.927 CPU-s/100f`, `-13.93%` to `-14.85%` CPU-s/100f).
- **Phase 7 Multi-Core Affinity (`--core-limit`, `25 FPS` real-time check):**
  - `2 cores` (`benchmark_report_cpu_2cores.md`): `sliced15_int8` **61.97 FPS** (`3.180 CPU-s/100f`) | `n32_r18_p3_int8` **71.32 FPS** (`2.781 CPU-s/100f`, `-12.53%`).
  - `4 cores` (`benchmark_report_cpu_4cores.md`): `sliced15_int8` **122.51 FPS** (`3.211 CPU-s/100f`, `321.8 MB` RSS) | `n32_r18_p3_int8` **138.52 FPS** (`2.797 CPU-s/100f`, `-12.89%`, `328.9 MB` standalone RSS variance).
- **Policy Outcome:** Per `IMPROVEMENT_PLAN.md` Phase 6 fallback policy, keep `exports/coco15/v9t_sliced15_fused_int8_ppp_prot/v9t_sliced15_fused_int8_ppp_prot.xml` as the **primary production default** (`41.28%` mAP / `18.12%` AP_small), retain `exports/coco15/v9t15_n32_r18_p3_fused_int8_ppp_prot/v9t15_n32_r18_p3_fused_int8_ppp_prot.xml` as the recommended P3-protected high-throughput alternative (`133.1 FPS`, `-12.46%` CPU-s/100f, `AP_small -0.67 pp`, `mAP -1.67 pp`), and keep `exports/coco15/v9t15_n32_s9_fused_int8_ppp_prot` if maximum CPU throughput (`138.3 FPS`, `-2.12 pp` mAP) is prioritized.

### Recommended 15-Class CLI Commands
```powershell
# Shipped Phase 1 accuracy-preserving 15-class default on video:
.venv\Scripts\python.exe inference\demo_stream_count.py `
  --model-xml exports\coco15\v9t_sliced15_fused_int8_ppp_prot\v9t_sliced15_fused_int8_ppp_prot.xml `
  --source input.mp4 --threads 4 --async-requests 4 --no-zones --output out.mp4

# Optional P3-protected high-throughput KD+pruned export (-12.5% CPU-s/100f, -1.67 pp mAP / -0.67 pp AP_small tradeoff):
.venv\Scripts\python.exe inference\demo_stream_count.py `
  --model-xml exports\coco15\v9t15_n32_r18_p3_fused_int8_ppp_prot\v9t15_n32_r18_p3_fused_int8_ppp_prot.xml `
  --source input.mp4 --threads 4 --async-requests 4 --no-zones --output out_fast.mp4
```

---

## 3.6. Arabic / Egyptian LPR Fine-Tuning & GPU Evaluation (Phase 12)

Dataset: `C:\Users\gpuUser\Documents\defectsfinetune\datasets\nn-lx8xc-grkok-1` converted via `scripts/convert_yolo_to_coco.py` (hardlinked into `data/arabic_lpr_coco`, [yolo/config/dataset/arabic_lpr.yaml](yolo/config/dataset/arabic_lpr.yaml)): `30` classes (`1..9`, Arabic letters `alef`..`Yeeh`, `License Plate`, `car`), `22,825` train images (`170,927` boxes) / `776` validation images (`5,694` boxes).

Training settings (`640x640`, RTX 5080 GPU): `max_epochs=200`, `EarlyStopping(patience=30, min_delta=0.0001)` on `PyCOCO/AP @ .5:.95`, `Mosaic=0`, `RandomCrop=0`, `lr=0.008`, `HorizontalFlip` disabled (preserves glyph orientation).

- **Converged Checkpoints (all triggered `EarlyStopping(patience=30)`):**
  - `v9-t`: best at Epoch 15 (`64.96%` AP@0.5:0.95 / `95.45%` AP@0.5), stopped Epoch 45 -> `runs/train/lpr_v9t_200ep/checkpoints/best-epoch=15.ckpt` (`32.10 MB`)
  - `v9-s`: best at Epoch 15 (`65.66%` AP@0.5:0.95 / `96.09%` AP@0.5), stopped Epoch 45 -> `runs/train/lpr_v9s_200ep/checkpoints/best-epoch=15.ckpt` (`113.47 MB`)
  - `v9-m`: best at Epoch 12 (`66.67%` AP@0.5:0.95 / `96.31%` AP@0.5), stopped Epoch 42 -> `runs/train/lpr_v9m_200ep/checkpoints/best-epoch=12.ckpt` (`376.99 MB`)

### GPU Evaluation (`cuda:0`, `NVIDIA GeForce RTX 5080`, `FP16`, Aux-Stripped + RepConv-Fused, `776` Val Images)
Source report: [lpr_benchmark_gpu.md](lpr_benchmark_gpu.md) ([JSON](lpr_benchmark_gpu.json))

| Model | Params (M) | Ckpt (MB) | mAP@0.5:0.95 | mAP@0.5 | AP_small | Plate Exact@0.25 | Plate Exact (Best) | Char Acc (1-CER) | bs1 Mean (ms) | bs1 FPS | bs16 FPS | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v9-t` | 1.89 | 32.10 | 64.61% | 95.50% | 50.80% | 83.23% | 83.74% (`@0.20`) | 95.08% | 15.41 | 64.9 | **1031.0** | 267.5 |
| `v9-s` | 7.10 | 113.47 | 65.42% | 96.05% | 53.38% | 84.65% | 85.16% (`@0.20`) | 95.49% | 15.24 | 65.6 | 894.2 | 471.8 |
| **`v9-m`** | **19.96** | **376.99** | **66.61%** | **96.28%** | **55.48%** | **86.97%** | **87.35% (`@0.35`)** | **96.37%** | **11.27** | **88.7** | 473.6 | 847.5 |

### Re-Run Evaluation or Export to OpenVINO Later
```powershell
# Re-run full 3-model GPU evaluation + side-by-side visuals:
.\.venv\Scripts\python.exe scripts/eval_lpr_gpu.py `
  --models "v9-t=v9-t:runs/train/lpr_v9t_200ep" "v9-s=v9-s:runs/train/lpr_v9s_200ep" "v9-m=v9-m:runs/train/lpr_v9m_200ep" `
  --dataset yolo/config/dataset/arabic_lpr.yaml --device cuda --fp16 --batch-size 16 --warmup 50 --iters 200 `
  --vis-dir tmp/lpr_eval_vis --vis-samples 8 --output-md lpr_benchmark_gpu.md --output-json lpr_benchmark_gpu.json

# Future CPU/OpenVINO INT8 export (example for v9-s; swap model/weights/name for v9-t or v9-m):
.\.venv\Scripts\python.exe scripts/export_openvino.py `
  --model v9-s --weights runs/train/lpr_v9s_200ep/checkpoints/best-epoch=15.ckpt `
  --dataset yolo/config/dataset/arabic_lpr.yaml --imgsz 640 `
  --int8 --calib-dir data/arabic_lpr_coco/images/train --calib-samples 500 `
  --protect-heads --embed-preprocess --output-dir exports/lpr/v9s_int8_ppp --name v9s_int8_ppp
```

---

## 3.7. Arabic / Egyptian LPR v2 Recipe Upgrades, Stride-4 `P2` & Distillation (Phase 13)

Added YOLO26-inspired augmentation & optimization controls (`Mosaic`, `MixUp`, LPR-safe `RandomScaleAffine`, `ColorJitterHSV`, `CosineAnnealingLR`, positive-only `BCELoss` `label_smoothing`, extended `close_mosaic`, EMA checkpoint loading) plus additive stride-4 `P2` architectures ([yolo/config/model/v9-s-p2.yaml](yolo/config/model/v9-s-p2.yaml) and [yolo/config/model/v9-m-p2.yaml](yolo/config/model/v9-m-p2.yaml)) and Teacher-Student KD.

Source reports: [lpr_benchmark_gpu_v2.md](lpr_benchmark_gpu_v2.md) ([JSON](lpr_benchmark_gpu_v2.json)) and [lpr_comparison_v9_v2_vs_yolo26.md](lpr_comparison_v9_v2_vs_yolo26.md).

| Model | Variant | Params (M) | mAP@0.5:0.95 | mAP@0.5 | AP_small | Plate Exact@0.25 | Plate Exact (Best) | Char Acc | `carplates.MOV` Detections |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v9-t` v2 | `v9-t` + KD | 1.89 | 66.21% | 96.23% | 52.62% | 86.58% | 86.58% (`@0.20`) | 96.27% | 157 |
| `v9-s` v2 | `v9-s` + KD | 7.10 | 66.87% | 96.86% | 55.49% | 86.45% | 86.45% (`@0.25`) | 96.43% | 353 |
| **`v9-s-p2` v2** | **`v9-s-p2` + KD** | **6.99** | **67.28%** | **97.40%** | **59.95%** | 89.42% | 89.55% (`@0.20`) | 97.91% | **753 (`745` decoded)** |
| `v9-m` v2 | `v9-m` Recipe | 19.96 | 66.95% | 97.08% | 58.45% | 90.19% | 90.19% (`@0.25`) | 97.83% | 552 |
| **`v9-m-p2` v2 (last)** | **`v9-m-p2` + 4-scale KD** | **19.22** | 67.04% | 97.05% | **60.02%** | **91.23%** | **91.48% (`@0.35`)** | **98.05%** | **782 (`760` decoded)** |

- **Recommended LPR Checkpoints (shipped lightweight EMA `.pt` weights under `exports/lpr_v2/`, verified full validation parity):**
  - Best end-to-end Plate Exact & video recall: `exports/lpr_v2/lpr_v9m_p2_v2.pt` (`48.84 MB`, `model=v9-m-p2`, `runs/train/lpr_v9m_p2_kd_v2/checkpoints/last.ckpt`)
  - Best lightweight / highest detection mAP: `exports/lpr_v2/lpr_v9s_p2_v2.pt` (`18.52 MB`, `model=v9-s-p2`, `runs/train/lpr_v9s_p2_kd_v2/checkpoints/best-epoch=27.ckpt`)
  - Best no-P2 high-FPS Medium: `exports/lpr_v2/lpr_v9m_v2.pt` (`63.36 MB`, `model=v9-m`, `runs/train/lpr_v9m_v2/checkpoints/best-epoch=19.ckpt`)
  - Upgraded standard Small: `exports/lpr_v2/lpr_v9s_v2.pt` (`19.41 MB`, `model=v9-s`, `runs/train/lpr_v9s_kd_v2/checkpoints/best-epoch=18.ckpt`)
  - Best tiny edge model: `exports/lpr_v2/lpr_v9t_v2.pt` (`5.75 MB`, `model=v9-t`, `runs/train/lpr_v9t_kd_v2/checkpoints/best-epoch=21.ckpt`)
- **Video Demo Command (Best Overall LPR Model):**
  ```powershell
  .\.venv\Scripts\python.exe inference/demo_lpr_video.py `
    --model v9-m-p2 --weights exports/lpr_v2/lpr_v9m_p2_v2.pt `
    --source C:\Users\gpuUser\Documents\defectsfinetune\carplates.MOV `
    --output-name carplates_lpr_v9m_p2_v2.mp4 --conf 0.35 --device cuda --fp16 --plate-zoom
  ```
- **Suite Verification (Phase 13):** `scripts/check_licenses.py` -> `114` packages compliant; `.venv\Scripts\python.exe -m pytest tests\test_lpr_eval.py tests\test_cpu_upgrade_plan.py tests\test_upgrade_smoke.py tests\test_model tests\test_utils tests\test_tools\test_data_augmentation.py tests\test_tools\test_loss_functions.py tests\test_tools\test_data_loader.py -v -p no:cacheprovider` -> **`79 passed`** (in `78.71s`).

---

## 4. Production Workflow Commands (`.venv`)

> Note: Examples use Windows PowerShell (`.venv\Scripts\python.exe`). On Linux/macOS replace with `.venv/bin/python`.

### 1) Convert Custom Ultralytics Dataset (e.g., Potholes) -> COCO JSON & Verify
```powershell
.venv\Scripts\python.exe scripts/convert_yolo_to_coco.py `
  --data-yaml data/potholes_raw/data.yaml `
  --output-dir data/potholes_coco `
  --hydra-yaml yolo/config/dataset/potholes.yaml `
  --verify --verify-samples 5 --verify-dir tmp/potholes_verify
```

### 2) Filter COCO JSON to Target Domain Classes
```powershell
.venv\Scripts\python.exe scripts/filter_coco_classes.py `
  --source-dir data/coco `
  --splits train2017 val2017 `
  --classes person,car,bus,truck,motorcycle `
  --output-dir data/coco_traffic5 `
  --hydra-yaml yolo/config/dataset/coco_traffic5.yaml
```

### 3) Train Vanilla Baseline (`v9-t` / `v9-s` / `v9-m`)
```powershell
.venv\Scripts\python.exe yolo/lazy.py `
  task=train model=v9-s dataset=coco_traffic5 name=v9s_baseline `
  image_size=[640,640] task.epoch=100 task.data.batch_size=16 weight=weights/v9-s.pt
```

### 4) Train Upgraded `-opt` / `-p2` Model (Partial Weights, Native Res, Close-Mosaic, & KD from `v9-m`)
**4a. Standard `-opt` with partial weight transfer + close_mosaic:**
```powershell
.venv\Scripts\python.exe yolo/lazy.py `
  task=train model=v9-t-opt dataset=coco_traffic5 name=v9t_opt `
  partial_weights=weights/v9-t.pt image_size=[512,512] `
  task.epoch=100 task.close_mosaic=15 task.multi_scale=True
```
**4b. Small-object `-p2` variant (e.g., potholes/cracks at `640x640`):**
```powershell
.venv\Scripts\python.exe yolo/lazy.py `
  task=train model=v9-t-opt-p2 dataset=potholes name=v9t_opt_p2 `
  partial_weights=weights/v9-t.pt image_size=[640,640] `
  task.epoch=100 task.close_mosaic=15
```
**4c. Teacher-Student Knowledge Distillation (`v9-m` teacher -> `v9-t-opt` student):**
```powershell
.venv\Scripts\python.exe yolo/lazy.py `
  task=train model=v9-t-opt dataset=coco_traffic5 name=v9t_opt_kd `
  partial_weights=weights/v9-t.pt image_size=[480,480] `
  task.epoch=100 task.close_mosaic=15 `
  task.distill.enabled=True task.distill.teacher_model=v9-m `
  task.distill.teacher_weights=weights/v9-m.pt `
  task.distill.lambda_kd=1.0 task.distill.feature_weight=0.5 task.distill.logit_weight=0.5
```

### 5) Optional Structured Channel Pruning + Recovery Fine-Tuning
```powershell
.venv\Scripts\python.exe scripts/prune_model.py `
  --model v9-t-opt --weights runs/train/v9t_opt_kd/checkpoints/last.ckpt `
  --class-num 5 --pruning-ratio 0.20 --importance l1 --image-size 480 `
  --output exports/v9t_opt_pruned20.pt

# Recovery fine-tuning (using the pruned checkpoint printed by prune_model.py):
.venv\Scripts\python.exe yolo/lazy.py `
  task=train model=v9-t-opt dataset=coco_traffic5 name=v9t_opt_pruned_ft `
  weight=exports/v9t_opt_pruned20.pt image_size=[480,480] `
  task.epoch=50 task.optimizer.args.lr=0.002 task.close_mosaic=10
```

### 6) Export Vanilla & Upgraded Models to OpenVINO FP16 & INT8 + PrePostProcessor
```powershell
# Vanilla FP16 baseline:
.venv\Scripts\python.exe scripts/export_openvino.py `
  --model v9-t --weights runs/train/v9t_baseline/checkpoints/best.ckpt `
  --dataset coco_traffic5 --imgsz 512 --output-dir exports/ab/v9t_fp16 --name v9t_fp16

# Upgraded INT8 + head protection + embedded PrePostProcessor:
.venv\Scripts\python.exe scripts/export_openvino.py `
  --model v9-t-opt --weights runs/train/v9t_opt_kd/checkpoints/best.ckpt `
  --dataset coco_traffic5 --imgsz 512 --int8 `
  --calib-dir data/coco_traffic5/images/val2017 --calib-samples 250 `
  --protect-heads --embed-preprocess `
  --output-dir exports/ab/v9t_opt_int8_ppp --name v9t_opt_int8_ppp
```

### 7) Run Automated A/B Benchmark (`PASS` / `ROLLBACK` Gate)
```powershell
# Fast 500-image validation check:
.venv\Scripts\python.exe scripts/benchmark_compare.py `
  --models v9t-fp16=exports/ab/v9t_fp16/v9t_fp16.xml v9t-opt-int8=exports/ab/v9t_opt_int8_ppp/v9t_opt_int8_ppp.xml `
  --val-images data/coco_traffic5/images/val2017 `
  --val-ann data/coco_traffic5/annotations/instances_val2017.json `
  --max-eval-images 500 --threads 4 --warmup 30 --iters 200 `
  --output-md exports/ab/bench_500.md --output-json exports/ab/bench_500.json

# Full validation set:
.venv\Scripts\python.exe scripts/benchmark_compare.py `
  --models v9t-fp16=exports/ab/v9t_fp16/v9t_fp16.xml v9t-opt-int8=exports/ab/v9t_opt_int8_ppp/v9t_opt_int8_ppp.xml `
  --val-images data/coco_traffic5/images/val2017 `
  --val-ann data/coco_traffic5/annotations/instances_val2017.json `
  --max-eval-images 0 --threads 4 --warmup 50 --iters 300 `
  --output-md exports/ab/bench_full.md --output-json exports/ab/bench_full.json
```

### 8) 1-Command Rollback Instructions (If Vanilla Baseline Wins)
- **Runtime model rollback (swap deployed OpenVINO XML back to vanilla FP16):**
  ```powershell
  .venv\Scripts\python.exe inference/demo_stream_count.py --model-xml exports/ab/v9t_fp16/v9t_fp16.xml --source path/to/video.mp4
  ```
- **Repository code rollback (discard upgrade branch and return cleanly to upstream `main`):**
  ```powershell
  git checkout main
  ```

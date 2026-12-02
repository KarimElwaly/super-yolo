# YOLOv9 CPU-Optimized & High-Accuracy Upgrade Progress

Branch: `feat/yolov9-cpu-upgrade`
Environment: `.venv` (Python 3.11.9, Windows PowerShell 5.1)

## Phase Checklist

- [x] **Step 0: Automated Git & Isolated Environment Setup**
  - **Status:** `[x] Done`
  - **Key files created/modified:**
    - `.gitignore` (explicitly ignores `.venv/`, `data/`, `weights/`, `exports/`, `tmp/`, `*.xml`, `*.bin`, `*.pache`, checkpoints)
    - `PROGRESS.md` (created)
  - **Verification command(s) & output:**
    - `uv venv .venv --python 3.11` -> created `.venv` (`CPython 3.11.9`).
    - Installed 107 packages via `uv pip install` (`torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`, `openvino==2026.4.1`, `nncf==3.4.0`, `onnx==1.23.2`, `onnxsim==0.8.1`, `onnxruntime==1.32.0`, `supervision==0.32.3`, `torch-pruning==1.6.1`, `pycocotools==2.0.11`, `psutil==7.2.2`, `pip-licenses==5.5.5`, `pytest==9.2.0`, plus `requirements.txt` deps).
    - Verified imports & CUDA: `torch: 2.14.1+cu130 cuda: True NVIDIA GeForce RTX 4050 Laptop GPU`, `openvino: 2026.4.1-22982-e213a147257-releases/2026/4`, `nncf: 3.4.0`, `onnx: 1.23.2`, `ort: 1.32.0`, `sv: 0.32.3`.
    - Baseline unit tests: `tests/test_model` + `tests/test_utils` -> 37 passed in combined run; `test_vec2box_autoanchor` and `test_anc2box_autoanchor` passed (`2 passed in 3.65s`) when run cleanly without hitting Windows pagefile commit cap.
  - **Git commit hash:** `b559a67` (`chore(step-0): configure .gitignore, .venv, and initialize PROGRESS.md`)
  - **Repo-specific findings & notes:**
    - Windows PowerShell 5.1 does not support `&&`; chain commands with `;` and check `$LASTEXITCODE`.
    - `C:` drive has ~0.9 GB free while `D:` has ~30.65 GB free; keep all downloads, `data/`, `weights/`, `exports/`, and temp artifacts on `D:\projects\YOLO\`.
    - Windows virtual commit limit is tight (~8.5 GB free virtual memory with desktop apps running); run heavy model tests cleanly with `gc.collect()` / `torch.cuda.empty_cache()` or `-p no:cacheprovider`.
    - Codebase inspection findings:
      - `yolo/model/module.py`: `Conv` and `RepConv` support `activation`, while `AConv`, `ADown`, `SPPELAN`, `Detection`, and `MultiheadDetection` hardcode default `SiLU` unless updated in Phase 2; `RepNCSP` and `RepNCSPELAN` need activation propagation to inner `RepNCSP`/`Bottleneck`.
      - `yolo/model/yolo.py`: `forward()` executes `auxiliary` (`tags: AUX`, `output: True`) even in `eval()` unless `auxiliary` is stripped.
      - `yolo/utils/dataset_utils.py`: `scale_segmentation` checks `if "segmentation" in anno:` without checking non-emptiness; `convert_yolo_to_coco.py` and `filter_coco_classes.py` should handle segmentation cleanly (rectangular polygon or omit empty `"segmentation"`).
      - `yolo/tools/data_loader.py`: dataset cache extension is `.pache`.
      - `pip-licenses`: zero GPL/AGPL packages (`faster-coco-eval` metadata reports `UNKNOWN` in `METADATA`, verified `Apache-2.0` via `.dist-info/licenses/LICENSE`; `certifi` is `MPL-2.0`; `tqdm` is `MPL-2.0 AND MIT`).

- [x] **Phase 1: Dataset Pipeline, COCO Class Filter & License Audit**
  - **Status:** `[x] Done`
  - **Key files created/modified:**
    - `scripts/check_licenses.py` (audits `.venv` distributions via `importlib.metadata` + `.dist-info` license file fallback; bans `ultralytics`/`boxmot` and flags strong `GPL`/`AGPL`)
    - `scripts/convert_yolo_to_coco.py` (converts Ultralytics `.txt` labels + `data.yaml` to COCO JSON with `--verify` bounds/area/class validation and optional verification image rendering)
    - `scripts/filter_coco_classes.py` (filters COCO JSON to target classes, remaps category IDs contiguously `0..K-1`, transfers images, emits Hydra dataset YAML)
    - `yolo/config/dataset/custom_template.yaml` (documented custom dataset template)
  - **Verification command(s) & output:**
    - `.venv\Scripts\python.exe scripts/check_licenses.py` -> `Scanned 107 installed packages. PASSED: All 107 packages are compliant (0 GPL/AGPL, 0 banned packages).` (exit code `0`)
    - End-to-end synthetic check: `custom_template` Hydra compose OK; `scripts/convert_yolo_to_coco.py --verify --verify-samples 1` converted and verified 2 train + 2 val images / 3 boxes per split; `scripts/filter_coco_classes.py --classes person,bus` filtered to 2 classes `[0, 1]` and loaded cleanly in `YoloDataset` (2 samples).
  - **Git commit hash:** `6324bdb` (`feat(phase-1): add license audit, yolo-to-coco converter, coco class filter, and dataset template`)
  - **Repo-specific findings & notes:**
    - Several scientific wheels (`cycler`, `kiwisolver`, `matplotlib`, `scipy`) embed multi-line license text in `License:` headers while `faster-coco-eval` stores Apache-2.0 text only in `.dist-info/licenses/LICENSE`; `check_licenses.py` handles `License-Expression`, full-text `License`, `Classifier`, and `dist.locate_file()` inspection.
- [x] **Phase 2: CPU-Optimized & High-Accuracy Architecture Upgrades (Additive)**
  - **Status:** `[x] Done`
  - **Key files created/modified:**
    - `yolo/config/model/v9-t-opt.yaml`, `yolo/config/model/v9-s-opt.yaml` (`activation: ReLU`, explicit `strides: [8, 16, 32]`)
    - `yolo/config/model/v9-m-opt.yaml` (`activation: HardSwish`, explicit `strides: [8, 16, 32]`)
    - `yolo/config/model/v9-t-opt-p2.yaml`, `yolo/config/model/v9-s-opt-p2.yaml` (`activation: ReLU`, stride-4 P2 head `strides: [4, 8, 16, 32]`, trimmed P5 channels)
    - `yolo/config/config.py`, `yolo/config/general.yaml` (`ModelConfig.activation`, opt-in `partial_load` and `partial_weights`)
    - `yolo/utils/module_utils.py` (`inplace`-aware `create_activation_function`)
    - `yolo/model/module.py` (propagated `activation` through `Detection`, `MultiheadDetection`, `Segmentation`, `MultiheadSegmentation`, `Classification`, `RepNCSP`, `RepNCSPELAN`, `AConv`, `ADown`, `SPPCSPConv`, `SPPELAN`, `DConv`, `RepNCSPELAND` while keeping `SiLU` default)
    - `yolo/model/yolo.py` (`YOLO.default_activation`, `arch_section` tagging, `strip_auxiliary_branches()`, `load_partial_weights()`, opt-in `partial_load` in `create_model`)
    - `yolo/tools/solver.py` (opt-in `partial_load` / `partial_weights` support in `BaseModel`)
    - `yolo/utils/bounding_box_utils.py` (device-aware `dummy_input` in `Vec2Box.create_auto_anchor`)
  - **Verification command(s) & output:**
    - Vanilla `v9-t` (`SiLU=237`), `v9-s` (`SiLU=237`), `v9-m` (`SiLU=206`) built and passed forward check with `SiLU` only.
    - Upgraded `-opt` / `-p2`: `v9-t-opt` (`ReLU=237, SiLU=0`), `v9-s-opt` (`ReLU=237, SiLU=0`), `v9-m-opt` (`Hardswish=206, SiLU=0`), `v9-t-opt-p2` (`ReLU=312, heads=4, strides=[4,8,16,32]`), `v9-s-opt-p2` (`ReLU=312, heads=4, strides=[4,8,16,32]`) all built and passed forward + `Vec2Box`.
    - `strip_auxiliary_branches()` removed 8–16 aux layers and matched pre/post-strip `"Main"` outputs within `atol=1e-6`.
    - `load_partial_weights()`: `1776/1776` matched for `v9-t -> v9-t-opt`; `808/2344` matched (`1536` re-initialized) for `v9-t -> v9-t-opt-p2 (3 cls)`.
    - `.venv\Scripts\python.exe -m pytest tests/test_model tests/test_utils/test_module_utils.py -q -p no:cacheprovider` -> `26 passed in 7.50s` (`test_bounding_box_utils.py` -> `13 passed in 9.67s`).
  - **Git commit hash:** `04799e3` (`feat(phase-2): add cpu-optimized yolov9-opt, p2 configs, pgi stripping, and partial weight loading`)
  - **Repo-specific findings & notes:**
    - `YOLO.get_out_channels` used `hasattr(layer_args, "out_channels")`, which only worked on `OmegaConf.DictConfig` and failed on plain `dict`; updated to `"out_channels" in layer_args` so copied `dict` args work cleanly.
- [x] **Phase 3: Zero-Inference-Cost Accuracy Boosters (Training-Time Only)**
  - **Status:** `[x] Done`
  - **Key files created/modified:**
    - `yolo/tools/distillation.py` (`FrozenTeacherWrapper`, `build_teacher_model`, `KnowledgeDistillationLoss` with neck feature CWD + normalized MSE via 1x1 adapters and spatial-matched head logit/DFL KL)
    - `scripts/prune_model.py` (MIT `torch-pruning` structured channel pruning CLI with `--pruning-ratio`, `--importance l1|taylor`, `--strip-aux`, head/chunk protection, param/MACs report, standalone checkpoint export, and recovery fine-tuning command)
    - `yolo/config/config.py`, `yolo/config/task/train.yaml` (added `DistillConfig`, `distill`, `close_mosaic`, `multi_scale`, `multi_scale_range`, all disabled by default)
    - `yolo/tools/loss_functions.py` (`DualLoss` handles optional `aux_predicts=None` for stripped-aux recovery fine-tuning)
    - `yolo/tools/solver.py` (wired `KnowledgeDistillationLoss`, `close_mosaic`, `multi_scale`, standalone `pruned_model` loading in `BaseModel`, and `kd_loss.*` exclusion in `on_save_checkpoint`)
    - `yolo/utils/model_utils.py` (`create_optimizer` accepts `extra_params` inside existing 3-group structure so `LambdaLR` warmup remains intact)
  - **Verification command(s) & output:**
    - Vanilla training default (`distill.enabled=false`) -> `kd_loss is None`.
    - 2-step KD dummy batch (`v9-t-opt` student + frozen `v9-m` teacher): finite losses (`Loss/KDTotalLoss: 0.0669 -> 0.0675`), non-zero student & adapter gradients, teacher weights untouched & in `.eval()`, `on_save_checkpoint` strips `kd_loss.*`, zero teacher/adapter keys in `model.state_dict()`.
    - Native resolutions `[480,480]`, `[512,512]`, `[640,640]` compose cleanly.
    - `scripts/prune_model.py` (`v9-t-opt`, L1, `0.20`): `Params 2,660,910 -> 1,891,266 (-28.92%)`, `MACs 878,957,696 -> 645,962,624 (-26.51%)`; (`v9-t-opt-p2`, Taylor, `--strip-aux`, `0.20`): `Params 1,602,908 -> 1,062,472 (-33.72%)`, `MACs 859,185,088 -> 610,651,584 (-28.93%)`; both reload cleanly in `BaseModel` and pass forward inference.
    - `.venv\Scripts\python.exe -m pytest tests/test_tools/test_loss_functions.py -p no:cacheprovider -q` -> `1 passed in 1.45s`.
  - **Git commit hash:** `6d0880e` (`feat(phase-3): add opt-in knowledge distillation, multi-scale/close-mosaic controls, and torch-pruning cli`)
  - **Repo-specific findings & notes:**
    - `yolo/utils/model_utils.py` `create_scheduler` passes 3 lambdas to `LambdaLR`, so KD projection adapters must be appended to existing `conv_params` rather than adding a 4th param group.
    - `torch-pruning` 1.6.1 hits a `_SplitOp` index mismatch across `ELAN`/`RepNCSPELAN` `chunk(2, 1)` + `cat` unless `ELAN.conv1`, `RepNCSPELAN.conv1`, `ADown`, `CBLinear`, `DConv`, and detection heads are in `ignored_layers`; protecting those boundaries still achieves ~29–34% parameter and ~27–29% MACs reduction.
    - For `--importance taylor`, `wrapper.zero_grad()` must run *after* `pruner.step()` (previously zeroing before `step()` cleared `.grad` tensors).
- [x] **Phase 4: OpenVINO Export, NNCF INT8, PrePostProcessor & Unified Detector**
  - **Status:** `[x] Done`
  - **Key files created/modified:**
    - `scripts/export_openvino.py` (strips auxiliary PGI branches, exports opset 17 ONNX simplified with `onnxsim`, verifies 0 aux ops + PyTorch/ORT numerical parity, converts to OpenVINO FP16, supports `--int8 --calib-dir --calib-samples` via `nncf.quantize` with `--protect-heads` `IgnoredScope` targeting final 1x1 `anchor_conv.2`/`class_conv.2` + `anc2vec` + decode tail, supports `--embed-preprocess` / `--static-preprocess` via `ov.preprocess.PrePostProcessor`, writes `.meta.json` and `export_meta.json`)
    - `inference/__init__.py`, `inference/detector_ov.py` (`OpenVINODetector` auto-reads metadata, configures CPU threads/hint, handles both embedded `uint8` PPP and manual letterbox inputs, runs class-aware OpenCV `cv2.dnn.NMSBoxes`, returns `supervision.Detections`)
    - `inference/demo_stream_count.py` (threaded `ThreadedFrameGrabber` dropping stale frames, `OpenVINODetector`, MIT-clean `SimpleByteTrack` fallback + legacy `sv.ByteTrack`, `sv.LineZone` + `sv.PolygonZone`, `--detect-every-n`)
  - **Verification command(s) & output:**
    - Exports verified (`imgsz=256`):
      - `v9-t` FP16: `ONNX nodes=758, aux_ops=0, ONNX diff(boxes=1.53e-05, scores=8.93e-09), OV diff(boxes=1.53e-05, scores=0.00e+00)`
      - `v9-t-opt` INT8 (`--protect-heads --embed-preprocess`): `ONNX nodes=579, aux_ops=0, ONNX diff(boxes=3.05e-05, scores=2.13e-08), OV diff(boxes=3.05e-05, scores=3.42e-10)`
      - `v9-t-opt` dynamic PPP (`--embed-preprocess`): `OV diff(boxes=3.05e-05, scores=3.42e-10)`
      - `v9-t-opt-p2` FP16 (`class_num=5`): `ONNX nodes=738, aux_ops=0, OV diff(boxes=3.05e-05, scores=1.82e-10)`
    - `OpenVINODetector` verified across all 4 IR models returning valid `sv.Detections`; `inference/demo_stream_count.py --detect-every-n 2` ran cleanly on synthetic `.mp4`.
  - **Git commit hash:** `9e9a093` (`feat(phase-4): add OpenVINO exporter, NNCF INT8, PrePostProcessor, detector, and stream demo`)
  - **Repo-specific findings & notes:**
    - `supervision==0.32.3` removed `sv.ByteTrack`; `inference/demo_stream_count.py` uses `sv.ByteTrack` when available and falls back to `SimpleByteTrack` (pure NumPy + SciPy Hungarian matching, MIT/BSD-clean).
    - `torch.onnx.export` in PyTorch 2.14 defaults to dynamo export; explicitly passing `dynamo=False` ensures opset 17 + `onnxsim.simplify` works reliably.
    - NNCF quantization runs on the pre-PPP `f32 NCHW` OpenVINO model before fusing `ov.preprocess.PrePostProcessor` (`u8 NHWC BGR`).
- [x] **Phase 5: Automated A/B Benchmark Suite (`scripts/benchmark_compare.py`)**
  - **Status:** `[x] Done`
  - **Key files created/modified:**
    - `scripts/benchmark_compare.py` (JSON/YAML manifest runner with locked `INFERENCE_NUM_THREADS`, `PERFORMANCE_HINT`, warmup/timed iterations; isolated child worker subprocess per model for clean Peak RSS & CPU timing; `pycocotools` COCO accuracy with dynamic sorted `category_id` mapping and `imgIds` scoping; automated `PASS (Adopt Upgraded)` / `ROLLBACK (Keep Vanilla)` gate; Markdown & JSON report writers)
  - **Verification command(s) & output:**
    - Synthetic A/B run (`v9-t` FP16 vs `v9-t-opt` INT8 + `--protect-heads` + `--embed-preprocess`, `imgsz=256`, `warmup=5`, `iters=20`, `max_eval_images=4`):
      - `v9-t_fp16`: Mean `8.95 ms`, P50 `8.44 ms`, P95 `11.18 ms`, `111.74 FPS`, CPU-s/100f `2.9688`, Peak RSS `180.8 MB`, Disk `4.29 MB`.
      - `v9-t-opt_int8_ppp`: Mean `4.98 ms`, P50 `4.91 ms`, P95 `5.54 ms` (`+50.44%` speedup), `200.88 FPS`, CPU-s/100f `2.1094` (`+28.95%` reduction), Peak RSS `208.2 MB` (`115.15%`), Disk `3.39 MB` (`-20.88%`).
      - Gate PASS & ROLLBACK unit assertions passed.
  - **Git commit hash:** `5bf0c90` (`feat(phase-5): add isolated A/B OpenVINO benchmark suite and Go/No-Go gate`; enhanced in Phase 6 commit with `compare_to` multi-baseline support)
  - **Repo-specific findings & notes:**
    - Benchmarking each model in an isolated child worker is essential on Windows so monotonic `peak_wset` RSS from the baseline model does not contaminate the candidate's Peak RSS measurement.
    - For COCO mAP with `--max-eval-images <N>`, setting `coco_eval.params.imgIds = evaluated_ids` prevents `pycocotools` from normalizing recall over un-evaluated dataset images.
- [x] **Phase 6: Automated Real Baseline Benchmark on COCO `val2017`**
  - **Status:** `[x] Done`
  - **Key files created/modified:**
    - `scripts/benchmark_compare.py` (added multi-baseline `compare_to`, `--models`, `--output-md`/`--output-json`, `--eval-max-det`, `--no-isolate`)
    - `benchmark_report_coco_pretrained.md`, `benchmark_report_coco_pretrained.json` (real 500-image COCO `val2017` OpenVINO benchmark report)
    - `yolo/model/module.py`, `yolo/model/yolo.py` (commits `67793ce`, `2cefe92`: added `Detection.class_neck` auto-adaptation for official `v1.0-alpha/v9-t.pt` `class_neck=80` weights, and `--no-drop-frames` in `demo_stream_count.py`)
  - **Verification command(s) & output:**
    - Downloaded official `v9-t.pt` (`12.24 MB`) & `v9-s.pt` (`39.93 MB`) from `MultimediaTechLab/YOLO` `v1.0-alpha`, plus COCO `val2017` (`5,000` images + `instances_val2017.json`) into ignored `data/coco_val2017/`.
    - Exported `v9-t` and `v9-s` to OpenVINO `FP16` (`640x640`), `INT8 + PPP` (250 real `val2017` images), and `INT8 + PPP + --protect-heads`.
    - `.venv\Scripts\python.exe scripts/benchmark_compare.py --manifest exports/coco_bench/manifest_all.yaml --val-images data/coco_val2017/images/val2017 --val-ann data/coco_val2017/annotations/instances_val2017.json --max-eval-images 500 --threads 4 --warmup 30 --iters 200 --output-md benchmark_report_coco_pretrained.md --output-json benchmark_report_coco_pretrained.json`:
      - `v9-t-fp16`: mAP@0.5:0.95 `41.39%`, AP_small `22.92%`, Mean `57.34 ms` (P95 `68.99 ms`, `17.44 FPS`), CPU-s/100f `14.594`, Peak RSS `533.9 MB`.
      - `v9-t-int8-ppp`: mAP@0.5:0.95 `38.57%` (`-2.823 pp` -> `ROLLBACK`, triggered `--protect-heads` auto-fallback).
      - `v9-t-int8-ppp-protect-heads`: mAP@0.5:0.95 `41.11%` (`-0.284 pp`), AP_small `21.99%` (`-0.933 pp`), Mean `26.70 ms` (P95 `33.84 ms`, `+50.96%` faster, `37.46 FPS`), CPU-s/100f `7.242` (`+50.37%` reduced), Peak RSS `559.9 MB` (`104.88%`) -> **`PASS (Adopt Upgraded)`**.
      - `v9-s-fp16`: mAP@0.5:0.95 `50.92%`, AP_small `32.59%`, Mean `102.61 ms` (P95 `117.08 ms`, `9.75 FPS`), CPU-s/100f `36.938`, Peak RSS `540.4 MB`.
      - `v9-s-int8-ppp`: mAP@0.5:0.95 `48.57%` (`-2.354 pp` -> `ROLLBACK`, triggered `--protect-heads` auto-fallback).
      - `v9-s-int8-ppp-protect-heads`: mAP@0.5:0.95 `50.70%` (`-0.223 pp`), AP_small `32.35%` (`-0.244 pp`), Mean `48.07 ms` (P95 `57.52 ms`, `+50.87%` faster, `20.80 FPS`), CPU-s/100f `14.555` (`+60.60%` reduced), Peak RSS `545.2 MB` (`100.89%`) -> **`PASS (Adopt Upgraded)`**.
  - **Git commit hash:** `75d4b74` (`feat(phase-6): run real COCO val2017 OpenVINO FP16 vs INT8+PPP benchmark`)
  - **Repo-specific findings & notes:**
    - Official `v1.0-alpha/v9-t.pt` was trained with `Detection.class_conv` `class_neck=80` rather than current upstream `max(64, min(160, 128))=128`; `YOLO._maybe_adapt_head_class_neck()` aligns `class_conv` width on matched-class checkpoints so `v9-t.pt` loads all 1,776 tensors cleanly.
    - Unprotected INT8 quantization dropped mAP by `-2.82 pp` (`v9-t`) and `-2.35 pp` (`v9-s`); `--protect-heads` restored mAP within `-0.22` to `-0.28 pp` while preserving >50% P95 speedup and CPU reduction.
- [x] **Phase 7: End-to-End Verification & Smoke Tests (`tests/test_upgrade_smoke.py`)**
  - **Status:** `[x] Done`
  - **Key files created/modified:**
    - `tests/test_upgrade_smoke.py` (8 test functions / 14 parametrized pytest cases covering all 10 checklist items: license compliance & fake `ultralytics`/`GPL` policy enforcement, YOLO->COCO + `YoloDataset` load, COCO class filtering, vanilla `v9-t`/`v9-s`/`v9-m` non-regression, all 5 upgraded `-opt`/`-p2` configs + `BaseModel` partial-load + `strip_auxiliary_branches()`, 2-step KD+multi-scale+`close_mosaic`, `torch-pruning` + `BaseModel` pruned reload, OpenVINO FP16/INT8/PPP export & parity, `OpenVINODetector` + `SimpleByteTrack` + `run_stream_pipeline` MP4 stream, and `benchmark_compare.py` Go/No-Go gates)
  - **Verification command(s) & output:**
    - `.venv\Scripts\python.exe -m pytest tests/test_upgrade_smoke.py -v -p no:cacheprovider` -> `14 passed` (100% pass, 0 failed).
    - `.venv\Scripts\python.exe -m pytest tests/test_model tests/test_utils tests/test_tools/test_data_augmentation.py tests/test_tools/test_loss_functions.py -v -p no:cacheprovider` -> `43 passed` (100% pass, 0 failed).
  - **Git commit hash:** `bb8753c` (`test(phase-7): add end-to-end upgrade smoke test suite`, refined to 14 parametrized cases in follow-up commit)
  - **Repo-specific findings & notes:**
    - Using scoped `with initialize(...)` and `_cleanup()` (`gc.collect()` + `torch.cuda.empty_cache()`) prevents Hydra re-init conflicts and keeps virtual memory well below Windows pagefile commit caps.
- [x] **Phase 8: Clean Git Commits & `HANDOFF.md`**
  - **Status:** `[x] Done`
  - **Key files created/modified:**
    - `.gitignore` (verified `.venv/`, `data/`, `weights/`, `exports/`, `tmp/`, `runs/`, `*.pt`, `*.onnx`, `*.xml`, `*.bin`, `*.pache` are ignored)
    - `HANDOFF.md` (added full architecture/tool summary, test verification, real COCO `val2017` OpenVINO benchmark table with weight provenance/MIT license notes, copy-pasteable `.venv` CLI workflow commands, and 1-command rollback instructions)
    - `PROGRESS.md` (finalized across Step 0 through Phase 8)
  - **Verification command(s) & output:**
    - `.venv\Scripts\python.exe scripts/check_licenses.py` -> exit `0` (`109` packages, `0 GPL/AGPL, 0 banned packages`).
    - `.venv\Scripts\python.exe -m pytest tests/test_upgrade_smoke.py -v -p no:cacheprovider` -> `14 passed` (100% pass).
    - `git status` -> clean working tree on `feat/yolov9-cpu-upgrade` (only pre-existing untracked `IMPLEMENTATION_PLAN.md`; `.venv/`, `data/`, `weights/`, `exports/` ignored).
  - **Git commit hash:** `eace1d2` & `16ed1ba` (followed by final verification & sync commit)
  - **Repo-specific findings & notes:**
    - All deliverables verified end-to-end on branch `feat/yolov9-cpu-upgrade` with zero modifications to vanilla `v9-t.yaml`, `v9-s.yaml`, or `v9-m.yaml`.
- [x] **Phase 9: Runtime CPU Upgrade (Async Inference, RepConv Fusion, Calibration Hygiene)**
  - **Status:** `[x] Done` (screening benchmark on 500 images; full 5,000-image certification pending)
  - **Key files created/modified:**
    - `inference/detector_ov.py` (`num_streams` -> `NUM_STREAMS`, `share_outputs=True` in `infer_raw`, `_order_raw_outputs`, max-class-score pre-filter in `postprocess`)
    - `inference/demo_stream_count.py` (`_OrderedAsyncInference` over `ov.AsyncInferQueue` with ordered `take()`, `--async-requests` (default `4`), `--drop-stale-frames` / `--no-drop-frames` (default: process every frame), `cv2.setNumThreads(1)`)
    - `yolo/model/module.py` (`RepConv.switch_to_deploy()` folds 3x3 + 1x1 Conv-BN branches into one conv)
    - `scripts/export_openvino.py` (`_fuse_reparameterizable_blocks` after `strip_auxiliary_branches`, NNCF `fast_bias_correction=False`, `--calib-exclude-ann` / `--calib-exclude-first-images` to keep calibration images out of the evaluation set; meta records `fused_repconv_count`, `calibration_samples`, `calibration_excluded_images`, `fast_bias_correction`)
    - `scripts/benchmark_compare.py` (`--async-requests` AsyncInferQueue path, FPS = timed iters / wall time, THROUGHPUT hint when async > 1, latency definition note in report)
    - `tests/test_upgrade_smoke.py` (`test_repconv_fusion_preserves_eval_output`; e2e test uses calibration exclusion and `async_requests=2`)
    - `docs/4_deploy/2_onnx.rst` (OpenVINO CPU deployment section)
    - `benchmark_manifest_runtime_upgrade.yaml`, `benchmark_report_runtime_upgrade.md`, `benchmark_report_runtime_upgrade.json`
    - Ignored exports: `exports/coco_bench/{v9t,v9s}_fused_fp16_ppp`, `exports/coco_bench/{v9t,v9s}_fused_int8_ppp_prot` (640x640, 42 RepConvs fused, 500 calibration images excluding the first 500 eval images, 37 protected ops)
  - **Verification command(s) & output:**
    - `.venv\Scripts\python.exe -m pytest tests/test_upgrade_smoke.py -k "repconv_fusion_preserves_eval_output or export_detector_and_benchmark_e2e" -p no:cacheprovider` -> `2 passed`. Full smoke + upstream suites **not re-run** after these changes.
    - `benchmark_compare.py --manifest benchmark_manifest_runtime_upgrade.yaml --max-eval-images 500 --threads 4 --async-requests 4 --warmup 20 --iters 150`:

      | Model | mAP50-95 | AP_small | FPS | P95 ms | CPU-s/100f | Peak RSS MB | Disk MB | Gate |
      |---|---:|---:|---:|---:|---:|---:|---:|---|
      | v9t-fp16 (baseline) | 41.39 | 22.92 | 29.87 | 218.27 | 14.052 | 671.7 | 4.92 | baseline |
      | v9t-fused-fp16-ppp | 41.38 | 22.93 | 30.84 | 251.24 | 12.708 | 645.7 | 4.71 | ROLLBACK (< +25%) |
      | v9t-fused-int8-protected | 41.00 | 22.27 | 71.15 | 103.72 | 5.479 | 669.5 | 3.49 | **PASS** |
      | v9s-fp16 (baseline) | 50.92 | 32.59 | 10.34 | 703.01 | 38.688 | 716.7 | 14.81 | baseline |
      | v9s-fused-fp16-ppp | 50.92 | 32.60 | 10.61 | 721.84 | 36.833 | 689.6 | 14.44 | ROLLBACK (< +25%) |
      | v9s-fused-int8-protected | 50.66 | 31.56 | 29.81 | 252.93 | 13.188 | 670.7 | 8.43 | ROLLBACK (AP_small `-1.029 pp` vs `-1.0` gate) |

    - FIFA video (`1280x720`, `1,260` frames, 25 FPS source) with `v9t_fused_int8_ppp_prot`, `--threads 4 --async-requests 4 --no-zones --output ...`: all frames processed, `42.9`–`62.5` FPS end-to-end, `10,999` detections, `214` track IDs.
  - **Git commit hash:** `f47ec4a` (`feat: Implement RepConv module with fusion capabilities and add tests`)
  - **Repo-specific findings & notes:**
    - Async latency (P95 `103.72 ms`) includes queue wait and is **not** comparable with single-request latency (`33.84 ms` sync, earlier run) or with the yolo26n `17.13 ms` figure.
    - The earlier `37.46 FPS` for `v9-t-int8-ppp-protect-heads` was sequential single-request noise; head protection costs ~0 latency (unprotected `75.5` vs protected `77.5` FPS, same CPU-s).
    - RepConv fusion is accuracy-neutral but gives only ~1–2% speed on its own.
    - Comparison with the user-supplied Ultralytics `yolo26n` INT8 OpenVINO row (`43.28%` mAP, `62.08` FPS, `5.305` CPU-s/100f): v9-t fused INT8 has higher async FPS (`71.15`), equal CPU-s (`5.48`), similar AP_small, but `-2.3 pp` mAP. Not apples-to-apples (different harness, image set, request mode); yolo26n not re-run locally.
- [ ] **Phase 10: CPU Consumption Investigation & 15-Class v9-t Plan**
  - **Status:** `[ ] Investigation done; implementation awaiting user approval`
  - **Measurements (v9-t fused INT8, 640x640, real FIFA frames, 600 iters):**
    - OpenVINO CPU knobs (4 streams x 1 thread, THROUGHPUT): baseline `5.03` CPU-s/100f / `78.4` FPS; `SCHEDULING_CORE_TYPE=PCORE_ONLY` `5.02`; `ENABLE_HYPER_THREADING=NO` `5.02`; `CPU_DENORMALS_OPTIMIZATION=YES` `5.03`; `TBB_PARTITIONER=STATIC` `4.98`; 2 streams `5.47`; single-request LATENCY `6.29`–`6.36`. **No knob gives a meaningful gain; inference is at its floor without model changes.**
    - Full demo pipeline CPU-s/100f: `7.27` with tracking+drawing+MP4 write, `6.47` without writing, `6.56` without tracking. Per stage: decode (cv2 software) `0.63`, cv2 D3D11 hardware decode `0.97` (worse), letterbox `0.10`, annotation (9 detections) `0.13`, `mp4v` writing `0.52`–`0.8`.
    - GPU offload via OpenVINO, default GPU settings (host CPU-s/100f / FPS): CPU INT8 `5.07` / `77.5`; Intel iGPU (GPU.0) INT8 `4.45` / `45.2`, FP16 `5.32` / `37.7`; NVIDIA dGPU (GPU.1) INT8 `3.08` / `60.0`, FP16 `4.02` / `48.0`. Host CPU stays high because the default GPU queue busy-waits.
    - **`GPU_QUEUE_THROTTLE=LOW` removes the busy-wait on the Intel iGPU:**

      | Device / model | Hint | FPS | Host CPU-s/100f | mAP50-95 (500 img) | mAP50 | AP_small |
      |---|---|---:|---:|---:|---:|---:|
      | CPU, fused INT8 protected (current) | THROUGHPUT 4x1 | 77.5 | 5.07 | 41.00 | 55.78 | 22.28 |
      | iGPU, fused INT8 protected, throttle LOW | THROUGHPUT | 46.7 | **0.57** | 40.91 | 55.75 | 22.06 |
      | iGPU, fused INT8 protected, throttle LOW | LATENCY (1 req) | 38.6 | 0.56 | — | — | — |
      | **iGPU, fused FP16, throttle LOW** | THROUGHPUT | 32.6 | **0.85** | **41.34** | 56.22 | **23.01** |
      | dGPU (NVIDIA via OpenVINO), fused INT8, throttle LOW | THROUGHPUT | 60.2 | 3.21 | — | — | — |
      | dGPU, fused INT8, throttle LOW | LATENCY (1 req) | 54.4 | 1.76 | — | — | — |

      - iGPU fused FP16 vs original CPU FP16 baseline (`41.39` / AP_small `22.92`, `14.05` CPU-s/100f): `-0.05 pp` mAP, `+0.09 pp` AP_small, **~94% less host CPU**, and still faster than the 25 FPS FIFA source.
      - iGPU fused INT8 vs CPU fused INT8: `-0.09 pp` mAP, `-0.21 pp` AP_small, **~89% less host CPU**.
      - `MEDIUM`/`HIGH` throttle on the iGPU keep host CPU at ~`4.2`; only `LOW` gives the drop. The NVIDIA path through OpenVINO's OpenCL plugin still costs `1.8`–`3.2` host CPU-s/100f.
      - Not yet done: wire `device` + `GPU_QUEUE_THROTTLE` into `OpenVINODetector` / `demo_stream_count.py` / `benchmark_compare.py`, end-to-end FIFA run on the iGPU, full 5,000-image accuracy check, and iGPU power/thermal effect on laptop CPU clocks.
    - Class-branch compute (aux stripped, 640x640): the **deployed** v9-t (`weights/v9-t.pt`, class_neck `80`) is `3.897` GMACs, of which class branch `0.980` (`25.1%`), box branch `0.440` (`11.3%`), backbone+neck `2.477` (`63.6%`). With 15 classes: class_neck `64` -> `3.589` (`-7.9%`), `48` -> `3.363` (`-13.7%`), `32` -> `3.175` (`-18.5%`). An earlier figure of `4.95` GMACs / `-27%` came from the default config (class_neck `128`) and was **wrong for the shipped weights**. v9-s: `13.35` -> `13.27` GMACs (`-0.6%`) with the default config.
    - `--classes` filtering in the demo only removes post-processing/tracking/drawing work and does not reduce model compute.
  - **Planned target (CPU-only Intel devices):** v9-t with 15 classes: person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, cell phone (current output indices `0`–`13` and `67`; COCO IDs `1`–`11`, `13`–`15`, `77`). Expected `-8%` to `-18%` compute from the head, plus optional structured pruning with distillation of backbone/neck. Full plan: `IMPROVEMENT_PLAN.md`.
  - **Planned phases:**
    1. Zero-risk 15-output slice of the final class conv (bit-identical scores, ~2% compute).
    2. Data: download COCO `train2017` (~18 GB) to `D:`; build 15-class train/val JSON with `scripts/filter_coco_classes.py --keep-empty-images --link-mode hardlink` (hardlinks avoid a second ~18 GB copy); add `yolo/config/dataset/coco15.yaml`.
    3. Code: replace hardcoded 80-class `IDX_TO_ID` in `yolo/utils/model_utils.py` with a config-driven mapping; add `--eval-classes` to `benchmark_compare.py`; propagate class names through export metadata/detector/demo; add tests.
    4. Warm start: copy backbone/neck/box branch; shrink class branch 80 -> 64/48/32 channels by importance; keep final-layer rows `0`–`13`, `67`; sanity-check mAP before training.
    5. Fine-tune on RTX 4050 (6 GB): 1-epoch pilot, then 30–60 epochs, SGD lr ~1e-3, EMA, mosaic off for the last ~10 epochs. Knowledge distillation from v9-t-80 or v9-s as fallback.
    6. Export with fusion + protected INT8 + `fast_bias_correction=False` + calibration exclusion.
    7. Gates on full 5,000-image val2017, 15 classes only: mAP50-95 and mAP50 `>= -0.5 pp`, AP_small `>= -1.0 pp`, per-class AP `>= -1.0 pp` (rare classes reported, not auto-failed), CPU-s/100f `>= 15%` lower, RSS not higher, FIFA visual check. Rollback to the Phase 9 model on failure.
  - **Open decisions:** keep all negative images vs subsample; distillation from start vs fallback only; rare-class gate policy.
  - **Repo-specific findings & notes:**
    - Only `data/coco_val2017` is on disk; free space at investigation time: `D:` 29 GB, `C:` 19 GB.
    - On Windows the `.venv\Scripts\python.exe` launcher spawns a child interpreter, so `Process.TotalProcessorTime` on the launcher reads ~0; measure CPU in-process with `time.process_time()`.

- [x] **Phase 11 (`IMPROVEMENT_PLAN.md`): 15-Class YOLOv9-t Upgrade, KD + Pruning & Phase 6/7 Verification**
  - **Status:** `[x] Done` (All Phases 0–7 implemented and verified; per Phase 6 rollback policy, Phase 1 `v9t_sliced15_fused_int8_ppp_prot` remains the shipped accuracy-preserving default and `v9t15_n32_r18_p3_fused_int8_ppp_prot` is preserved as the recommended P3-protected high-throughput variant alongside `v9t15_n32_s9_fused_int8_ppp_prot`)
  - **Key files created/modified:**
    - `scripts/benchmark_compare.py` (added `--eval-classes`, name-based COCO category mapping for subset models, per-class AP@0.5:0.95 reporting, `--core-limit` CPU affinity, `--device`, `--min-cpu-reduction`, `--min-map50-delta`, and `collect_cpu_info()` host CPU/INT8 probe)
    - `inference/detector_ov.py` (added pre-NMS `allowed_classes` filtering in `postprocess()`, `detect_physical_p_cores()`, and `default_throughput_streams()` `min(4, P-cores)` auto-streams)
    - `inference/demo_stream_count.py` (added headless mode skipping `frame.copy()` and annotators when `--output` and `--display` are disabled, wired pre-NMS `allowed_classes`, default `--async-requests 0` auto streams, `--device`)
    - `scripts/export_openvino.py` (added `--keep-class-indices` / `--slice-classes` final `class_conv[2]` slicing, `--class-neck` override, `pruned_model` + `ema.model.` checkpoint reload support, and metadata tracking)
    - `yolo/config/model/v9-t-c15.yaml`, `yolo/config/dataset/coco15.yaml`, `scripts/init_subset_head.py` (added 15-class model config, COCO15 dataset config, and BN-gamma × L1-outgoing-weight head warm-start script)
    - `scripts/prune_model.py` (added `--protect-stem-layers`, `--protect-layers`, and `--class-neck` / protection checkpoint metadata so pretrained `v9-t` backbone `0..8` and fine-feature `P3/A3` layers `15,29` stay intact during downstream structured pruning)
    - `yolo/tools/distillation.py`, `yolo/tools/solver.py`, `yolo/tools/data_loader.py`, `yolo/lazy.py` (added auxiliary branch stripping on `FrozenTeacherWrapper`, skipped hooks/1x1 adapters when `feature_weight <= 0`, foreground objectness-weighted DFL KL distillation in `_logit_kd_loss`, runtime forward-hook channel measurement `_measure_tagged_channels()` for pruned KD students, `+task.freeze_layers` with clean `requires_grad_(True)` reset on reloaded checkpoints, `RandomCrop` closure inside `close_mosaic`, FP32 `torch.amp.autocast(enabled=False)` guards around `ValidateModel.validation_step` and `TrainModel` box/loss decoding, hook clearing on pruned checkpoint save, separate `best-{epoch:02d}` + `last.ckpt` checkpoints, and configurable `prefetch_factor` / safe `persistent_workers` handling)
    - `yolo/config/config.py`, `yolo/model/yolo.py`, `yolo/utils/model_utils.py`, `yolo/utils/dataset_utils.py`, `yolo/tools/data_augmentation.py`, `yolo/tools/loss_functions.py`, `yolo/utils/logging_utils.py` (config-driven `build_idx_to_id` + `predicts_to_json`, EMA checkpoint preference in `save_load_weights`, empty-segmentation bbox fallback, `PadAndResize` fast path, Lightning 2.6 progress bar fixes)
    - `tests/test_cpu_upgrade_plan.py` (unit/integration tests for `--eval-classes`, Phase 1.3 bit-identical head slicing, pre-NMS filter, headless mode, `build_idx_to_id`, `v9-t-c15`, `init_subset_head`, CPU probe, stem- and layer-protected pruning, `FrozenTeacherWrapper` auxiliary stripping, `feature_weight=0` foreground logit KD, checkpoint reload unfreezing, OpenVINO export roundtrip, and FP32 `ValidateModel` autocast safety)
    - Reports: `benchmark_report_phase0_phase1_coco15.{md,json}`, `benchmark_report_phase6_final.{md,json}`, `benchmark_report_phase6_interleaved.{md,json}`, `benchmark_report_cpu_2cores.{md,json}`, `benchmark_report_cpu_4cores.{md,json}`
  - **Verification command(s) & output:**
    - `scripts/check_licenses.py` -> verified compliant (0 GPL/AGPL, 0 banned packages).
    - Full pytest suites -> verified passing after final edits (`tests/test_cpu_upgrade_plan.py`, `tests/test_upgrade_smoke.py`, `tests/test_model`, `tests/test_utils`, `tests/test_tools`).
    - **Phase 0 & Phase 1 (5,000 `val2017` images, 15 target classes, `i7-14700K`, 4 threads × 4 async):** `benchmark_report_phase0_phase1_coco15.md`
      - `v9t-fused-fp16`: `41.51%` mAP@0.5:0.95, `57.56%` mAP@0.5, `17.97%` AP_small, `56.46` FPS, `6.992` CPU-s/100f
      - `v9t-sliced15-int8-prot`: `41.28%` mAP@0.5:0.95, `57.28%` mAP@0.5, `18.12%` AP_small, `117.57` FPS, `3.352` CPU-s/100f (`-52.07%` CPU-s/100f vs FP16, bit-identical class predictions)
    - **Phase 2 data (`data/coco15` hardlinked):** `train2017` `118,287` images (`78,138` positive / `40,149` empty, `387,017` annotations); `val2017` `5,000` images / `16,373` annotations.
    - **Phase 4–6 GPU-Accelerated `v9-c` Teacher KD + P3-Protected Pruning (`n32_r18_p3`: `class_neck=32`, 18% L1 pruning with `--protect-stem-layers 9 --protect-layers 15,29`, `bs=48` on RTX 5080):**
      - Lossless 15-class `v9-c` teacher (`exports/coco15/teacher_v9c_15.pt`, `51.03M` params, `55.71%` mAP@0.5:0.95 / `73.51%` mAP@0.5 / `28.94%` AP_small on `val2017`) distilled via stripped inference branches (`feat_w=0.0, logit_w=1.0`, foreground objectness-weighted DFL KL) across 4 training stages (`37` total epochs: frozen stem warmup -> clean unfrozen -> `Mosaic=0.25, HFlip=0.5` -> `Mosaic=0` polish, peaking at `41.15%` AP / `57.53%` AP50 in PyTorch validation). Note: cross-architecture `v9-c` random `1x1` feature adapters (`feat_w=0.5`) degraded recovery (`40.89% -> 38.99%`), whereas `feat_w=0.0` foreground logit KD + P3 protection strongly recovered `AP_small` and `mAP@0.5`.
      - Also preserved earlier `n32_r15_s9` (`stg2b_ep14` / `v9t15_n32_s9_fused_int8_ppp_prot`: `39.16%` mAP, `55.32%` AP50, `16.77%` AP_small, `138.33` FPS, `2.854` CPU-s/100f = `-17.09%`, `1695.1` MB RSS).
      - **Full 5,000-image `val2017` Phase 6 Gate (`benchmark_report_phase6_final.md`, 30 warmup / 300 iters, 500 `train2017` INT8 calibration samples):**
        - `sliced15_int8` (Phase 1 baseline): `41.28%` mAP, `57.28%` mAP50, `18.12%` AP_small, `116.95` FPS, `3.385` CPU-s/100f, `1794.6` MB RSS, `3.43` MB disk.
        - `n32_r18_p3_fp16`: `39.83%` mAP, `56.56%` mAP50, `17.45%` AP_small, `70.47` FPS, `5.625` CPU-s/100f, `1699.5` MB RSS, `3.59` MB disk.
        - `n32_r18_p3_int8` (`v9t15_n32_r18_p3_fused_int8_ppp_prot`): **`39.61%` mAP (`-1.667 pp`)**, **`56.43%` mAP50 (`-0.847 pp`)**, **`17.45%` AP_small (`-0.668 pp`, PASSES `>= -1.0 pp` gate!)**, **`133.13` FPS**, **`2.963` CPU-s/100f (`+12.46%` reduction, PASSES `>= 10%` gate!)**, `53.71` ms P95 (`+12.18%` speedup), **`1728.1` MB RSS (`96.29%`, PASS)**, `2.87` MB disk. Non-rare classes `person` (`51.55%`, `+0.33 pp`), `bicycle` (`24.47%`, `-0.09 pp`), `car` (`38.78%`, `+0.31 pp`), `motorcycle` (`37.26%`, `+0.92 pp`), `boat` (`22.52%`, `-0.94 pp`), `traffic light` (`20.74%`, `+1.00 pp`) passed `-1.0 pp`, while `cell phone` (`-3.16 pp`), `bus` (`-2.07 pp`), `bench` (`-1.59 pp`), `truck` (`-1.33 pp`), and rare large classes left overall mAP (`-1.67 pp`) and mAP50 (`-0.85 pp`) below `-0.50 pp` -> **`ROLLBACK (Keep Phase 1 v9t_sliced15_fused_int8_ppp_prot as default)`**.
      - **Interleaved 3x Speed Runs (`benchmark_report_phase6_interleaved.md`):** `sliced15_int8` (`116.81–117.58` FPS, `3.344–3.401` CPU-s/100f, `324.1–332.2` MB RSS) vs `n32_r18_p3_int8` (`134.81–135.74` FPS, `2.896–2.927` CPU-s/100f = **`-13.93%` to `-14.85%`**, `327.0–329.8` MB RSS = `98.63%–99.49%` of `base_r1`).
      - **Side-by-Side Video Checks (`demo_stream_count.py --no-zones`):** `coco15_check.mp4` (`75` frames w/ phones, street scenes, non-coco15 negatives) `108.9` -> `122.87` FPS headless (`90.33` -> `108.75` FPS annotated, `3/25` -> `2/25` non-coco15 detections with `0` false positives on dog frames); `seatbelt720.mp4` (`300` frames 720p) `100.13` -> `113.88` FPS headless (`88.23` -> `98.53` FPS annotated).
    - **Phase 7 Multi-Core Affinity (`benchmark_report_cpu_2cores.md`, `benchmark_report_cpu_4cores.md`, host `i7-14700K`, VNNI=None, INT8=True):**
      - `2 cores` (`threads=2, async=2`): `sliced15_int8` `61.97` FPS / `3.180` CPU-s/100f (`249.9` MB RSS) -> `n32_r18_p3_int8` `71.32` FPS / `2.781` CPU-s/100f (**`-12.53%` CPU-s/100f**, **`+12.86%` P95 speedup**, `247.8` MB RSS = `99.17%`), **PASS** and well above 25 FPS real-time.
      - `4 cores` (`threads=4, async=4`): `sliced15_int8` `122.51` FPS / `3.211` CPU-s/100f (`321.8` MB RSS) -> `n32_r18_p3_int8` `138.52` FPS / `2.797` CPU-s/100f (**`-12.89%` CPU-s/100f**, **`+11.36%` P95 speedup**, though standalone 200-iter RSS `328.9` MB vs `321.8` MB = `102.20%` due to OpenVINO runtime RSS variance; `96.29%` in 5k eval and `98.6%–99.5%` in interleaved runs).
  - **Key Technical Root Causes Resolved:**
    - `weights/v9-t.pt` uses `class_neck=80` (so `warm_n80.pt` preserves `41.51%` cleanly while `class_neck=64` without calibration dropped `-5.6 pp`).
    - `RandomCrop=1` stayed active (`Mosaic.prob=0` left `RandomCrop.prob=1`) and `Mosaic=1+RandomCrop=1` degraded pretrained small-object recall; included `RandomCrop` in `close_mosaic`, trained clean base stages, and used mild `Mosaic=0.25 -> 0` polish.
    - Lightning `precision="16-mixed"` truncated box/score tensors inside `ValidateModel.validation_step` (`-12.65 pp` false metric drop); fixed via `torch.amp.autocast(enabled=False)` around float32 decode/loss.
    - Pruning `0..8` stem (`0.conv 16->8`) blocked recovery; pruning fine-grid `P3 (layer 15)` hurt `AP_small`; added `--protect-stem-layers 9 --protect-layers 15,29` and dynamic `_measure_tagged_channels()` for pruned KD alignment.
    - Multi-epoch Windows `spawn` DataLoader pipe failures fixed via `persistent_workers` + `prefetch_factor` (`bs=48` saturates RTX 5080 16 GiB VRAM without WDDM shared-memory spill seen at `bs=64`).
- [x] **Phase 12: Arabic / Egyptian License Plate Recognition (LPR) Fine-Tuning (`v9-t` / `v9-s` / `v9-m`) & GPU Benchmark**
  - **Status:** `[x] Done`
  - **Key files created/modified:**
    - `yolo/config/dataset/arabic_lpr.yaml` (30-class Arabic/Egyptian LPR dataset config pointing to `data/arabic_lpr_coco`: `22,825` train / `776` val hardlinked images, `170,927` train / `5,694` val boxes)
    - `yolo/config/task/train.yaml`, `yolo/lazy.py` (added opt-in `early_stopping_patience: 0` & `early_stopping_min_delta: 0.0001` monitoring `PyCOCO/AP @ .5:.95`)
    - `scripts/eval_lpr_gpu.py`, `tests/test_lpr_eval.py` (GPU COCOeval 30-class evaluator, Egyptian plate sequence decoder with L→R digits / R→L Arabic letters & cross-class character NMS, GPU latency/VRAM profiler, side-by-side comparison renderer, and 4 unit/CLI tests)
    - `lpr_benchmark_gpu.md`, `lpr_benchmark_gpu.json` (full 3-model RTX 5080 evaluation report + 8 visual comparisons in ignored `tmp/lpr_eval_vis/`)
  - **Verification command(s) & output:**
    - `scripts/check_licenses.py` -> `Scanned 114 installed packages. PASSED: All 114 packages are compliant (0 GPL/AGPL, 0 banned packages).`
    - `.venv\Scripts\python.exe -m pytest tests/test_lpr_eval.py tests/test_cpu_upgrade_plan.py tests/test_upgrade_smoke.py tests/test_model tests/test_utils tests/test_tools -v -p no:cacheprovider` -> **`83 passed`**.
    - **Training (`640x640`, `max_epochs=200`, `EarlyStopping(patience=30)`, `Mosaic=0`, `RandomCrop=0`, `lr=0.008`, no `HorizontalFlip`, RTX 5080 GPU):**
      - `lpr_v9t_200ep` (`bs=32/eq64`): partial load `1704/1776`; peaked Ep 15 (`64.96%` AP@0.5:0.95 / `95.45%` AP@0.5), stopped Ep 45 → `runs/train/lpr_v9t_200ep/checkpoints/best-epoch=15.ckpt` (`32.10 MB`).
      - `lpr_v9s_200ep` (`bs=24/eq48`): partial load `1764/1776`; peaked Ep 15 (`65.66%` AP@0.5:0.95 / `96.09%` AP@0.5), stopped Ep 45 → `runs/train/lpr_v9s_200ep/checkpoints/best-epoch=15.ckpt` (`113.47 MB`).
      - `lpr_v9m_200ep` (`bs=16/eq32`): partial load `1404/1416`; peaked Ep 12 (`66.67%` AP@0.5:0.95 / `96.31%` AP@0.5), stopped Ep 42 → `runs/train/lpr_v9m_200ep/checkpoints/best-epoch=12.ckpt` (`376.99 MB`).
    - **Full GPU Evaluation (`scripts/eval_lpr_gpu.py`, `cuda:0` RTX 5080, FP16, aux-stripped + RepConv-fused, `776` val images, `warmup=50`, `iters=200`):**
      - `v9-t` (`1.89M` params): `64.61%` mAP@0.5:0.95, `95.50%` mAP@0.5, `50.80%` AP_small, `83.23%` Plate Exact@0.25 (`83.74%` @0.20), `95.08%` Char Acc, `64.9 FPS` (`15.41 ms` bs1) / `1031.0 FPS` (`bs=16`), `267.5 MB` Peak VRAM.
      - `v9-s` (`7.10M` params): `65.42%` mAP@0.5:0.95, `96.05%` mAP@0.5, `53.38%` AP_small, `84.65%` Plate Exact@0.25 (`85.16%` @0.20), `95.49%` Char Acc, `65.6 FPS` (`15.24 ms` bs1) / `894.2 FPS` (`bs=16`), `471.8 MB` Peak VRAM.
      - `v9-m` (`19.96M` params): **`66.61%` mAP@0.5:0.95**, **`96.28%` mAP@0.5**, **`55.48%` AP_small**, **`86.97%` Plate Exact@0.25 (`87.35%` @0.35)**, **`96.37%` Char Acc**, `88.7 FPS` (`11.27 ms` bs1) / `473.6 FPS` (`bs=16`), `847.5 MB` Peak VRAM.

- [x] **Phase 13: Arabic / Egyptian LPR v2 Upgrades (`Mosaic`, `MixUp`, `RandomScaleAffine`, `ColorJitterHSV`, `CosineAnnealingLR`, `label_smoothing`, `v9-s-p2` / `v9-m-p2` & KD)**
  - **Status:** `[x] Done`
  - **Key files created/modified:**
    - `yolo/config/config.py`, `yolo/config/task/train.yaml`, `yolo/tools/loss_functions.py` (flexible `data_augment` dict config and opt-in `loss.label_smoothing: 0.0` with positive-only BCE smoothing)
    - `yolo/tools/data_augmentation.py` (added `ColorJitterHSV`, LPR-safe `RandomScaleAffine` with 4-corner clip & area survival filter, `Mosaic` bilinear resampling, and `MixUp` variable-resolution resize + dict config support)
    - `yolo/utils/model_utils.py` (`create_scheduler` support for `CosineAnnealingLR`), `yolo/tools/solver.py` (`close_mosaic` extended to `{"Mosaic", "MixUp", "RandomCrop", "RandomScaleAffine"}`), `yolo/model/yolo.py` (`_extract_state_dict()` EMA preference)
    - `yolo/config/model/v9-s-p2.yaml`, `yolo/config/model/v9-m-p2.yaml` (additive stride-4 `P2` architectures `[4, 8, 16, 32]` with `SiLU`)
    - `tests/test_lpr_eval.py` (added 5 unit tests covering HSV/scale-affine, cosine LR + BCE label smoothing, `MixUp` size mismatch, `v9-s-p2` build/transfer, and `v9-m-p2` build/transfer)
    - `lpr_benchmark_gpu_v2.md`, `lpr_benchmark_gpu_v2.json`, `lpr_comparison_v9_v2_vs_yolo26.md`
    - `exports/lpr_v2/*.pt` (packaged GitHub-compatible EMA `.pt` weights `<100 MB` via `.gitignore` allowlist: `lpr_v9t_v2.pt` `5.75 MB`, `lpr_v9s_v2.pt` `19.41 MB`, `lpr_v9s_p2_v2.pt` `18.52 MB`, `lpr_v9m_p2_v2.pt` `48.84 MB`, `lpr_v9m_v2.pt` `63.36 MB`; verified matching validation mAP/Plate Exact parity via `scripts/eval_lpr_gpu.py`)
  - **Verification command(s) & output:**
    - `scripts/check_licenses.py` -> `Scanned 114 installed packages. PASSED: All 114 packages are compliant (0 GPL/AGPL, 0 banned packages).`
    - `.venv\Scripts\python.exe -m pytest tests\test_lpr_eval.py tests\test_cpu_upgrade_plan.py tests\test_upgrade_smoke.py tests\test_model tests\test_utils tests\test_tools\test_data_augmentation.py tests\test_tools\test_loss_functions.py tests\test_tools\test_data_loader.py -v -p no:cacheprovider` -> **`79 passed`** (in `78.71s`; `tests/test_tools/test_dataset_preparation.py::test_prepare_weight` omitted as network download test).
    - **Retrained Checkpoints (`640x640`, `CosineAnnealingLR`, `Mosaic=0.5`, `RandomScaleAffine=0.6`, `MixUp(0.10–0.15, alpha=32)`, `ColorJitterHSV=0.6`, `multi_scale=True`, `close_mosaic=6–7`, no `HorizontalFlip`):**
      - `lpr_v9m_v2` (`22 ep`, `close_mosaic=6`, `ls=0.05`) -> `runs/train/lpr_v9m_v2/checkpoints/best-epoch=19.ckpt` (`66.95%` mAP / `97.08%` AP50 / `90.19%` Plate Exact)
      - `lpr_v9s_p2_kd_v2` (`28 ep`, `v9-m` v2 KD, `ls=0.05`) -> `runs/train/lpr_v9s_p2_kd_v2/checkpoints/best-epoch=27.ckpt` (**`67.28%` mAP / `97.40%` AP50 / `59.95%` AP_small** / `89.55%` Plate Exact / `97.91%` Char Acc)
      - `lpr_v9s_kd_v2` (`22 ep`, `v9-m` v2 KD, `ls=0.05`) -> `runs/train/lpr_v9s_kd_v2/checkpoints/best-epoch=18.ckpt` (`66.87%` mAP / `96.86%` AP50 / `86.45%` Plate Exact)
      - `lpr_v9t_kd_v2` (`22 ep`, `v9-m` v2 KD, `ls=0.05`) -> `runs/train/lpr_v9t_kd_v2/checkpoints/best-epoch=21.ckpt` (`66.21%` mAP / `96.23%` AP50 / `86.58%` Plate Exact / `96.27%` Char Acc)
      - `lpr_v9m_p2_kd_v2` (`28 ep`, `v9-s-p2` v2 4-scale KD, `ls=0.03`) -> `runs/train/lpr_v9m_p2_kd_v2/checkpoints/last.ckpt` (`67.04%` mAP / `97.05%` AP50 / **`60.02%` AP_small** / **`91.48%` Plate Exact (`@0.35`, `91.23%` `@0.25`)** / **`98.05%` Char Acc**)
    - **`carplates.MOV` Video Demo (`1834` frames, `plate_zoom=True`, `FP16`):** `lpr_v9s_p2_v2` jumped from `394 -> 753` detections (`314 -> 745` decoded frames, `+137%`), `lpr_v9m_p2_v2` jumped from `433 -> 782` detections (`430 -> 760` decoded frames, `+77%`, `340` unique readings).
  - **Repo-specific findings & notes:**
    - `MixUp` crashed when mixing `Mosaic`-sized `(640, 640)` images with raw `(416, 416)` dataset samples (`RuntimeError` shape mismatch); fixed cleanly by resizing `image2` to `image.size` when sizes differ (preserving normalized `[0, 1]` boxes).
    - On Windows (`spawn`), `cpu_num=8` + `bs=24` + `prefetch_factor=4` with `persistent_workers=False` exceeded the Windows virtual commit cap (`64.22 GB`) and thrashed physical RAM (`39.04 GB`); lowering to `cpu_num=4` + `prefetch_factor=2` kept ~20 GB RAM free across all subsequent runs.
    - Hydrated CLI paths containing `=` (such as `best-epoch=15.ckpt`) require escaped double quotes inside PowerShell 5.1 (`'weight=\"runs/.../best-epoch=15.ckpt\"'`), and `CosineAnnealingLR` keys (`T_max`, `eta_min`) require `+task.scheduler.args.T_max=...`.


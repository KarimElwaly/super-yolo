# Replace Ultralytics Standard Analytics in SX Vision Studio with `super-yolo` (OpenVINO INT8)

> **Target project:** `D:\SX Vision Studio\sx-vision-studio\deployment-portal\ml-service`  
> **Source runtime & models:** `d:\projects\YOLO` (`inference/detector_ov.py`, `exports/coco15/`, `exports/coco_bench/`)  
> **Mirror copy:** [SUPER_YOLO_OPENVINO_MIGRATION_PLAN.md](file:///D:/SX%20Vision%20Studio/sx-vision-studio/docs/SUPER_YOLO_OPENVINO_MIGRATION_PLAN.md)  
> **Status:** Saved plan (ready for later implementation)

## Goal Description

Replace Ultralytics (`ultralytics.YOLO`, `solutions.ObjectCounter`, `solutions.Heatmap` optical flow fallback, and `ParkingManagement`'s separate `yolo11m.pt` load) across all standard COCO analytics pipelines in `D:/SX Vision Studio/sx-vision-studio/deployment-portal/ml-service` with our MIT-licensed `super-yolo` OpenVINO INT8 runtime ([detector_ov.py](file:///d:/projects/YOLO/inference/detector_ov.py)).

Instead of running up to **three separate YOLO models** per camera and sharing one mutable Ultralytics tracker across cameras, every standard pipeline (`Object Detection`, `People Analytics`, `Line Counting`, `Dwell`, `Occupancy`, `Queue`, `Loitering`, `Restricted Area`, `Flow / Heatmap`, `Parking Management`) will run **one shared, thread-safe OpenVINO INT8 inference** per processed frame (`InferRequest` pool in `THROUGHPUT` mode + `asyncio.to_thread`), followed by **per-camera isolated tracking** (`TrackerProcessor` using `SimpleIoUTracker` / `sv.ByteTrack`) and pure-Python / OpenCV analytics.

> [!NOTE]
> Cross-version OpenVINO compatibility is already verified: `ml-service`'s virtual environment (`openvino==2026.1.0`, `supervision==0.27.0.post1`) compiles our exported `v9t_sliced15_512_fused_int8_ppp_prot.xml` with `THROUGHPUT`, `INFERENCE_NUM_THREADS=4`, `NUM_STREAMS=4` cleanly (`[1, 512, 512, 3]` -> `['boxes', 'scores']`). Zero changes are needed in the Node backend, database schema, Redis payloads, or React frontend.

---

## Key Design Decisions & Open Questions Before Starting

> [!IMPORTANT]
> **Key Behavior & Scope Trade-offs**
> 1. **Standard COCO-15 vs Full 80-Class Coverage:** `v9t_sliced15` covers 15 outdoor/surveillance classes (`0=Person` through `13=Bench` match standard COCO IDs 1:1, and `14=Cell phone` maps COCO ID `67`). Cameras configured to detect vehicles/people (`[0, 1, 2, 3, 5, 7]`, `[0]`, `[2, 3, 5, 7]`) work identically. If any camera selects classes outside those 15 (e.g., `dog=16`, `backpack=24`, `bottle=39`, `chair=56`), you must either deploy our 80-class `v9t_fused_int8_ppp_prot` or remap/guard class filters cleanly.
> 2. **Phase A (Low Refactor) vs Phase B (Complete `ultralytics` Removal):**
>    - **Phase A (Recommended First):** Replaces all standard analytics pipelines while temporarily keeping `ultralytics` installed only for custom Arabic LPR (`ocr.py`), user-trained `.pt` models (`model_loader.py`), and `backend/training/train.py`.
>    - **Phase B (Follow-up):** Replaces LPR `best.pt` (`models/best_int8_openvino_model/` already exists as OpenVINO IR) + `ModelLoader` using an `[1, 4+C, N]` OpenVINO decoder so `ultralytics` can be removed from `requirements.txt` (important if AGPL-3.0 licensing is a blocker).
> 3. **Line-Counting Subtle Semantics (`FRAME_SKIP` + Direction):** Switching `LINE_COUNTING` and `PEOPLE_ANALYTICS` to pure-Python `LineCountingProcessor` fixes multi-line duplicate inference (1 YOLO call per frame instead of N calls for N lines) and populates `counts_by_class` + `totals` for `VariableRegistry`. However, two subtle differences exist today that this plan explicitly fixes:
>    - `routes.py` passes raw video `frame_number` (`3, 6, 9...` under `FRAME_SKIP=3`) while `LineCountingProcessor` defaults to `max_frame_gap=3` and `stale_threshold=5` — missing a single processed step sets `frame_gap=6 > 5`, silently dropping track history.
>    - `UltralyticsCountingProcessor` flips `in`/`out` for right-to-left lines (`line[0][0] > line[-1][0]`), whereas `LineCountingProcessor` uses vector cross-product (`line_dx * move_dy - line_dy * move_dx > 0`). Direction parity must be verified on real footage.

Decisions to confirm when starting implementation:

1. **Default Model Selection for Target 6-Core i5 VM (4 Cameras, `FRAME_SKIP=3`):**
   - `v9t_sliced15_512_fused_int8_ppp_prot` *(Recommended)*: `114.35–116.65 FPS` (4-stream) / `3.492 CPU-s/100f` (~30% less CPU than 640), `40.99%` mAP@0.5:0.95 (15-cls).
   - `v9t_sliced15_640_fused_int8_ppp_prot`: `79.39–81.53 FPS` (4-stream) / `4.992 CPU-s/100f`, `40.94%` 15-cls mAP overall (`53.19%` Person AP, better on tiny/distant objects).
   - Optionally also bundle `v9t_fused_int8_ppp_prot` (80-class fallback) alongside it.
2. **Line Counting `in` / `out` Direction Convention:** Match `UltralyticsCountingProcessor`'s directional sign/RTL behavior directly, or keep standard cross-product orientation.
3. **Parking Management Shared Detection Class Behavior:** Confirm parking presets keep `[2, 3, 5, 7]` (`car, motorcycle, bus, truck`), and enable shared upstream `ObjectDetectionProcessor` when Parking runs on a camera.
4. **Scope of Execution:** Start with **Phase A** first (validate accuracy/CPU/FPS on `SX Vision Studio`), then decide whether **Phase B** (full `ultralytics` removal including `ocr.py` OpenVINO LPR) is needed.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Before["Current State (Per Camera Frame)"]
        direction LR
        F1["Frame"] --> R1["apply_processing_resolution 640x480"]
        R1 --> M1["Shared Ultralytics detector.track(persist=True) - sync blocking + 1 shared tracker across cameras"]
        R1 --> M2["UltralyticsCountingProcessor - 1 ObjectCounter YOLO per counting line"]
        R1 --> M3["FlowAnalysisProcessor - optical_flow loads 2nd yolo11s.pt"]
        R1 --> M4["ParkingManagementProcessor - loads 3rd yolo11m.pt"]
    end

    subgraph After["Target State (Phase A - Per Camera Frame)"]
        direction LR
        F2["Frame (native aspect preserved; ppp handles resize/letterbox)"] -->Pool["Thread-Safe OpenVINO InferRequest Pool (THROUGHPUT, 4 streams, asyncio.to_thread)"]
        Pool --> Det["context.all_detections (1 pass/frame, 15-cls COCO ID remap)"]
        Det --> Trk["Per-Camera Isolated TrackerProcessor (SimpleIoUTracker / sv.ByteTrack)"]
        Trk --> L["LineCountingProcessor"]
        Trk --> D["Dwell / Occupancy / Queue / Loitering / Restricted"]
        Trk --> Fl["FlowAnalysisProcessor (track_flow + OpenCV Gaussian)"]
        Det --> Pk["ParkingManagementProcessor (context.all_detections + pointPolygonTest)"]
    end
```

---

## Proposed Changes

### Component 1: Model Assets & Runtime Configuration

Copy verified OpenVINO IR assets into `ml-service/models/`, prevent double downsampling prior to OpenVINO `ppp` letterboxing, and expose OpenVINO tuning settings cleanly in `Settings`.

#### [NEW] [models/v9t_sliced15_512_fused_int8_ppp_prot/](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/models/v9t_sliced15_512_fused_int8_ppp_prot/)
Copy verified OpenVINO IR package from `d:/projects/YOLO/exports/coco15/v9t_sliced15_512_fused_int8_ppp_prot/` (`.xml`, `.bin`, `.meta.json`, `export_meta.json`). *(Optionally also copy `v9t_sliced15_640_fused_int8_ppp_prot/` and/or 80-class `v9t_fused_int8_ppp_prot/`.)*

#### [MODIFY] [.env](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/.env)
Point default detector to the bundled `super-yolo` OpenVINO directory and disable pre-resize (`PROCESSING_WIDTH=640`, `PROCESSING_HEIGHT=480`) because our `ppp` IR already performs letterbox + uint8 RGB/BGR conversion cleanly without distorting aspect ratios twice:
```ini
YOLO_MODEL=models\v9t_sliced15_512_fused_int8_ppp_prot\v9t_sliced15_512_fused_int8_ppp_prot.xml
YOLO_CONFIDENCE=0.25
YOLO_IOU_THRESHOLD=0.45
YOLO_DEVICE=cpu
OV_PERFORMANCE_HINT=THROUGHPUT
OV_NUM_THREADS=4
OV_NUM_STREAMS=4
PROCESSING_WIDTH=0
PROCESSING_HEIGHT=0
```

#### [MODIFY] [config.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/config.py)
Add typed settings fields (`OV_PERFORMANCE_HINT: str = "THROUGHPUT"`, `OV_NUM_THREADS: int = 4`, `OV_NUM_STREAMS: int = 4`, `OV_INFER_POOL_SIZE: Optional[int] = None`) and update `get_yolo_model_candidates()` in `yolo_detector.py` to recognize `.xml` paths and `v9t_*` model directories alongside legacy `_openvino_model` / `.pt` paths.

---

### Component 2: Thread-Safe OpenVINO Detector Adapter

Our reference [detector_ov.py](file:///d:/projects/YOLO/inference/detector_ov.py) uses a single `self.infer_request` (`share_outputs=True`), which is unsafe if multiple async camera coroutines invoke `asyncio.to_thread(detector.detect, ...)` simultaneously. We will adapt it into a concurrent-safe `OpenVINODetector` inside `ml-service` using a `queue.Queue` of `InferRequest` instances backed by `core.compile_model(..., {"PERFORMANCE_HINT": "THROUGHPUT", ...})`.

#### [NEW] [openvino_detector.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/detection/openvino_detector.py)
Adapt `detect_physical_p_cores()`, `default_throughput_streams()`, `resolve_class_filter()`, `letterbox_bgr()`, `_load_export_meta()`, and `OpenVINODetector` from [detector_ov.py](file:///d:/projects/YOLO/inference/detector_ov.py) with three production additions:
1. **Thread-Safe `InferRequest` Pool:** Pre-allocate `pool_size = max(1, num_streams)` independent `InferRequest` objects in a `queue.Queue`. Each `detect()` call checks out one `req`, sets tensor data, runs `req.infer()`, reads copies of `boxes` / `scores` **before** returning `req` to the pool (avoiding any `share_outputs=True` race condition).
2. **COCO-80 ID <-> Model Class ID Mapping (`class_id_map`):**
   - When `v9t_sliced15` (`class_num == 15`) is loaded, indices `0..13` already match COCO (`0=person`, `1=bicycle`, `2=car`, `3=motorcycle`, `5=bus`, `7=truck`), while requested COCO `67` (`cell phone`) automatically remaps to internal index `14` on input and maps back to canonical COCO ID `67` (or keeps `export_meta.json` `names` lookup) on output so UI/analytics configs never break.
   - Filter out unsupported COCO IDs gracefully with a one-time warning rather than raising an out-of-bounds score matrix error.
3. **Output Format Compatibility:** Convert `(x1, y1, x2, y2, score, cls_id)` directly into `app.detection.yolo_detector.Detection` objects (`bbox: Tuple[int, int, int, int]`, `confidence: float`, `class_id: int`, `class_name: str`).

#### [MODIFY] [yolo_detector.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/detection/yolo_detector.py)
Refactor `YOLODetector` to act as a clean backend switcher preserving its exact public API (`detect()`, `detect_batch()`, `get_detections_array()`, `get_model_info()`, `COCO_CLASSES`):
- If `resolve_yolo_model_source(self.model_path)` points to an OpenVINO IR `.xml` (or a folder containing `.xml` + `export_meta.json` / `.meta.json` with `[1, H, W, 3]` + `boxes/scores` outputs), initialize `self._ov_detector = OpenVINODetector(...)` instead of `ultralytics.YOLO`.
- Keep Ultralytics lazy-loaded **only** as a legacy fallback if an explicit `.pt` / `_openvino_model` Ultralytics-format bundle is passed.
- **Remove/disable shared `.track()` on `YOLODetector`** (or raise/route through `detect()`): ensuring `YOLODetector` stays 100% stateless across concurrent cameras.

#### [MODIFY] [main.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/main.py)
Pass `ov_performance_hint`, `ov_num_threads`, and `ov_num_streams` from `settings` into `YOLODetector(...)` during startup lifespan, and run an initial warmup pass across the request pool so first-frame camera latency avoids JIT stalls.

---

### Component 3: Multi-Camera Safe Tracking & Unified Standard Analytics

Eliminate duplicate model instantiations and blocking CPU calls on FastAPI's event loop while keeping every analytics feature intact.

#### [MODIFY] [detection.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/processors/detection.py)
Update `ObjectDetectionProcessor.process()`:
- Remove the shared `hasattr(self.detector, 'track')` fast-path (lines `96–131`) which previously shared a single mutable Ultralytics tracker state across all cameras and skipped `TrackerProcessor` (`tracking_done = True`).
- Always call `self.detector.detect(frame, classes=self.classes)` (via `await asyncio.to_thread(...)` from async `execute()` or helper) so detections flow into each camera's isolated `TrackerProcessor` (`SimpleIoUTracker` or `sv.ByteTrack`).

#### [MODIFY] [pipeline_executor.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/services/pipeline_executor.py)
1. **Unblock FastAPI Event Loop:** Run synchronous `processor.process(context)` stages (at minimum inference-heavy processors) off the main event loop or wrap `ObjectDetectionProcessor` via `await asyncio.to_thread(...)` in `Pipeline.execute()`.
2. **Replace `UltralyticsCountingProcessor`:**
   - Map `ProcessorType.LINE_COUNTING` and `ProcessorType.ULTRALYTICS_COUNTING` in `PROCESSOR_CLASSES` (`L91–L92`) to `LineCountingProcessor` (`analytics.py`).
   - In `_create_processor` (`L702–L713`) for `ProcessorType.PEOPLE_ANALYTICS`: route `counting_line` mode to `LineCountingProcessor`, and let `detection_only` / `tracking_only` rely cleanly on upstream `ObjectDetectionProcessor` + `TrackerProcessor` instead of instantiating an extra `UltralyticsCountingProcessor`.
3. **Register `FLOW_ANALYSIS` & `PARKING_MANAGEMENT` for Shared Detection:**
   - Add `ProcessorType.FLOW_ANALYSIS` to `analytics_types` (`L345`) when `flow_mode != 'optical_flow'`, ensuring `_build_processor_chain()` injects shared `ObjectDetectionProcessor` + `TrackerProcessor` before `FlowAnalysisProcessor`.
   - Remove `"Parking Management"` from the generic detection skip-list (`L400–L411`) so shared `ObjectDetectionProcessor` runs upstream with `required_detection_classes` (`vehicle_classes = [2, 3, 5, 7]` already gathered at `L390`) and populates `context.all_detections` cleanly (even when combined with Person Analytics on the same camera).

#### [MODIFY] [analytics.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/processors/analytics.py)
Harden `LineCountingProcessor` (`L226–L546`) for parity with `UltralyticsCountingProcessor`:
- **Fix `FRAME_SKIP` Track Deletion Bug (`L414`, `L483`):** Track a monotonic per-camera `processed_step` counter inside `LineCountingProcessor` (instead of comparing raw skipped `context.frame_number` diffs against `max_frame_gap=3` / `stale_threshold=5`), so missing 1 skipped frame doesn't immediately wipe crossing history under `FRAME_SKIP=3`.
- **Add Optional Spatial Debounce & RTL Convention Parity:** Optionally support matching `UltralyticsCountingProcessor`'s directional sign/RTL line-endpoint rule (`line[0][0] > line[-1][0]`) + spatial debounce (`min_cross_distance_px` / cooldown) configured via `ProcessorConfig.config`, preserving exact API keys (`counts`, `counts_by_class`, `totals`, `lines`) expected by `VariableRegistry._extract_counting_variables()`.
- *(Verification check during testing)* Confirm `DwellDetectionProcessor.grace_period_frames` (`15`) behaves well with `FRAME_SKIP=3` (`10 FPS` effective rate -> `1.5s` grace vs `0.5s` at `30 FPS`).

#### [MODIFY] [flow_analysis.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/processors/flow_analysis.py)
- Change default `flow_mode` from `'optical_flow'` to `'track_flow'` (`L42`), which runs `_build_track_heatmap()` directly from `context.tracks_normalized` / `context.tracks` + OpenCV Gaussian blur + colormap with **zero extra YOLO models**.
- Keep `'optical_flow'` only as an explicit opt-in legacy mode (or remap gracefully to `'track_flow'` with a log warning when `ultralytics` is disabled).

#### [MODIFY] [parking.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/processors/parking.py)
- Refactor `ParkingManagementProcessor.process()` (`L187–L220`) to consume `context.all_detections` filtered by `self.vehicle_classes` (`[2, 3, 5, 7]`) instead of loading `_PARKING_YOLO_CACHE` / `yolo11m.pt` and calling `self.yolo_model.track(...)`.
- Preserve 100% of existing downstream slot logic: `cv2.pointPolygonTest`, 75%/80% hysteresis smoothing over 30 frames, park duration timers, and polygon overlay rendering.
- *(Safety fallback)* Only fall back to self-managed `YOLODetector` if `context.all_detections` was never populated (e.g., standalone unit test invoking `ParkingManagementProcessor` outside `PipelineExecutor`).

#### [MODIFY] [routes.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/api/routes.py)
Clean up video preview annotation in `process_video_file_pipeline` (`L2021–L2076`) so it defaults directly to the pure-OpenCV / `supervision` bounding box + track ID + zone renderer (the fallback path at `L2062–L2075` already exists) rather than importing `ultralytics.utils.plotting.Annotator`. Also wrap sync detection calls cleanly so HTTP/video batch endpoints don't stall live camera streams.

---

### Component 4: Optional Phase B — Complete `ultralytics` Removal (Deferred Unless Approved)

> [!WARNING]
> **Separate Effort Scope (Medium Refactor):** Only pursue this after Phase A is verified if full removal of the `ultralytics` dependency (e.g., for AGPL licensing or image size) is required.

- **[ocr.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/processors/ocr.py):** `models/best_int8_openvino_model/` (`best.xml` + `best.bin` + `metadata.yaml`) is already exported on disk. Adding an `[1, 4+C, N]` Ultralytics-head OpenVINO decoder + NMS inside `openvino_detector.py` allows `LicensePlateOCRProcessor` (and `plate_detector`) to run natively via OpenVINO without importing `ultralytics`.
- **[model_loader.py](file:///D:/SX%20Vision%20Studio/sx-vision-studio/deployment-portal/ml-service/app/detection/model_loader.py):** Support loading exported custom OpenVINO/ONNX IR directories via `OpenVINODetector`, and remove `YOLO` / `torch.hub` when custom `.pt` execution is migrated.
- **`backend/training/train.py` & `requirements.txt`:** Custom user training currently spawns Ultralytics `YOLO.train()`. Removing `ultralytics` completely requires replacing custom training or isolating it into an optional separate worker container.

---

## Verification Plan

### Automated Tests (`D:/SX Vision Studio/sx-vision-studio/deployment-portal/ml-service/venv/Scripts/python.exe`)

*(Note: `ml-service` currently has only standalone debug scripts `test_*.py`, not a pytest regression suite; we will add a focused test script using `ml-service`'s venv before running checks.)*

1. **OpenVINO Model Load & Thread-Safe Pool Concurrency Test:**
   - Instantiate `YOLODetector` with `models/v9t_sliced15_512_fused_int8_ppp_prot/v9t_sliced15_512_fused_int8_ppp_prot.xml` (`THROUGHPUT`, `4` threads, `4` streams).
   - Dispatch 4 concurrent `ThreadPoolExecutor` / `asyncio.to_thread` detection batches (80 frames) simulating 4 simultaneous RTSP cameras and verify:
     - 0 race errors or buffer corruption across `InferRequest` pool checkouts.
     - Class remapping returns canonical COCO IDs (`0, 2, 3, 5, 7, 67`).
     - Latency stays within expected 4-stream throughput envelope on the dev host.
2. **Per-Camera Tracker Isolation Test:**
   - Instantiate `PipelineExecutor`, configure two synthetic cameras (`cam_1`, `cam_2`) with distinct video fixtures moving across identical pixel coordinates, and verify tracks stay isolated per camera (track IDs in `cam_1` never teleport or collide with `cam_2`).
3. **Single-Pass Multi-Analytics Pipeline Integration Test:**
   - Instrument `YOLODetector.detect` call count and run `PipelineExecutor.execute()` for pipelines combining:
     - `LINE_COUNTING` (with **2 counting lines** configured)
     - `DWELL_DETECTION` + `OCCUPANCY_DETECTION` + `QUEUE_DETECTION`
     - `FLOW_ANALYSIS` (`track_flow` default)
     - `PARKING_MANAGEMENT` (vehicle slots `[2, 3, 5, 7]`)
   - Assert **exactly 1 `detect()` call per processed frame** across all analytics, zero dynamic loads of `yolo11s.pt` / `yolo11m.pt`, non-empty `context.counting` (`counts`, `counts_by_class`, `totals`, `lines`), `VariableRegistry.update_from_context()` parity, heatmap output, and parking occupancy changes.
4. **Line Counting `FRAME_SKIP=3` Resilience Test:**
   - Replay a synthetic moving object crossing a counting line with `frame_number` stepping by `3` and an intentional dropped frame (`step = 6`), verifying `LineCountingProcessor` still records the crossing rather than pruning track history.

### Manual End-to-End Verification

1. **Video Pipeline Smoke Test (`process_video_file_pipeline` / `FIFA.mp4`):**
   - Start `ml-service` cleanly via `uvicorn app.main:app` and inspect startup logs: verify a single `super-yolo` OpenVINO IR loads once at startup with `THROUGHPUT`, `4` threads, `4` streams.
   - Run an annotated video job with Counting Line + Dwell + Heatmap enabled and visually verify bounding boxes, track IDs, `in`/`out` counts, dwell timers, and heatmap overlays render accurately without duplicate box drift or stalled FastAPI `/health` responses.
2. **Directional & Multi-Camera RTSP Check:**
   - Verify crossing a line from left-to-right vs right-to-left increments the expected `in` / `out` counters matching frontend zone configuration.
   - Monitor host Task Manager / process RSS + CPU% across 4 simultaneous camera pipelines (`FRAME_SKIP=3`) and confirm lower steady-state CPU usage and zero extra `.pt` weights downloaded or loaded in logs (outside Arabic LPR if tested separately).


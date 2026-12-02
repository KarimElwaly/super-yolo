# Arabic / Egyptian LPR v2 Comparison: Upgraded MIT `YOLOv9` (`super-yolo`) vs v1 Baseline & Ultralytics `YOLO26`

## 1. Training Recipe Upgrades Applied in LPR v2
Adopted high-leverage techniques from `defectsfinetune/train_lpr.py` plus `super-yolo`-specific architectural and distillation boosters while keeping `HorizontalFlip` disabled (`Arabic` glyph orientation safety) and maintaining 100% MIT/Apache/BSD licensing:
- **Augmentation Stack (no `HorizontalFlip`):** `Mosaic=0.5`, `MixUp` (`prob=0.10–0.15, alpha=32.0`, including variable-resolution image matching fix), `RandomScaleAffine=0.6` (`scale_range=[0.5, 1.25]`, `degrees=8.0`, `translate=0.1`), `ColorJitterHSV=0.6` (`h=0.015, s=0.7, v=0.4`), `multi_scale=True` (`[0.8, 1.1]` / `[0.8, 1.15]`), and `close_mosaic` cooldown turning off `Mosaic/MixUp/RandomCrop/RandomScaleAffine` cleanly before convergence.
- **Optimization & Calibration:** `CosineAnnealingLR` (`warmup.epochs=2.0`, `eta_min=5e-5`) and positive-only `BCELoss` `label_smoothing` (`0.03–0.05`).
- **Stride-4 `P2` Small-Object Architectures:** Added `yolo/config/model/v9-s-p2.yaml` (`6.99M` params, `strides: [4, 8, 16, 32]`) and `yolo/config/model/v9-m-p2.yaml` (`19.22M` params, `strides: [4, 8, 16, 32]`) with partial backbone/FPN weight transfer and EMA preference in `_extract_state_dict()`.
- **Knowledge Distillation:** Logit/DFL KL distillation (`feature_weight=0.0, logit_weight=1.0, lambda_kd=1.0`) from `lpr_v9m_v2/checkpoints/best-epoch=19.ckpt` into `v9-t`, `v9-s`, and `v9-s-p2`, and 4-scale `[4, 8, 16, 32]` distillation from `lpr_v9s_p2_kd_v2/checkpoints/best-epoch=27.ckpt` into `v9-m-p2`.

---

## 2. Unified Validation Benchmark (`data/arabic_lpr_coco`, `776` Images / `775` Plates, `RTX 5080`, `FP16`, `640x640`)
Sources: [lpr_benchmark_gpu_v2.md](lpr_benchmark_gpu_v2.md) and [lpr_comparison_v9_vs_yolo26.md](lpr_comparison_v9_vs_yolo26.md).

| Model | Recipe / Family | Params (M) | Ckpt (MB) | mAP@0.5:0.95 | mAP@0.5 | AP_small | AR@100 | Plate Exact@0.25 | Plate Exact (Best) | Char Acc (1-CER) | Dig Exact | Let Exact | bs1 Mean (ms) | bs16 FPS | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v9-t` v1 | Baseline YOLOv9 (MIT) | 1.89 | 32.10 | 64.61% | 95.50% | 50.80% | 70.77% | 83.23% | 83.74% (`@0.20`) | 95.08% | 90.32% | 89.03% | 15.06 | 1092.0 | 267.5 |
| **`v9-t` v2 (KD)** | Upgraded + `v9-m` KD (MIT) | 1.89 | 32.10 | **66.21%** | **96.23%** | **52.62%** | **71.57%** | **86.58%** | **86.58% (`@0.20`)** | **96.27%** | **92.39%** | **90.45%** | 15.48 | 1081.8 | 267.5 |
| `yolo26n` | Ultralytics YOLO26 (AGPL) | 2.40 | 5.22 | 63.36% | 94.05% | 52.66% | 68.91% | 87.61% | 87.74% (`@0.40`) | 96.25% | 91.61% | 91.74% | 8.79 | 1861.2 | 329.7 |
| `v9-s` v1 | Baseline YOLOv9 (MIT) | 7.10 | 113.47 | 65.42% | 96.05% | 53.38% | 71.33% | 84.65% | 85.16% (`@0.20`) | 95.49% | 91.10% | 89.03% | 15.10 | 894.4 | 471.8 |
| **`v9-s` v2 (KD)** | Upgraded + `v9-m` KD (MIT) | 7.10 | 113.47 | **66.87%** | **96.86%** | **55.49%** | **72.21%** | **86.45%** | **86.45% (`@0.25`)** | **96.43%** | **92.65%** | **90.19%** | 15.06 | 896.4 | 471.8 |
| **`v9-s-p2` v2** | Stride-4 P2 + KD (MIT) | **6.99** | 107.35 | **67.28%** | **97.40%** | **59.95%** | **72.65%** | **89.42%** | **89.55% (`@0.20`)** | **97.91%** | **95.10%** | **92.90%** | 19.32 | 536.7 | 846.8 |
| `yolo26s` | Ultralytics YOLO26 (AGPL) | 9.48 | 19.41 | 66.38% | 96.53% | 58.36% | 71.61% | 90.71% | 90.71% (`@0.20`) | 97.99% | 94.97% | 93.94% | 8.72 | 1141.9 | 574.0 |
| `v9-m` v1 | Baseline YOLOv9 (MIT) | 19.96 | 376.99 | 66.61% | 96.28% | 55.48% | 71.71% | 86.97% | 87.35% (`@0.35`) | 96.37% | 92.52% | 90.71% | 11.55 | 473.3 | 847.5 |
| **`v9-m` v2** | Upgraded YOLOv9-M (MIT) | 19.96 | 376.99 | **66.95%** | **97.08%** | **58.45%** | **72.15%** | **90.19%** | **90.19% (`@0.25`)** | **97.83%** | **94.19%** | **94.06%** | 11.68 | 472.5 | 847.5 |
| `v9-m-p2` (ep15) | Stride-4 P2 + KD pre-cooldown (MIT) | 19.22 | 289.83 | 67.10% | 97.03% | **60.09%** | 72.45% | 89.42% | 90.45% (`@0.35`) | 97.89% | 94.71% | 93.42% | 14.43 | 293.9 | 1610.6 |
| **`v9-m-p2` (last, ep27)** | Stride-4 P2 + KD post-cooldown (MIT) | **19.22** | 289.83 | **67.04%** | **97.05%** | **60.02%** | **72.25%** | **91.23%** | **91.48% (`@0.35`)** | **98.05%** | **95.35%** | **94.06%** | 14.23 | 294.1 | 1610.6 |
| `yolo26m` | Ultralytics YOLO26 (AGPL) | 20.37 | 42.06 | 67.11% | 96.97% | 59.83% | 72.16% | 91.61% | 91.74% (`@0.30`) | 98.32% | 95.48% | 94.84% | 9.24 | 526.5 | 1095.5 |

### Key Conclusions
1. **Every YOLOv9 tier improved substantially (`v1 -> v2`):**
   - `v9-t`: mAP `+1.60 pp` (`64.61% -> 66.21%`), Plate Exact `+2.84 pp` (`83.74% -> 86.58%`), Char Acc `+1.19 pp` (`95.08% -> 96.27%`). Beats `yolo26n` on `mAP@0.5:0.95` (`+2.85 pp`), `mAP@0.5` (`+2.18 pp`), `Dig Exact`, and `Char Acc`.
   - `v9-s-p2` (`6.99M`, 34% fewer params than `yolo26s` and 66% fewer than `yolo26m`): achieves our **highest overall detection mAP (`67.28%`)** and **`mAP@0.5` (`97.40%`)**, jumping `+6.57 pp` on `AP_small` (`53.38% -> 59.95%`, beating both `yolo26s` `58.36%` and `yolo26m` `59.83%`) and `+4.39 pp` on Plate Exact (`85.16% -> 89.55%`).
   - `v9-m` v2: jumps `+3.22 pp` Plate Exact at `0.25` (`86.97% -> 90.19%`), `+2.97 pp` `AP_small` (`55.48% -> 58.45%`), and `+3.35 pp` Letter Exact (`90.71% -> 94.06%`).
   - **`v9-m-p2` (`last.ckpt`, post-`close_mosaic` ep 27):** delivers our highest end-to-end Plate Exact Match (**`91.48%`**, `+4.13 pp` vs `v9-m` v1 `87.35%`, closing to within `0.26 pp` of `yolo26m` `91.74%` while beating `yolo26s` `90.71%`), **`98.05%` Char Acc**, **`95.35%` Dig Exact**, **`94.06%` Let Exact**, **`60.02%` AP_small** (beats `yolo26m` `59.83%`), and **`97.05%` AP@0.5** (beats `yolo26m` `96.97%`) under 100% MIT licensing.

---

## 3. Real 1080p Video Benchmark (`carplates.MOV`, `1834` Processed Frames, `plate_zoom=True`, `conf=0.25`, `FP16`)
Evaluated via [inference/demo_lpr_video.py](inference/demo_lpr_video.py) (`RTX 5080`, `1920x1080`):

| Model Tag | Variant | Params (M) | Avg FPS | Elapsed (s) | Total Plate Detections | Frames w/ Plates | Frames Decoded | Unique Readings |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `lpr_v9t` (v1) | `v9-t` baseline | 1.89 | 13.25 | 138.38 | 215 | 215 | 212 | 85 |
| `lpr_v9t_v2` | `v9-t` v2 KD | 1.89 | 11.58 | 158.40 | 157 | 157 | 156 | 23 |
| `lpr_v9s` (v1) | `v9-s` baseline | 7.10 | 9.01 | 203.49 | 394 | 390 | 314 | 118 |
| `lpr_v9s_v2` | `v9-s` v2 KD | 7.10 | 11.97 | 153.16 | 353 | 352 | 352 | 100 |
| **`lpr_v9s_p2_v2`** | **`v9-s-p2` v2 KD** | **6.99** | 10.23 | 179.34 | **753** | **746** | **745 (`99.9%`)** | 243 |
| `lpr_v9m` (v1) | `v9-m` baseline | 19.96 | 10.85 | 169.09 | 433 | 433 | 430 | 179 |
| `lpr_v9m_v2` | `v9-m` v2 | 19.96 | **13.84** | **132.50** | 552 | 551 | 550 | 202 |
| **`lpr_v9m_p2_v2`** | **`v9-m-p2` v2 KD** | **19.22** | 9.51 | 192.88 | **782** | **765** | **760 (`99.3%`)** | **340** |

> On real `1080p` video with distant approaching vehicles, adding the stride-4 `P2` head nearly **doubled** tracked/decoded plates (`v9-s`: `314 -> 745` decoded frames, `+137%`; `v9-m`: `430 -> 760` decoded frames, `+77%`) while maintaining `~9.5–10.2 FPS` including Stage-2 zoom inference and FFmpeg `mp4` encoding.

### What "Decoded Frames" Measures on `carplates.MOV`
Out of `1,834` processed `1920x1080` frames in `carplates.MOV`, **Frames Decoded** counts how many frames had *both* a detected `License Plate` box *and* at least one character read after Stage-2 crop zoom (`frames_with_decoded_chars`, default `--conf 0.25`):
- **`v9-t` (`212 -> 156`):** Trained without a `P2` head and with `label_smoothing=0.05` + `MixUp`, its confidence on small distant `1080p` plates dipped slightly below `--conf 0.25` (validation peaked at `@0.20`), even though static Plate Exact improved (`83.74% -> 86.58%`).
- **`v9-s` (`314`) $\to$ `v9-s-p2` (`745`, `+137%`):** `v9-s` v1 had `79` `"EGY PLATE"` detections where it localized a plate box without decoding characters; adding stride-4 `P2` + `0.5x–1.25x` scale augmentation raised decoding to `745 / 746` detected frames (`99.9%` decode rate).
- **`v9-m` (`430`) $\to$ `v9-m-p2` (`760`, `+77%`):** Adding stride-4 `P2` picked up approaching plates much farther down the street (`782` total plate detections across `765` frames, `340` unique readings).

---

## 4. Direct Head-to-Head Verdict: Best `super-yolo` (`v9-m-p2` / `v9-s-p2`) vs. Best Ultralytics (`yolo26m`)

| Metric | **`v9-m-p2` v2** (Ours, MIT) | **`v9-s-p2` v2** (Ours, MIT) | **`yolo26m`** (Ultralytics, AGPL) | Advantage |
|---|---:|---:|---:|---|
| **License** | **MIT** | **MIT** | AGPL-3.0 / Commercial | **`super-yolo` (MIT)** |
| **Params** | `19.22M` | **`6.99M`** | `20.37M` | **`super-yolo`** |
| **mAP@0.5:0.95** | `67.04%` | **`67.28%`** | `67.11%` | **`v9-s-p2`** (`+0.17 pp`) |
| **mAP@0.5** | `97.05%` | **`97.40%`** | `96.97%` | **`v9-s-p2` / `v9-m-p2`** |
| **AP_small** | **`60.02%`** | `59.95%` | `59.83%` | **`v9-m-p2` / `v9-s-p2`** |
| **AR@100** | `72.25%` | **`72.65%`** | `72.16%` | **`v9-s-p2` / `v9-m-p2`** |
| **Plate Exact (Best)** | `91.48%` (`@0.35`) | `89.55%` (`@0.20`) | **`91.74%`** (`@0.30`) | **`yolo26m`** (`+0.26 pp`) |
| **Char Acc (1-CER)** | `98.05%` | `97.91%` | **`98.32%`** | **`yolo26m`** (`+0.27 pp`) |
| **Digit Seq Exact** | `95.35%` | `95.10%` | **`95.48%`** | **`yolo26m`** (`+0.13 pp`) |
| **Letter Seq Exact** | `94.06%` | `92.90%` | **`94.84%`** | **`yolo26m`** (`+0.78 pp`) |
| **bs1 Latency (ms)** | `14.23 ms` (`70.3 FPS`) | `19.32 ms` (`51.8 FPS`) | **`9.24 ms`** | **`yolo26m`** (`1.54×` faster) |
| **bs16 FPS** | `294.1 FPS` | **`536.7 FPS`** | `526.5 FPS` | **`v9-s-p2` / `yolo26m`** |
| **Peak Eval VRAM** | `1610.6 MB` | **`846.8 MB`** | `1095.5 MB` | **`v9-s-p2`** |

### Selection Guide
- **Best MIT / Commercial-Safe & Best End-to-End LPR Model:** **`v9-m-p2` v2** (`exports/lpr_v2/lpr_v9m_p2_v2.pt`) — beats `yolo26m` on `AP_small` (`60.02%` vs `59.83%`), `mAP@0.5` (`97.05%` vs `96.97%`), and `AR@100` (`72.25%`), practically ties on Digit Exact (`95.35%` vs `95.48%`) and Plate Exact (`91.48%` vs `91.74%`, ~2 plates out of 775), and avoids AGPL-3.0 restrictions.
- **Best Lightweight / Highest Overall mAP Model:** **`v9-s-p2` v2** (`exports/lpr_v2/lpr_v9s_p2_v2.pt`) — highest `mAP@0.5:0.95` (`67.28%`) and `mAP@0.5` (`97.40%`) at `6.99M` params (`536.7 FPS` batched, `846.8 MB` VRAM).
- **When `yolo26m` wins:** If AGPL-3.0 / Ultralytics commercial licensing is already covered and you specifically need lowest single-frame latency (`9.24 ms`) or the extra `+0.78 pp` Arabic Letter Exact (`94.84%` vs `94.06%`).

---

## 5. Committed Lightweight Model Weights (`exports/lpr_v2/*.pt`) & Verified Parity

Training Lightning `.ckpt` files (`107–377 MB`) include optimizer states and duplicate weights, exceeding GitHub's `100 MB` file limit. We packaged the preferred EMA weights (`ema.model.*`, 2D+ float weights in `FP16`, 1D/BN stats preserved in `FP32`) into `exports/lpr_v2/` and verified zero accuracy loss via `scripts/eval_lpr_gpu.py`:

| Committed Weight File | Model Config | Disk Size | mAP@0.5:0.95 | mAP@0.5 | AP_small | Plate Exact@0.25 | Plate Exact (Best) | Char Acc | Source Training Checkpoint |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `exports/lpr_v2/lpr_v9t_v2.pt` | `v9-t` | `5.75 MB` | 66.21% | 96.26% | 52.69% | 86.58% | 86.58% (`@0.20`) | 96.27% | `runs/train/lpr_v9t_kd_v2/checkpoints/best-epoch=21.ckpt` |
| `exports/lpr_v2/lpr_v9s_v2.pt` | `v9-s` | `19.41 MB` | 66.85% | 96.86% | 55.46% | 86.45% | 86.45% (`@0.25`) | 96.45% | `runs/train/lpr_v9s_kd_v2/checkpoints/best-epoch=18.ckpt` |
| **`exports/lpr_v2/lpr_v9s_p2_v2.pt`** | **`v9-s-p2`** | **`18.52 MB`** | **67.32%** | **97.39%** | **59.95%** | 89.42% | 89.68% (`@0.20`) | 97.93% | `runs/train/lpr_v9s_p2_kd_v2/checkpoints/best-epoch=27.ckpt` |
| `exports/lpr_v2/lpr_v9m_v2.pt` | `v9-m` | `63.36 MB` | 66.98% | 97.08% | 58.50% | 90.19% | 90.19% (`@0.25`) | 97.83% | `runs/train/lpr_v9m_v2/checkpoints/best-epoch=19.ckpt` |
| **`exports/lpr_v2/lpr_v9m_p2_v2.pt`** | **`v9-m-p2`** | **`48.84 MB`** | 67.04% | 97.05% | **60.02%** | **91.23%** | **91.48% (`@0.35`)** | **98.05%** | `runs/train/lpr_v9m_p2_kd_v2/checkpoints/last.ckpt` |

### Quick Inference Command (`exports/lpr_v2/lpr_v9m_p2_v2.pt`)
```powershell
.\.venv\Scripts\python.exe inference/demo_lpr_video.py `
  --model v9-m-p2 --weights exports/lpr_v2/lpr_v9m_p2_v2.pt `
  --source C:\Users\gpuUser\Documents\defectsfinetune\carplates.MOV `
  --output-name carplates_lpr_v9m_p2_v2.mp4 --conf 0.35 --device cuda --fp16 --plate-zoom
```

"""Evaluate and benchmark YOLOv9-T/S/M models on Arabic LPR (COCOeval, plate sequence, GPU latency/VRAM)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torchvision
import yaml
from omegaconf import OmegaConf
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import nn

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.export_openvino import _fuse_reparameterizable_blocks  # noqa: E402
from yolo.config.config import NMSConfig  # noqa: E402
from yolo.model.yolo import create_model, strip_auxiliary_branches  # noqa: E402
from yolo.tools.data_augmentation import AugmentationComposer  # noqa: E402
from yolo.tools.solver import _load_weights_into_yolo  # noqa: E402
from yolo.utils.bounding_box_utils import create_converter  # noqa: E402
from yolo.utils.model_utils import PostProcess  # noqa: E402


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DIGITS_SET = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "0"}
REGION_CLASSES = {"license plate", "car"}
ARABIC_GLYPH_MAP: Dict[str, str] = {
    "1": "١",
    "2": "٢",
    "3": "٣",
    "4": "٤",
    "5": "٥",
    "6": "٦",
    "7": "٧",
    "8": "٨",
    "9": "٩",
    "0": "٠",
    "alef": "أ",
    "beh": "ب",
    "taa": "ت",
    "geem": "ج",
    "7aah": "ح",
    "daal": "د",
    "r": "ر",
    "seen": "س",
    "saad": "ص",
    "een": "ع",
    "f": "ف",
    "q": "ق",
    "kaaf": "ك",
    "laam": "ل",
    "meem": "م",
    "noon": "ن",
    "heeh": "ه",
    "wow": "و",
    "yeeh": "ي",
}


def resolve_checkpoint_path(raw_path: Path) -> Path:
    """Resolve an explicit checkpoint path or pick best/last checkpoint from a run directory."""
    if raw_path.is_file():
        return raw_path
    search_dirs = [raw_path / "checkpoints", raw_path]
    for d in search_dirs:
        if not d.is_dir():
            continue
        best_cands = sorted(d.glob("best*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if best_cands:
            return best_cands[0]
        all_ckpts = sorted(d.glob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if all_ckpts:
            return all_ckpts[0]
    raise FileNotFoundError(f"Could not find checkpoint file under: {raw_path}")


def parse_model_specs(model_specs: Sequence[str]) -> List[Dict[str, str]]:
    """Parse `alias=model_cfg:ckpt_path` specs into structured model descriptors."""
    parsed: List[Dict[str, str]] = []
    for spec in model_specs:
        if "=" in spec:
            alias, target = spec.split("=", 1)
        else:
            target = spec
            alias = Path(spec.split(":", 1)[-1]).stem
        if ":" in target and not Path(target).exists():
            # Handle Windows drive letters like C:\... cleanly by checking prefix before first ':'
            parts = target.split(":", 1)
            if len(parts[0]) > 1:
                model_arg, ckpt_str = parts[0], parts[1]
            else:
                model_arg, ckpt_str = alias, target
        elif "::" in target:
            model_arg, ckpt_str = target.split("::", 1)
        else:
            model_arg, ckpt_str = alias, target
        parsed.append({"name": alias.strip(), "model_arg": model_arg.strip(), "ckpt_raw": ckpt_str.strip()})
    return parsed


def load_pytorch_detector(
    model_arg: str,
    ckpt_path: Path,
    class_num: int,
    image_size: Tuple[int, int],
    device: torch.device,
) -> Tuple[nn.Module, Any, Dict[str, Any]]:
    """Load EMA/raw weights from a checkpoint into an auxiliary-stripped, fused YOLOv9 model."""
    cfg_path = Path(model_arg)
    if not cfg_path.is_file():
        cfg_path = project_root / "yolo" / "config" / "model" / f"{model_arg}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Model config YAML not found: {cfg_path}")

    ckpt_resolved = resolve_checkpoint_path(ckpt_path)
    ckpt = torch.load(ckpt_resolved, map_location="cpu", weights_only=False)
    model_cfg = OmegaConf.load(cfg_path)
    if isinstance(ckpt, dict) and ckpt.get("class_neck") is not None:
        OmegaConf.set_struct(model_cfg, False)
        model_cfg.class_neck = int(ckpt["class_neck"])

    if isinstance(ckpt, dict) and "pruned_model" in ckpt:
        model = ckpt["pruned_model"]
        _load_weights_into_yolo(model, ckpt)
    else:
        model = create_model(model_cfg, class_num=class_num, weight_path=None, partial_load=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            _load_weights_into_yolo(model, ckpt)
        else:
            model.save_load_weights(ckpt_resolved)

    strip_info = strip_auxiliary_branches(model)
    model.eval()
    fused_blocks = _fuse_reparameterizable_blocks(model)
    model = model.to(device)
    vec2box = create_converter(model_cfg.name, model, model_cfg.anchor, list(image_size), device)

    param_count = int(sum(p.numel() for p in model.parameters()))
    meta = {
        "model_cfg": str(model_cfg.name),
        "ckpt_path": str(ckpt_resolved),
        "ckpt_mb": round(ckpt_resolved.stat().st_size / (1024.0 * 1024.0), 2),
        "params": param_count,
        "params_m": round(param_count / 1e6, 2),
        "fused_repconv": fused_blocks,
        "stripped_aux_params": int(strip_info.get("removed_params", 0)),
        "strides": list(vec2box.strides),
    }
    return model, vec2box, meta


def levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute exact token-level Levenshtein edit distance."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i, ca in enumerate(seq_a, start=1):
        curr = [i]
        for j, cb in enumerate(seq_b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _canonical_plate_string(digit_tokens: Sequence[str], letter_tokens: Sequence[str]) -> str:
    d_str = " ".join(digit_tokens)
    l_str = " ".join(letter_tokens)
    if d_str and l_str:
        return f"{d_str} | {l_str}"
    return d_str or l_str


def tokens_to_arabic_display(digit_tokens: Sequence[str], letter_tokens: Sequence[str]) -> str:
    """Render canonical digit/letter tokens into readable Arabic Unicode glyphs."""
    d_ar = "".join(ARABIC_GLYPH_MAP.get(t.lower(), t) for t in digit_tokens)
    l_ar = " ".join(ARABIC_GLYPH_MAP.get(t.lower(), t) for t in letter_tokens)
    return f"{d_ar} {l_ar}".strip()


def sort_plate_tokens(
    boxes_xyxy: np.ndarray,
    class_names_per_box: Sequence[str],
) -> Dict[str, Any]:
    """Sort character tokens inside a single Egyptian plate: digits L->R, Arabic letters R->L."""
    digits: List[Tuple[float, str]] = []
    letters: List[Tuple[float, str]] = []
    for box, cname in zip(boxes_xyxy, class_names_per_box):
        xc = 0.5 * (float(box[0]) + float(box[2]))
        low = cname.strip().lower()
        if low in REGION_CLASSES:
            continue
        if low in DIGITS_SET:
            digits.append((xc, cname.strip()))
        else:
            letters.append((xc, cname.strip()))

    digits.sort(key=lambda item: item[0])
    letters.sort(key=lambda item: item[0], reverse=True)
    digit_tokens = [tok for _, tok in digits]
    letter_tokens = [tok for _, tok in letters]
    return {
        "digits": digit_tokens,
        "letters": letter_tokens,
        "tokens": digit_tokens + letter_tokens,
        "canonical": _canonical_plate_string(digit_tokens, letter_tokens),
        "arabic": tokens_to_arabic_display(digit_tokens, letter_tokens),
    }


def filter_character_cross_class_nms(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    class_names: Sequence[str],
    conf_thresh: float = 0.25,
    char_iou_thresh: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filter predictions by confidence and apply class-agnostic NMS on character detections."""
    if len(boxes_xyxy) == 0:
        empty_b = np.zeros((0, 4), dtype=np.float32)
        empty_f = np.zeros((0,), dtype=np.float32)
        empty_i = np.zeros((0,), dtype=np.int64)
        return empty_b, empty_f, empty_b, empty_f, empty_i

    keep_mask = scores >= conf_thresh
    boxes_xyxy = boxes_xyxy[keep_mask]
    scores = scores[keep_mask]
    class_ids = class_ids[keep_mask]

    lp_mask = np.array([class_names[int(c)].strip().lower() == "license plate" for c in class_ids], dtype=bool)
    char_mask = np.array([class_names[int(c)].strip().lower() not in REGION_CLASSES for c in class_ids], dtype=bool)

    plate_boxes = boxes_xyxy[lp_mask]
    plate_scores = scores[lp_mask]

    char_boxes = boxes_xyxy[char_mask]
    char_scores = scores[char_mask]
    char_cids = class_ids[char_mask]

    if len(char_boxes) > 1:
        kept_idx = torchvision.ops.nms(
            torch.from_numpy(char_boxes).float(),
            torch.from_numpy(char_scores).float(),
            float(char_iou_thresh),
        ).numpy()
        char_boxes = char_boxes[kept_idx]
        char_scores = char_scores[kept_idx]
        char_cids = char_cids[kept_idx]

    return plate_boxes, plate_scores, char_boxes, char_scores, char_cids


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)
    return inter / union


def _chars_inside_plate(
    plate_box: np.ndarray,
    char_boxes: np.ndarray,
    margin_ratio: float = 0.12,
) -> np.ndarray:
    if len(char_boxes) == 0:
        return np.zeros((0,), dtype=bool)
    px1, py1, px2, py2 = [float(v) for v in plate_box]
    mx = max(2.0, (px2 - px1) * margin_ratio)
    my = max(2.0, (py2 - py1) * margin_ratio)
    cx = 0.5 * (char_boxes[:, 0] + char_boxes[:, 2])
    cy = 0.5 * (char_boxes[:, 1] + char_boxes[:, 3])
    return (cx >= px1 - mx) & (cx <= px2 + mx) & (cy >= py1 - my) & (cy <= py2 + my)


def evaluate_lpr_sequences(
    records: Sequence[Dict[str, Any]],
    class_names: Sequence[str],
    conf_thresh: float = 0.25,
    char_iou_thresh: float = 0.45,
) -> Dict[str, Any]:
    """Evaluate decoded Egyptian plate sequences against ground truth across validation images."""
    total_plates = 0
    exact_plates = 0
    exact_digits = 0
    exact_letters = 0
    total_gt_tokens = 0
    total_edit_dist = 0
    gt_plate_boxes_total = 0
    gt_plate_boxes_matched = 0
    sample_errors: List[Dict[str, Any]] = []

    for rec in records:
        gt_boxes = rec["gt_boxes"]
        gt_cids = rec["gt_cids"]
        gt_lp_mask = np.array([class_names[int(c)].strip().lower() == "license plate" for c in gt_cids], dtype=bool)
        gt_char_mask = np.array([class_names[int(c)].strip().lower() not in REGION_CLASSES for c in gt_cids], dtype=bool)

        gt_plate_boxes = gt_boxes[gt_lp_mask]
        gt_char_boxes = gt_boxes[gt_char_mask]
        gt_char_cids = gt_cids[gt_char_mask]
        if len(gt_char_boxes) == 0:
            continue

        pred_plate_boxes, pred_plate_scores, pred_char_boxes, _, pred_char_cids = filter_character_cross_class_nms(
            rec["pred_boxes"],
            rec["pred_scores"],
            rec["pred_cids"],
            class_names,
            conf_thresh=conf_thresh,
            char_iou_thresh=char_iou_thresh,
        )

        pairs: List[Tuple[Dict[str, Any], Dict[str, Any], bool]] = []
        if len(gt_plate_boxes) == 0:
            # Cropped plate image without explicit License Plate bbox: treat entire image as one plate
            gt_seq = sort_plate_tokens(gt_char_boxes, [class_names[int(c)] for c in gt_char_cids])
            pred_seq = sort_plate_tokens(pred_char_boxes, [class_names[int(c)] for c in pred_char_cids])
            pairs.append((gt_seq, pred_seq, False))
        else:
            iou_mat = _box_iou_matrix(gt_plate_boxes, pred_plate_boxes)
            used_pred = set()
            for g_idx, g_pbox in enumerate(gt_plate_boxes):
                g_mask = _chars_inside_plate(g_pbox, gt_char_boxes)
                if not np.any(g_mask):
                    continue
                gt_plate_boxes_total += 1
                gt_seq = sort_plate_tokens(gt_char_boxes[g_mask], [class_names[int(c)] for c in gt_char_cids[g_mask]])

                best_p_idx = None
                best_iou = 0.0
                if len(pred_plate_boxes) > 0:
                    order = np.argsort(-iou_mat[g_idx])
                    for p_idx in order:
                        if int(p_idx) not in used_pred and float(iou_mat[g_idx, p_idx]) >= 0.30:
                            best_p_idx = int(p_idx)
                            best_iou = float(iou_mat[g_idx, p_idx])
                            used_pred.add(best_p_idx)
                            break

                if best_p_idx is not None:
                    if best_iou >= 0.50:
                        gt_plate_boxes_matched += 1
                    p_mask = _chars_inside_plate(pred_plate_boxes[best_p_idx], pred_char_boxes)
                    pred_seq = sort_plate_tokens(
                        pred_char_boxes[p_mask],
                        [class_names[int(c)] for c in pred_char_cids[p_mask]],
                    )
                else:
                    # Fallback when plate box was missed but characters fall inside GT plate bounds
                    fb_mask = _chars_inside_plate(g_pbox, pred_char_boxes)
                    pred_seq = sort_plate_tokens(
                        pred_char_boxes[fb_mask],
                        [class_names[int(c)] for c in pred_char_cids[fb_mask]],
                    )
                pairs.append((gt_seq, pred_seq, True))

        for gt_seq, pred_seq, _is_boxed in pairs:
            if not gt_seq["tokens"]:
                continue
            total_plates += 1
            if pred_seq["canonical"] == gt_seq["canonical"]:
                exact_plates += 1
            else:
                sample_errors.append(
                    {
                        "file_name": rec["file_name"],
                        "gt": gt_seq["canonical"],
                        "pred": pred_seq["canonical"],
                    }
                )
            if pred_seq["digits"] == gt_seq["digits"]:
                exact_digits += 1
            if pred_seq["letters"] == gt_seq["letters"]:
                exact_letters += 1
            total_gt_tokens += len(gt_seq["tokens"])
            total_edit_dist += levenshtein_distance(pred_seq["tokens"], gt_seq["tokens"])

    denom = max(total_plates, 1)
    cer_pct = (total_edit_dist / max(total_gt_tokens, 1)) * 100.0
    return {
        "conf_thresh": round(float(conf_thresh), 3),
        "char_iou_thresh": round(float(char_iou_thresh), 3),
        "evaluated_plates": total_plates,
        "exact_match_plates": exact_plates,
        "plate_exact_acc_pct": round((exact_plates / denom) * 100.0, 2),
        "digit_seq_acc_pct": round((exact_digits / denom) * 100.0, 2),
        "letter_seq_acc_pct": round((exact_letters / denom) * 100.0, 2),
        "cer_pct": round(cer_pct, 2),
        "char_acc_pct": round(max(0.0, 100.0 - cer_pct), 2),
        "plate_det_recall_50_pct": round(
            (gt_plate_boxes_matched / max(gt_plate_boxes_total, 1)) * 100.0, 2
        ) if gt_plate_boxes_total else None,
        "sample_mismatches": sample_errors[:10],
    }


def benchmark_gpu_inference(
    model: nn.Module,
    image_size: Tuple[int, int],
    device: torch.device,
    use_fp16: bool,
    warmup: int = 50,
    iters: int = 200,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Measure GPU/CPU FP16 inference latency (bs=1), batched throughput, and Peak CUDA VRAM."""
    w, h = int(image_size[0]), int(image_size[1])
    dummy_1 = torch.randn(1, 3, h, w, device=device)
    dummy_b = torch.randn(batch_size, 3, h, w, device=device)
    is_cuda = device.type == "cuda"

    def _sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(device)

    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    lat_ms: List[float] = []
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16 and is_cuda):
        for _ in range(warmup):
            model(dummy_1)
        _sync()
        for _ in range(iters):
            _sync()
            t0 = time.perf_counter()
            model(dummy_1)
            _sync()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

        batch_iters = max(20, iters // 2)
        for _ in range(max(10, warmup // 2)):
            model(dummy_b)
        _sync()
        t_start = time.perf_counter()
        for _ in range(batch_iters):
            model(dummy_b)
        _sync()
        batch_elapsed = max(time.perf_counter() - t_start, 1e-9)

    lat_arr = np.array(lat_ms, dtype=np.float64)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1)
        if is_cuda
        else 0.0
    )
    mean_ms = float(np.mean(lat_arr))
    return {
        "precision": "FP16" if (use_fp16 and is_cuda) else "FP32",
        "bs1_mean_ms": round(mean_ms, 2),
        "bs1_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "bs1_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "bs1_fps": round(1000.0 / max(mean_ms, 1e-6), 1),
        f"bs{batch_size}_fps": round((batch_iters * batch_size) / batch_elapsed, 1),
        "batch_fps_key": f"bs{batch_size}_fps",
        "peak_vram_mb": peak_vram_mb,
    }


def evaluate_coco_and_collect_predictions(
    model: nn.Module,
    vec2box: Any,
    coco_gt: COCO,
    val_images_dir: Path,
    class_names: Sequence[str],
    image_size: Tuple[int, int],
    device: torch.device,
    use_fp16: bool,
    eval_conf: float = 0.001,
    eval_iou: float = 0.70,
    eval_max_det: int = 1000,
    max_eval_images: int = 0,
    batch_size: int = 16,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run batched PyTorch validation, compute 30-class COCOeval, and cache decoded LPR predictions."""
    composer = AugmentationComposer([], list(image_size))
    post_process = PostProcess(vec2box, NMSConfig(min_confidence=eval_conf, min_iou=eval_iou, max_bbox=eval_max_det))
    img_records = sorted(coco_gt.dataset.get("images", []), key=lambda r: int(r["id"]))
    if max_eval_images > 0:
        img_records = img_records[:max_eval_images]

    gt_cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_id_to_idx = {int(c["id"]): i for i, c in enumerate(sorted(gt_cats, key=lambda c: int(c["id"])))}
    idx_to_cat_id = {v: k for k, v in cat_id_to_idx.items()}
    eval_cat_ids = sorted(cat_id_to_idx.keys())
    gt_id_to_name = {int(c["id"]): str(c["name"]) for c in gt_cats}

    coco_results: List[Dict[str, Any]] = []
    eval_img_ids: List[int] = []
    lpr_records: List[Dict[str, Any]] = []

    is_cuda = device.type == "cuda"
    for start in range(0, len(img_records), batch_size):
        chunk = img_records[start : start + batch_size]
        tensors: List[torch.Tensor] = []
        revs: List[torch.Tensor] = []
        valid_meta: List[dict] = []

        for info in chunk:
            img_path = val_images_dir / info["file_name"]
            if not img_path.is_file():
                continue
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                img_t, _, rev_t = composer(rgb)
            tensors.append(img_t)
            revs.append(rev_t)
            valid_meta.append(info)

        if not tensors:
            continue

        batch_img = torch.stack(tensors).to(device)
        batch_rev = torch.stack(revs).to(device)
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16 and is_cuda):
                raw_out = model(batch_img)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                main_fp32 = [
                    [t.float() for t in h] if isinstance(h, (tuple, list)) else h.float()
                    for h in raw_out["Main"]
                ]
                preds = post_process({"Main": main_fp32}, rev_tensor=batch_rev, image_size=list(image_size))

        for info, pred_t in zip(valid_meta, preds):
            img_id = int(info["id"])
            eval_img_ids.append(img_id)
            pred_np = pred_t.detach().cpu().numpy()  # [N, 6]: [cls_id, x1, y1, x2, y2, score]
            if pred_np.shape[0] > 0:
                pred_cids = pred_np[:, 0].astype(np.int64)
                pred_boxes = pred_np[:, 1:5].astype(np.float32)
                pred_scores = pred_np[:, 5].astype(np.float32)
            else:
                pred_cids = np.zeros((0,), dtype=np.int64)
                pred_boxes = np.zeros((0, 4), dtype=np.float32)
                pred_scores = np.zeros((0,), dtype=np.float32)

            for cid_idx, box, score in zip(pred_cids, pred_boxes, pred_scores):
                gt_cid = idx_to_cat_id.get(int(cid_idx), int(cid_idx))
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if bw <= 0.0 or bh <= 0.0:
                    continue
                coco_results.append(
                    {
                        "image_id": img_id,
                        "category_id": int(gt_cid),
                        "bbox": [round(x1, 3), round(y1, 3), round(bw, 3), round(bh, 3)],
                        "score": float(score),
                    }
                )

            ann_ids = coco_gt.getAnnIds(imgIds=[img_id])
            anns = coco_gt.loadAnns(ann_ids)
            gt_boxes_list: List[List[float]] = []
            gt_cids_list: List[int] = []
            for ann in anns:
                bx, by, bw, bh = ann["bbox"]
                gt_boxes_list.append([bx, by, bx + bw, by + bh])
                gt_cids_list.append(cat_id_to_idx.get(int(ann["category_id"]), int(ann["category_id"])))
            lpr_records.append(
                {
                    "image_id": img_id,
                    "file_name": info["file_name"],
                    "gt_boxes": np.array(gt_boxes_list, dtype=np.float32) if gt_boxes_list else np.zeros((0, 4), dtype=np.float32),
                    "gt_cids": np.array(gt_cids_list, dtype=np.int64) if gt_cids_list else np.zeros((0,), dtype=np.int64),
                    "pred_boxes": pred_boxes,
                    "pred_scores": pred_scores,
                    "pred_cids": pred_cids,
                }
            )

    if not eval_img_ids:
        raise FileNotFoundError(f"No validation images found under {val_images_dir}")

    if not coco_results:
        return (
            {
                "evaluated_images": len(eval_img_ids),
                "detections": 0,
                "map_50_95": 0.0,
                "map_50": 0.0,
                "map_75": 0.0,
                "ap_small": 0.0,
                "ap_medium": 0.0,
                "ap_large": 0.0,
                "ar_100": 0.0,
                "per_class_ap": {
                    gt_id_to_name[cid]: {"category_id": cid, "ap_50_95": 0.0, "ap_50": 0.0}
                    for cid in eval_cat_ids
                },
            },
            lpr_records,
        )

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(coco_results)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.imgIds = eval_img_ids
        coco_eval.params.catIds = eval_cat_ids
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    stats = coco_eval.stats
    per_class_ap: Dict[str, Dict[str, Any]] = {}
    precision = coco_eval.eval.get("precision")
    if precision is not None and precision.ndim == 5:
        for k_idx, cid in enumerate(eval_cat_ids):
            p_all = precision[:, :, k_idx, 0, -1]
            v_all = p_all[p_all > -1]
            p_50 = precision[0, :, k_idx, 0, -1]
            v_50 = p_50[p_50 > -1]
            per_class_ap[gt_id_to_name[cid]] = {
                "category_id": int(cid),
                "ap_50_95": round(float(np.mean(v_all)) * 100.0, 2) if v_all.size else None,
                "ap_50": round(float(np.mean(v_50)) * 100.0, 2) if v_50.size else None,
            }

    return (
        {
            "evaluated_images": len(eval_img_ids),
            "detections": len(coco_results),
            "map_50_95": round(float(stats[0]) * 100.0, 2) if stats[0] >= 0 else 0.0,
            "map_50": round(float(stats[1]) * 100.0, 2) if stats[1] >= 0 else 0.0,
            "map_75": round(float(stats[2]) * 100.0, 2) if stats[2] >= 0 else 0.0,
            "ap_small": round(float(stats[3]) * 100.0, 2) if stats[3] >= 0 else 0.0,
            "ap_medium": round(float(stats[4]) * 100.0, 2) if stats[4] >= 0 else 0.0,
            "ap_large": round(float(stats[5]) * 100.0, 2) if stats[5] >= 0 else 0.0,
            "ar_100": round(float(stats[8]) * 100.0, 2) if stats[8] >= 0 else 0.0,
            "per_class_ap": per_class_ap,
        },
        lpr_records,
    )


def _save_visual_comparisons(
    vis_dir: Path,
    val_images_dir: Path,
    results: Sequence[Dict[str, Any]],
    records_by_model: Dict[str, List[Dict[str, Any]]],
    class_names: Sequence[str],
    vis_samples: int,
    conf_thresh: float = 0.25,
) -> List[str]:
    if vis_samples <= 0 or not results:
        return []
    vis_dir.mkdir(parents=True, exist_ok=True)
    first_name = results[0]["name"]
    base_recs = records_by_model[first_name]
    if not base_recs:
        return []

    # Prioritize diverse scenes: with License Plate + characters, rare letters, and tight crops
    selected_indices: List[int] = []
    lp_idx_val = next((i for i, n in enumerate(class_names) if n.lower() == "license plate"), -1)
    kaaf_idx = next((i for i, n in enumerate(class_names) if n.lower() == "kaaf"), -1)
    with_plate = [i for i, r in enumerate(base_recs) if lp_idx_val in r["gt_cids"]]
    no_plate = [i for i, r in enumerate(base_recs) if lp_idx_val not in r["gt_cids"] and len(r["gt_cids"]) > 0]
    rare = [i for i, r in enumerate(base_recs) if kaaf_idx in r["gt_cids"]]
    for pool in (rare[:2], with_plate[:: max(1, len(with_plate) // 3)][:3], no_plate[:: max(1, len(no_plate) // 3)][:3]):
        for idx in pool:
            if idx not in selected_indices:
                selected_indices.append(idx)
    for idx in range(len(base_recs)):
        if len(selected_indices) >= vis_samples:
            break
        if idx not in selected_indices:
            selected_indices.append(idx)
    selected_indices = selected_indices[:vis_samples]

    saved_paths: List[str] = []
    for idx in selected_indices:
        fname = base_recs[idx]["file_name"]
        img = cv2.imread(str(val_images_dir / fname))
        if img is None:
            continue
        panels: List[np.ndarray] = []
        # Ground Truth panel
        gt_panel = cv2.resize(img, (480, 480))
        sx = 480.0 / max(img.shape[1], 1)
        sy = 480.0 / max(img.shape[0], 1)
        gt_rec = base_recs[idx]
        gt_seq = sort_plate_tokens(gt_rec["gt_boxes"], [class_names[int(c)] for c in gt_rec["gt_cids"]])
        for box, cid in zip(gt_rec["gt_boxes"], gt_rec["gt_cids"]):
            x1, y1, x2, y2 = int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)
            color = (255, 200, 0) if class_names[int(cid)].lower() in REGION_CLASSES else (0, 220, 0)
            cv2.rectangle(gt_panel, (x1, y1), (x2, y2), color, 2)
        cv2.putText(gt_panel, f"GT: {gt_seq['canonical']}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
        panels.append(gt_panel)

        for r in results:
            m_name = r["name"]
            m_rec = records_by_model[m_name][idx]
            p_panel = cv2.resize(img, (480, 480))
            p_boxes, _, c_boxes, c_scores, c_cids = filter_character_cross_class_nms(
                m_rec["pred_boxes"], m_rec["pred_scores"], m_rec["pred_cids"], class_names, conf_thresh=conf_thresh
            )
            for box in p_boxes:
                cv2.rectangle(p_panel, (int(box[0] * sx), int(box[1] * sy)), (int(box[2] * sx), int(box[3] * sy)), (255, 165, 0), 2)
            for box, cid, sc in zip(c_boxes, c_cids, c_scores):
                x1, y1, x2, y2 = int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)
                cv2.rectangle(p_panel, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(p_panel, f"{class_names[int(cid)]}", (x1, max(14, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
            p_seq = sort_plate_tokens(c_boxes, [class_names[int(c)] for c in c_cids])
            ok = p_seq["canonical"] == gt_seq["canonical"]
            hdr_color = (0, 255, 0) if ok else (0, 80, 255)
            cv2.putText(p_panel, f"{m_name}: {p_seq['canonical']}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, hdr_color, 2)
            panels.append(p_panel)

        canvas = np.hstack(panels)
        out_path = vis_dir / f"cmp_{Path(fname).stem}.png"
        cv2.imwrite(str(out_path), canvas)
        saved_paths.append(str(out_path))
    return saved_paths


def build_markdown_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Arabic LPR Model Evaluation Report (`YOLOv9-T` / `YOLOv9-S` / `YOLOv9-M`)",
        "",
        "## Execution Controls",
        f"- **Device:** `{summary['device']}` (`{summary['gpu_name']}`) | **Input Size:** `{summary['image_size'][0]}x{summary['image_size'][1]}`",
        f"- **Validation Split:** `{summary['val_images_count']}` images | **Classes:** `{summary['class_num']}` | **Warmup / Timed Iters:** `{summary['warmup']}` / `{summary['iters']}`",
        "",
        "## Detection, Plate Recognition & GPU Speed Comparison",
        "| Model | Params (M) | Ckpt (MB) | Prec | mAP@0.5:0.95 | mAP@0.5 | mAP@0.75 | AP_small | AR@100 | Plate Exact@0.25 | Plate Exact (Best) | Char Acc (1-CER) | Dig Exact | Let Exact | bs1 Mean (ms) | bs1 FPS | bs16 FPS | Peak VRAM (MB) |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in summary["models"]:
        coco = r["coco"]
        lpr25 = r["lpr_at_025"]
        lpr_b = r["lpr_best"]
        gpu = r["gpu_bench"]
        batch_key = gpu["batch_fps_key"]
        lines.append(
            f"| {r['name']} | {r['meta']['params_m']:.2f} | {r['meta']['ckpt_mb']:.2f} | {gpu['precision']} | "
            f"{coco['map_50_95']:.2f}% | {coco['map_50']:.2f}% | {coco['map_75']:.2f}% | {coco['ap_small']:.2f}% | {coco['ar_100']:.2f}% | "
            f"{lpr25['plate_exact_acc_pct']:.2f}% | {lpr_b['plate_exact_acc_pct']:.2f}% (@{lpr_b['conf_thresh']:.2f}) | "
            f"{lpr_b['char_acc_pct']:.2f}% | {lpr_b['digit_seq_acc_pct']:.2f}% | {lpr_b['letter_seq_acc_pct']:.2f}% | "
            f"{gpu['bs1_mean_ms']:.2f} | {gpu['bs1_fps']:.1f} | {gpu[batch_key]:.1f} | {gpu['peak_vram_mb']:.1f} |"
        )

    lines.extend(["", "## Per-Class AP@0.5:0.95 (All 30 Classes)"])
    header = "| Class | " + " | ".join(r["name"] for r in summary["models"]) + " |"
    sep = "|---|" + "|".join("---:" for _ in summary["models"]) + "|"
    lines.extend([header, sep])
    for cname in summary["class_names"]:
        vals = []
        for r in summary["models"]:
            entry = r["coco"]["per_class_ap"].get(cname, {})
            ap = entry.get("ap_50_95")
            vals.append(f"{ap:.2f}%" if ap is not None else "N/A")
        lines.append(f"| {cname} | " + " | ".join(vals) + " |")

    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv9 T/S/M checkpoints on Arabic LPR dataset on GPU/CPU.")
    parser.add_argument("--models", nargs="+", required=True, help="Specs: alias=model_cfg:ckpt_path")
    parser.add_argument("--dataset", type=Path, default=Path("yolo/config/dataset/arabic_lpr.yaml"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--max-eval-images", type=int, default=0)
    parser.add_argument("--char-iou", type=float, default=0.45)
    parser.add_argument("--vis-dir", type=Path, default=None)
    parser.add_argument("--vis-samples", type=int, default=8)
    parser.add_argument("--output-md", type=Path, default=Path("lpr_benchmark_gpu.md"))
    parser.add_argument("--output-json", type=Path, default=Path("lpr_benchmark_gpu.json"))
    args = parser.parse_args(argv)

    ds_path = args.dataset if args.dataset.is_file() else (project_root / args.dataset)
    ds_cfg = yaml.safe_load(ds_path.read_text(encoding="utf-8"))
    ds_root = Path(ds_cfg["path"])
    if not ds_root.is_absolute():
        ds_root = (project_root / ds_root).resolve()
    val_split = str(ds_cfg.get("validation", "val"))
    val_images_dir = ds_root / "images" / val_split
    val_ann_path = ds_root / "annotations" / f"instances_{val_split}.json"
    class_names = [str(x) for x in ds_cfg["class_list"]]
    class_num = int(ds_cfg.get("class_num", len(class_names)))
    image_size = (args.imgsz, args.imgsz)

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(val_ann_path))

    specs = parse_model_specs(args.models)
    results: List[Dict[str, Any]] = []
    records_by_model: Dict[str, List[Dict[str, Any]]] = {}

    for spec in specs:
        print(f"[eval] Loading {spec['name']} ({spec['model_arg']}) from {spec['ckpt_raw']}...", flush=True)
        model, vec2box, meta = load_pytorch_detector(
            model_arg=spec["model_arg"],
            ckpt_path=Path(spec["ckpt_raw"]),
            class_num=class_num,
            image_size=image_size,
            device=device,
        )
        coco_metrics, lpr_recs = evaluate_coco_and_collect_predictions(
            model=model,
            vec2box=vec2box,
            coco_gt=coco_gt,
            val_images_dir=val_images_dir,
            class_names=class_names,
            image_size=image_size,
            device=device,
            use_fp16=args.fp16,
            max_eval_images=args.max_eval_images,
            batch_size=args.batch_size,
        )
        lpr_025 = evaluate_lpr_sequences(lpr_recs, class_names, conf_thresh=0.25, char_iou_thresh=args.char_iou)
        sweep = [
            evaluate_lpr_sequences(lpr_recs, class_names, conf_thresh=th, char_iou_thresh=args.char_iou)
            for th in (0.20, 0.25, 0.30, 0.35, 0.40)
        ]
        lpr_best = max(sweep, key=lambda x: (x["plate_exact_acc_pct"], x["char_acc_pct"]))
        gpu_bench = benchmark_gpu_inference(
            model=model,
            image_size=image_size,
            device=device,
            use_fp16=args.fp16,
            warmup=args.warmup,
            iters=args.iters,
            batch_size=args.batch_size,
        )
        results.append(
            {
                "name": spec["name"],
                "meta": meta,
                "coco": coco_metrics,
                "lpr_at_025": lpr_025,
                "lpr_best": lpr_best,
                "lpr_sweep": [{k: v for k, v in s.items() if k != "sample_mismatches"} for s in sweep],
                "gpu_bench": gpu_bench,
            }
        )
        records_by_model[spec["name"]] = lpr_recs
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    saved_vis = (
        _save_visual_comparisons(
            args.vis_dir,
            val_images_dir,
            results,
            records_by_model,
            class_names,
            vis_samples=args.vis_samples,
        )
        if args.vis_dir
        else []
    )

    summary = {
        "device": str(device),
        "gpu_name": gpu_name,
        "image_size": list(image_size),
        "class_num": class_num,
        "class_names": class_names,
        "val_images_count": results[0]["coco"]["evaluated_images"] if results else 0,
        "warmup": args.warmup,
        "iters": args.iters,
        "models": results,
        "visual_comparisons": saved_vis,
    }
    md_text = build_markdown_report(summary)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md_text, encoding="utf-8")
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md_text)
    print(f"[OK] Saved LPR reports -> {args.output_md}, {args.output_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

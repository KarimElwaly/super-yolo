"""GPU/CPU Arabic & Egyptian License Plate Recognition (LPR) video inference and visualization."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torchvision
import yaml
from PIL import Image, ImageDraw, ImageFont

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.eval_lpr_gpu import (  # noqa: E402
    ARABIC_GLYPH_MAP,
    DIGITS_SET,
    REGION_CLASSES,
    load_pytorch_detector,
)
from yolo.config.config import NMSConfig  # noqa: E402
from yolo.tools.data_augmentation import AugmentationComposer  # noqa: E402
from yolo.utils.bounding_box_utils import Vec2Box  # noqa: E402
from yolo.utils.model_utils import PostProcess  # noqa: E402


CYAN_BGR = (255, 225, 0)
CYAN_RGB = (0, 225, 255)
DARK_BG_BGR = (18, 18, 22)

VIDEO_ARABIC_MAP: Dict[str, str] = {
    **ARABIC_GLYPH_MAP,
    "heeh": "هـ",
}


def load_arabic_font(size: int = 26) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load an Arabic-capable TrueType font from Windows Fonts or fall back to Pillow default."""
    candidates = [
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\tahomabd.ttf"),
        Path(r"C:\Windows\Fonts\tahoma.ttf"),
        Path(r"C:\Windows\Fonts\segoeuib.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
    ]
    for font_path in candidates:
        if font_path.is_file():
            try:
                return ImageFont.truetype(str(font_path), size)
            except Exception:
                continue
    return ImageFont.load_default()


def map_token_to_arabic(class_name: str) -> Tuple[str, str]:
    """Map model class label to `(arabic_glyph, token_type)`."""
    clean = str(class_name).strip()
    low = clean.lower()
    if low == "car":
        return clean, "vehicle"
    if low == "license plate":
        return clean, "plate"
    if low in DIGITS_SET:
        return VIDEO_ARABIC_MAP.get(low, clean), "digit"
    if low in VIDEO_ARABIC_MAP:
        return VIDEO_ARABIC_MAP[low], "letter"
    return clean, "letter"


def filter_overlapping_char_items(
    chars: Sequence[Dict[str, Any]],
    char_iou_thresh: float = 0.45,
) -> List[Dict[str, Any]]:
    """Run class-agnostic NMS across character boxes inside a plate so dual-label overlap is resolved."""
    if len(chars) <= 1:
        return list(chars)
    boxes = torch.tensor([c["box"] for c in chars], dtype=torch.float32)
    scores = torch.tensor([c["conf"] for c in chars], dtype=torch.float32)
    keep_idx = torchvision.ops.nms(boxes, scores, float(char_iou_thresh)).tolist()
    return [chars[int(i)] for i in keep_idx]


def assemble_egyptian_plate_badge_text(chars: Sequence[Dict[str, Any]]) -> Tuple[str, str]:
    """Format `(badge_ltr_display, canonical_rtl_key)` for a single plate's character detections.

    When Pillow renders Arabic without libraqm shaping (`raqm=False`), characters in a string
    are drawn left-to-right at their literal index order. Sorting letters by physical `xc`
    ascending aligns each glyph on the badge directly above the physical plate character, while
    sorting RTL (`reverse=True`) builds the canonical Arabic reading order.
    """
    digits = sorted((c for c in chars if c["type"] == "digit"), key=lambda c: c["center"][0])
    letters_ltr = sorted((c for c in chars if c["type"] == "letter"), key=lambda c: c["center"][0])
    letters_rtl = list(reversed(letters_ltr))

    d_str = "".join(c["char"] for c in digits)
    l_badge = " ".join(c["char"] for c in letters_ltr)
    l_canon = " ".join(c["char"] for c in letters_rtl)

    if d_str and l_badge:
        badge_text = f"{d_str}  {l_badge}"
        canon_text = f"{d_str} | {l_canon}"
    elif l_badge:
        badge_text = l_badge
        canon_text = l_canon
    elif d_str:
        badge_text = d_str
        canon_text = d_str
    else:
        ordered = sorted(chars, key=lambda c: c["center"][0])
        badge_text = " ".join(c["char"] for c in ordered)
        canon_text = badge_text
    return badge_text, canon_text


def infer_bgr_image(
    image_bgr: np.ndarray,
    composer: AugmentationComposer,
    model: torch.nn.Module,
    post_process: PostProcess,
    image_size: Tuple[int, int],
    device: torch.device,
    use_fp16: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run single BGR image through letterbox resize, FP16/FP32 forward, and NMS post-process."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    img_t, _, rev_t = composer(pil_img)
    batch_img = img_t.unsqueeze(0).to(device)
    batch_rev = rev_t.unsqueeze(0).to(device)

    is_cuda = device.type == "cuda"
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16 and is_cuda):
            raw_out = model(batch_img)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            main_fp32 = [
                [t.float() for t in h] if isinstance(h, (tuple, list)) else h.float()
                for h in raw_out["Main"]
            ]
            pred_t = post_process({"Main": main_fp32}, rev_tensor=batch_rev, image_size=list(image_size))[0]

    pred_np = pred_t.detach().cpu().numpy()
    if pred_np.shape[0] == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )
    return (
        pred_np[:, 1:5].astype(np.float32),
        pred_np[:, 0].astype(np.int64),
        pred_np[:, 5].astype(np.float32),
    )


ZoomPredictFn = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]


def group_detections_by_plate(
    boxes_xyxy: np.ndarray,
    class_ids: np.ndarray,
    scores: np.ndarray,
    class_names: Sequence[str],
    frame_bgr: Optional[np.ndarray] = None,
    zoom_predict_fn: Optional[ZoomPredictFn] = None,
    char_iou_thresh: float = 0.45,
) -> Tuple[List[Dict[str, Any]], int]:
    """Group detected characters per plate, triggering Stage-2 crop zoom on sparse distant plates."""
    detections: List[Dict[str, Any]] = []
    for box, cid, sc in zip(boxes_xyxy, class_ids, scores):
        raw_name = str(class_names[int(cid)]) if 0 <= int(cid) < len(class_names) else str(int(cid))
        mapped_char, char_type = map_token_to_arabic(raw_name)
        detections.append(
            {
                "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                "raw_name": raw_name,
                "char": mapped_char,
                "type": char_type,
                "conf": float(sc),
                "center": (0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3]))),
            }
        )

    plate_containers = [d for d in detections if d["type"] == "plate"]
    char_items = [d for d in detections if d["type"] in ("digit", "letter")]

    plates_list: List[Dict[str, Any]] = []
    zoom_calls = 0

    if plate_containers:
        for p in plate_containers:
            px1, py1, px2, py2 = p["box"]
            pw = max(1.0, px2 - px1)
            ph = max(1.0, py2 - py1)
            matched = [
                c
                for c in char_items
                if (px1 - pw * 0.15 <= c["center"][0] <= px2 + pw * 0.15)
                and (py1 - ph * 0.25 <= c["center"][1] <= py2 + ph * 0.25)
            ]
            matched = filter_overlapping_char_items(matched, char_iou_thresh=char_iou_thresh)

            if len(matched) < 2 and frame_bgr is not None and zoom_predict_fn is not None:
                fh, fw = frame_bgr.shape[:2]
                cx1 = max(0, int(px1 - pw * 0.08))
                cy1 = max(0, int(py1 - ph * 0.15))
                cx2 = min(fw, int(px2 + pw * 0.08))
                cy2 = min(fh, int(py2 + ph * 0.15))
                if (cx2 - cx1) >= 15 and (cy2 - cy1) >= 8:
                    crop = frame_bgr[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        zoom_calls += 1
                        z_boxes, z_cids, z_scores = zoom_predict_fn(crop)
                        crop_chars: List[Dict[str, Any]] = []
                        for zb, zcid, zsc in zip(z_boxes, z_cids, z_scores):
                            raw_cn = str(class_names[int(zcid)]) if 0 <= int(zcid) < len(class_names) else str(int(zcid))
                            if raw_cn.strip().lower() in REGION_CLASSES:
                                continue
                            mc, mt = map_token_to_arabic(raw_cn)
                            if mt in ("digit", "letter"):
                                bx1 = float(zb[0]) + cx1
                                by1 = float(zb[1]) + cy1
                                bx2 = float(zb[2]) + cx1
                                by2 = float(zb[3]) + cy1
                                crop_chars.append(
                                    {
                                        "box": [bx1, by1, bx2, by2],
                                        "raw_name": raw_cn,
                                        "char": mc,
                                        "type": mt,
                                        "conf": float(zsc),
                                        "center": (0.5 * (bx1 + bx2), 0.5 * (by1 + by2)),
                                    }
                                )
                        crop_chars = filter_overlapping_char_items(crop_chars, char_iou_thresh=char_iou_thresh)
                        if len(crop_chars) > len(matched):
                            matched = crop_chars

            badge_text, canon_text = assemble_egyptian_plate_badge_text(matched) if matched else ("EGY PLATE", "EGY PLATE")
            plates_list.append(
                {
                    "box": np.array(p["box"], dtype=np.float32),
                    "text": badge_text,
                    "canonical": canon_text,
                    "chars": matched,
                    "conf": p["conf"],
                }
            )
    else:
        if not char_items:
            return [], 0
        ordered = sorted(filter_overlapping_char_items(char_items, char_iou_thresh=char_iou_thresh), key=lambda c: c["box"][0])
        clusters: List[List[Dict[str, Any]]] = []
        for c in ordered:
            placed = False
            cx, cy = c["center"]
            for cluster in clusters:
                cl_x1 = min(item["box"][0] for item in cluster)
                cl_x2 = max(item["box"][2] for item in cluster)
                cl_y1 = min(item["box"][1] for item in cluster)
                cl_y2 = max(item["box"][3] for item in cluster)
                cl_h = max(item["box"][3] - item["box"][1] for item in cluster)
                if (cl_y1 - cl_h * 1.2 <= cy <= cl_y2 + cl_h * 1.2) and (cl_x1 - cl_h * 4.0 <= cx <= cl_x2 + cl_h * 4.0):
                    cluster.append(c)
                    placed = True
                    break
            if not placed:
                clusters.append([c])

        for cluster in clusters:
            bx1 = max(0.0, min(c["box"][0] for c in cluster) - 6.0)
            by1 = max(0.0, min(c["box"][1] for c in cluster) - 6.0)
            bx2 = max(c["box"][2] for c in cluster) + 6.0
            by2 = max(c["box"][3] for c in cluster) + 6.0
            badge_text, canon_text = assemble_egyptian_plate_badge_text(cluster)
            plates_list.append(
                {
                    "box": np.array([bx1, by1, bx2, by2], dtype=np.float32),
                    "text": badge_text,
                    "canonical": canon_text,
                    "chars": cluster,
                    "conf": sum(c["conf"] for c in cluster) / len(cluster),
                }
            )

    return plates_list, zoom_calls


def draw_egyptian_plate_overlay(
    frame: np.ndarray,
    plate_box: np.ndarray,
    plate_text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> np.ndarray:
    """Render cyan plate bounding box and dark Arabic text badge directly above the plate."""
    h_frame, w_frame = frame.shape[:2]
    x1 = max(0, int(plate_box[0]))
    y1 = max(0, int(plate_box[1]))
    x2 = min(w_frame, int(plate_box[2]))
    y2 = min(h_frame, int(plate_box[3]))
    plate_w = x2 - x1
    plate_h = y2 - y1
    if plate_w <= 0 or plate_h <= 0:
        return frame

    cv2.rectangle(frame, (x1, y1), (x2, y2), CYAN_BGR, 2)

    dummy_draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    try:
        bbox = dummy_draw.textbbox((0, 0), plate_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
    except Exception:
        text_w = len(plate_text) * 16
        text_h = 24

    pad_x = 16
    pad_y = 6
    badge_w = max(plate_w + 16, text_w + pad_x * 2)
    badge_h = text_h + pad_y * 2 + 6

    badge_x1 = int((x1 + x2) / 2.0 - badge_w / 2.0)
    badge_x2 = badge_x1 + badge_w
    if badge_x1 < 4:
        badge_x2 += 4 - badge_x1
        badge_x1 = 4
    if badge_x2 > w_frame - 4:
        badge_x1 -= badge_x2 - (w_frame - 4)
        badge_x2 = w_frame - 4

    badge_y2 = y1 - 2
    badge_y1 = badge_y2 - badge_h
    if badge_y1 < 4:
        badge_y1 = y1 + 2
        badge_y2 = badge_y1 + badge_h

    badge_x1, badge_y1 = max(0, badge_x1), max(0, badge_y1)
    badge_x2, badge_y2 = min(w_frame, badge_x2), min(h_frame, badge_y2)
    if badge_x2 <= badge_x1 or badge_y2 <= badge_y1:
        return frame

    cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), DARK_BG_BGR, -1)
    cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), CYAN_BGR, 2)

    badge_crop = frame[badge_y1:badge_y2, badge_x1:badge_x2]
    if badge_crop.size > 0:
        pil_img = Image.fromarray(cv2.cvtColor(badge_crop, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        actual_w = badge_x2 - badge_x1
        actual_h = badge_y2 - badge_y1
        pos_x = max(pad_x // 2, (actual_w - text_w) // 2)
        pos_y = max(pad_y // 2, (actual_h - text_h) // 2 - 2)
        draw.text((pos_x, pos_y), plate_text, font=font, fill=CYAN_RGB)
        frame[badge_y1:badge_y2, badge_x1:badge_x2] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return frame


def draw_top_hud(
    frame: np.ndarray,
    active_plates: int,
    total_detections: int,
    fps: float,
    model_tag: str,
) -> np.ndarray:
    """Render semi-transparent top HUD bar matching the LPR comparison overlay style."""
    w = frame.shape[1]
    hud_h = 42
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (12, 12, 16), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, f"LPR [{model_tag}] | {fps:.1f} FPS", (15, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"Plates in View: {active_plates}",
        (w // 2 - 90, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        CYAN_BGR if active_plates > 0 else (180, 180, 180),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(frame, f"Total Detected: {total_detections}", (w - 240, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
    return frame


def process_video_with_lpr(
    model_arg: str,
    weights_path: Path,
    video_path: Path,
    dataset_yaml: Path,
    output_dir: Path,
    output_name: Optional[str] = None,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
    imgsz: int = 640,
    plate_zoom: bool = True,
    zoom_imgsz: int = 416,
    zoom_conf: float = 0.18,
    font_size: int = 26,
    device_arg: str = "auto",
    use_fp16: bool = True,
    show_window: bool = False,
    save_crops: bool = False,
    max_frames: int = 0,
    model_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Run LPR video pipeline on a video file and save annotated MP4 + structured run stats."""
    ds_path = dataset_yaml if dataset_yaml.is_file() else (project_root / dataset_yaml)
    ds_cfg = yaml.safe_load(ds_path.read_text(encoding="utf-8"))
    class_names = [str(x) for x in ds_cfg["class_list"]]
    class_num = int(ds_cfg.get("class_num", len(class_names)))

    if device_arg == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif device_arg == "cuda":
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    image_size = (imgsz, imgsz)
    model, vec2box, meta = load_pytorch_detector(
        model_arg=model_arg,
        ckpt_path=weights_path,
        class_num=class_num,
        image_size=image_size,
        device=device,
    )
    tag = model_tag or f"lpr_{model_arg.replace('-', '')}"
    composer = AugmentationComposer([], list(image_size))
    post_stage1 = PostProcess(vec2box, NMSConfig(min_confidence=conf_thresh, min_iou=iou_thresh, max_bbox=300))

    zoom_predict_fn: Optional[ZoomPredictFn] = None
    if plate_zoom:
        zoom_size = (zoom_imgsz, zoom_imgsz)
        zoom_composer = AugmentationComposer([], list(zoom_size))
        from omegaconf import OmegaConf

        cfg_path = Path(model_arg)
        if not cfg_path.is_file():
            cfg_path = project_root / "yolo" / "config" / "model" / f"{model_arg}.yaml"
        model_cfg = OmegaConf.load(cfg_path)
        zoom_vec2box = Vec2Box(model, model_cfg.anchor, list(zoom_size), device)
        post_stage2 = PostProcess(zoom_vec2box, NMSConfig(min_confidence=zoom_conf, min_iou=iou_thresh, max_bbox=100))

        def zoom_predict_fn(crop_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            return infer_bgr_image(crop_bgr, zoom_composer, model, post_stage2, zoom_size, device, use_fp16)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_dir.mkdir(parents=True, exist_ok=True)
    out_video_path = output_dir / (output_name or f"{video_path.stem}_{tag}.mp4")
    crops_dir = output_dir / f"crops_{tag}"
    if save_crops:
        crops_dir.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (src_w, src_h))
    arabic_font = load_arabic_font(font_size)

    frame_idx = 0
    total_plates_detected = 0
    frames_with_plates = 0
    frames_with_decoded_chars = 0
    total_zoom_calls = 0
    seen_plates: Dict[str, int] = {}
    fps_smooth = fps
    t_start = time.perf_counter()

    try:
        while True:
            if max_frames > 0 and frame_idx >= max_frames:
                break
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame_idx += 1
            t_f0 = time.perf_counter()

            boxes, cids, scores = infer_bgr_image(frame, composer, model, post_stage1, image_size, device, use_fp16)
            grouped, z_calls = group_detections_by_plate(
                boxes,
                cids,
                scores,
                class_names,
                frame_bgr=frame if plate_zoom else None,
                zoom_predict_fn=zoom_predict_fn,
                char_iou_thresh=iou_thresh,
            )
            total_zoom_calls += z_calls

            if grouped:
                frames_with_plates += 1
            if any(len(g["chars"]) > 0 for g in grouped):
                frames_with_decoded_chars += 1

            for p_idx, p_info in enumerate(grouped):
                total_plates_detected += 1
                p_box = p_info["box"]
                p_text = p_info["text"]
                canon = p_info["canonical"]
                seen_plates[canon] = seen_plates.get(canon, 0) + 1

                if save_crops:
                    px1, py1 = max(0, int(p_box[0])), max(0, int(p_box[1]))
                    px2, py2 = min(src_w, int(p_box[2])), min(src_h, int(p_box[3]))
                    crop = frame[py1:py2, px1:px2]
                    if crop.size > 0:
                        safe_tag = "".join(ch for ch in canon if ch.isalnum() or ch in "٠١٢٣٤٥٦٧٨٩")
                        cv2.imwrite(str(crops_dir / f"plate_f{frame_idx:05d}_{p_idx}_{safe_tag}.jpg"), crop)

                frame = draw_egyptian_plate_overlay(frame, p_box, p_text, arabic_font)

            inst_fps = 1.0 / max(time.perf_counter() - t_f0, 1e-4)
            fps_smooth = 0.9 * fps_smooth + 0.1 * inst_fps
            frame = draw_top_hud(frame, len(grouped), total_plates_detected, fps_smooth, model_tag=tag)
            writer.write(frame)

            if show_window:
                disp = frame
                if frame.shape[0] > 900:
                    scale = 900.0 / frame.shape[0]
                    disp = cv2.resize(frame, (int(frame.shape[1] * scale), 900))
                cv2.imshow("Egyptian LPR - YOLOv9", disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        if show_window:
            cv2.destroyAllWindows()

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    avg_fps = frame_idx / elapsed
    top_plates = [{"plate": k, "frames": v} for k, v in sorted(seen_plates.items(), key=lambda kv: -kv[1])[:15]]
    summary = {
        "model": model_arg,
        "tag": tag,
        "ckpt_path": meta["ckpt_path"],
        "params_m": meta["params_m"],
        "device": str(device),
        "fp16": bool(use_fp16 and device.type == "cuda"),
        "source": str(video_path),
        "output_video": str(out_video_path),
        "video_size": [src_w, src_h],
        "reported_total_frames": total_frames,
        "processed_frames": frame_idx,
        "elapsed_sec": round(elapsed, 2),
        "avg_fps": round(avg_fps, 2),
        "plate_zoom": bool(plate_zoom),
        "stage2_zoom_calls": total_zoom_calls,
        "total_plate_detections": total_plates_detected,
        "frames_with_plates": frames_with_plates,
        "frames_with_decoded_chars": frames_with_decoded_chars,
        "unique_plate_readings": len(seen_plates),
        "top_plates": top_plates,
    }
    print(
        f"[{tag}] frames={frame_idx}, elapsed={elapsed:.1f}s, avg_fps={avg_fps:.1f}, "
        f"plates={total_plates_detected}, zoom_calls={total_zoom_calls}, "
        f"unique={len(seen_plates)}, out={out_video_path}",
        flush=True,
    )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Arabic LPR video inference with YOLOv9 checkpoints.")
    parser.add_argument("--model", required=True, help="Model name (e.g. v9-t, v9-s, v9-m).")
    parser.add_argument("--weights", type=Path, required=True, help="Checkpoint file or run folder (e.g. runs/train/lpr_v9m_200ep).")
    parser.add_argument("--source", type=Path, required=True, help="Input video file path (.mp4, .mov, .avi).")
    parser.add_argument("--dataset", type=Path, default=Path("yolo/config/dataset/arabic_lpr.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/predict_lpr"))
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--model-tag", default=None)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--plate-zoom", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zoom-imgsz", type=int, default=416)
    parser.add_argument("--zoom-conf", type=float, default=0.18)
    parser.add_argument("--font-size", type=int, default=26)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save-crops", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--stats-json", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = process_video_with_lpr(
        model_arg=args.model,
        weights_path=args.weights,
        video_path=args.source,
        dataset_yaml=args.dataset,
        output_dir=args.output_dir,
        output_name=args.output_name,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        plate_zoom=args.plate_zoom,
        zoom_imgsz=args.zoom_imgsz,
        zoom_conf=args.zoom_conf,
        font_size=args.font_size,
        device_arg=args.device,
        use_fp16=args.fp16,
        show_window=args.show,
        save_crops=args.save_crops,
        max_frames=args.max_frames,
        model_tag=args.model_tag,
    )
    if args.stats_json is not None:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

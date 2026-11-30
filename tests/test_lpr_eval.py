"""Unit and integration tests for Arabic LPR GPU evaluator and Egyptian plate-string decoding."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.eval_lpr_gpu import (
    evaluate_lpr_sequences,
    filter_character_cross_class_nms,
    levenshtein_distance,
    main as eval_lpr_main,
    sort_plate_tokens,
)
from yolo.model.yolo import create_model
from omegaconf import OmegaConf


LPR_CLASSES = [
    "1", "2", "3", "4", "5", "6", "7", "7aah", "8", "9",
    "Beh", "Een", "F", "Heeh", "Kaaf", "Laam", "License Plate", "Meem",
    "Noon", "Q", "R", "Saad", "Seen", "Taa", "Wow", "Yeeh",
    "alef", "car", "daal", "geem",
]


def test_sort_plate_tokens_egyptian_layout_and_nms():
    # Layout matching 5486YGD: digits L->R (5,4,8,6) + letters R->L (daal, geem, Yeeh)
    boxes = np.array(
        [
            [50, 50, 80, 90],    # 5
            [90, 50, 120, 90],   # 4
            [130, 50, 160, 90],  # 8
            [132, 51, 159, 89],  # overlapping duplicate collision ("3", lower score)
            [170, 50, 200, 90],  # 6
            [240, 50, 270, 90],  # Yeeh (leftmost letter -> last in RTL)
            [280, 50, 310, 90],  # geem (middle)
            [320, 50, 350, 90],  # daal (rightmost letter -> first in RTL)
            [10, 10, 380, 120],  # License Plate
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.9, 0.92, 0.41, 0.9, 0.88, 0.87, 0.91, 0.95], dtype=np.float32)
    cids = np.array(
        [
            LPR_CLASSES.index("5"),
            LPR_CLASSES.index("4"),
            LPR_CLASSES.index("8"),
            LPR_CLASSES.index("3"),
            LPR_CLASSES.index("6"),
            LPR_CLASSES.index("Yeeh"),
            LPR_CLASSES.index("geem"),
            LPR_CLASSES.index("daal"),
            LPR_CLASSES.index("License Plate"),
        ],
        dtype=np.int64,
    )

    p_boxes, _, c_boxes, _, c_cids = filter_character_cross_class_nms(
        boxes, scores, cids, LPR_CLASSES, conf_thresh=0.25, char_iou_thresh=0.45
    )
    assert len(p_boxes) == 1
    assert len(c_boxes) == 7

    seq = sort_plate_tokens(c_boxes, [LPR_CLASSES[int(c)] for c in c_cids])
    assert seq["digits"] == ["5", "4", "8", "6"]
    assert seq["letters"] == ["daal", "geem", "Yeeh"]
    assert seq["canonical"] == "5 4 8 6 | daal geem Yeeh"
    assert levenshtein_distance(seq["tokens"], ["5", "4", "8", "6", "daal", "geem", "Yeeh"]) == 0
    assert levenshtein_distance(["5", "4", "8"], ["5", "4", "8", "6"]) == 1


def test_evaluate_lpr_sequences_boxed_and_cropped():
    gt_boxes = np.array(
        [
            [20, 20, 220, 100],   # License Plate
            [30, 30, 50, 80],     # 3
            [60, 30, 80, 80],     # 4
            [150, 30, 175, 80],   # Beh
            [180, 30, 205, 80],   # alef
        ],
        dtype=np.float32,
    )
    gt_cids = np.array(
        [
            LPR_CLASSES.index("License Plate"),
            LPR_CLASSES.index("3"),
            LPR_CLASSES.index("4"),
            LPR_CLASSES.index("Beh"),
            LPR_CLASSES.index("alef"),
        ],
        dtype=np.int64,
    )

    records = [
        {
            "file_name": "img_boxed.jpg",
            "gt_boxes": gt_boxes,
            "gt_cids": gt_cids,
            "pred_boxes": gt_boxes.copy(),
            "pred_scores": np.full((5,), 0.9, dtype=np.float32),
            "pred_cids": gt_cids.copy(),
        },
        {
            "file_name": "img_cropped_err.jpg",
            "gt_boxes": gt_boxes[1:].copy(),
            "gt_cids": gt_cids[1:].copy(),
            "pred_boxes": gt_boxes[1:4].copy(),  # misses final 'alef'
            "pred_scores": np.full((3,), 0.9, dtype=np.float32),
            "pred_cids": gt_cids[1:4].copy(),
        },
    ]
    res = evaluate_lpr_sequences(records, LPR_CLASSES, conf_thresh=0.25)
    assert res["evaluated_plates"] == 2
    assert res["exact_match_plates"] == 1
    assert res["plate_exact_acc_pct"] == 50.0
    assert res["digit_seq_acc_pct"] == 100.0
    assert res["letter_seq_acc_pct"] == 50.0
    # 1 deletion out of 8 total GT chars -> 12.5% CER
    assert res["cer_pct"] == 12.5


def test_eval_lpr_gpu_cli_e2e_cpu(tmp_path):
    ds_root = tmp_path / "lpr_coco"
    val_dir = ds_root / "images" / "val"
    val_dir.mkdir(parents=True)
    img_path = val_dir / "sample.jpg"
    Image.new("RGB", (128, 128), (120, 120, 120)).save(img_path)

    coco_payload = {
        "categories": [{"id": i, "name": n} for i, n in enumerate(LPR_CLASSES)],
        "images": [{"id": 1, "file_name": "sample.jpg", "width": 128, "height": 128}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [16.0, 32.0, 24.0, 48.0], "area": 1152.0, "iscrowd": 0},
        ],
    }
    ann_path = ds_root / "annotations" / "instances_val.json"
    ann_path.parent.mkdir(parents=True)
    ann_path.write_text(json.dumps(coco_payload), encoding="utf-8")

    ds_yaml = tmp_path / "arabic_lpr.yaml"
    ds_yaml.write_text(
        json.dumps(
            {
                "path": ds_root.as_posix(),
                "train": "train",
                "validation": "val",
                "class_num": 30,
                "class_list": LPR_CLASSES,
                "auto_download": None,
            }
        ),
        encoding="utf-8",
    )

    cfg = OmegaConf.load(project_root / "yolo" / "config" / "model" / "v9-t.yaml")
    model = create_model(cfg, weight_path=None, class_num=30).eval()
    ckpt_path = tmp_path / "v9t_lpr.ckpt"
    torch.save({"state_dict": {f"ema.model.{k}": v for k, v in model.model.state_dict().items()}}, ckpt_path)

    out_md = tmp_path / "report.md"
    out_json = tmp_path / "report.json"
    rc = eval_lpr_main(
        [
            "--models",
            f"v9-t=v9-t:{ckpt_path}",
            "--dataset",
            str(ds_yaml),
            "--imgsz",
            "128",
            "--device",
            "cpu",
            "--no-fp16",
            "--batch-size",
            "1",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--output-md",
            str(out_md),
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_md.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["models"]) == 1
    assert data["models"][0]["meta"]["stripped_aux_params"] > 0
    assert len(data["models"][0]["coco"]["per_class_ap"]) == 30


def test_lazy_early_stopping_patience_wiring():
    from hydra import compose, initialize
    from lightning.pytorch.callbacks import EarlyStopping
    from yolo.lazy import main as lazy_main
    from yolo.utils.logging_utils import setup

    with initialize(config_path="../yolo/config", version_base=None):
        cfg_off = compose(config_name="config", overrides=["task=train", "use_wandb=False"])
        cfg_on = compose(
            config_name="config",
            overrides=["task=train", "use_wandb=False", "task.early_stopping_patience=30", "task.epoch=200"],
        )

    assert int(cfg_off.task.early_stopping_patience) == 0
    assert int(cfg_on.task.early_stopping_patience) == 30
    assert float(cfg_on.task.early_stopping_min_delta) == 0.0001
    assert EarlyStopping is not None
    assert callable(lazy_main)
    assert callable(setup)


def test_demo_lpr_video_grouping_and_stage2_zoom():
    import cv2
    from inference.demo_lpr_video import (
        draw_egyptian_plate_overlay,
        group_detections_by_plate,
        load_arabic_font,
    )

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    # Full-frame pass finds only License Plate box (triggers Stage-2 zoom)
    boxes = np.array([[100.0, 100.0, 220.0, 140.0]], dtype=np.float32)
    cids = np.array([LPR_CLASSES.index("License Plate")], dtype=np.int64)
    scores = np.array([0.88], dtype=np.float32)

    zoom_calls = []

    def fake_zoom(crop_bgr):
        zoom_calls.append(crop_bgr.shape)
        # Inside crop: digits '4','5' on left, letters 'r','wow','alef' left-to-right on right (RTL 'alef wow r')
        z_boxes = np.array(
            [
                [15, 10, 25, 35],   # 4
                [30, 10, 40, 35],   # 5
                [60, 10, 72, 35],   # R (leftmost letter)
                [76, 10, 88, 35],   # Wow (middle)
                [92, 10, 104, 35],  # alef (rightmost)
            ],
            dtype=np.float32,
        )
        z_cids = np.array(
            [
                LPR_CLASSES.index("4"),
                LPR_CLASSES.index("5"),
                LPR_CLASSES.index("R"),
                LPR_CLASSES.index("Wow"),
                LPR_CLASSES.index("alef"),
            ],
            dtype=np.int64,
        )
        z_scores = np.array([0.9, 0.85, 0.8, 0.82, 0.87], dtype=np.float32)
        return z_boxes, z_cids, z_scores

    grouped, zoom_count = group_detections_by_plate(
        boxes, cids, scores, LPR_CLASSES, frame_bgr=frame, zoom_predict_fn=fake_zoom
    )
    assert zoom_count == 1
    assert len(zoom_calls) == 1
    assert len(grouped) == 1
    assert grouped[0]["text"] == "٤٥  ر و أ"
    assert grouped[0]["canonical"] == "٤٥ | أ و ر"

    rendered = draw_egyptian_plate_overlay(frame.copy(), grouped[0]["box"], grouped[0]["text"], load_arabic_font(20))
    assert rendered.shape == frame.shape
    assert np.any(rendered != 0)


def test_demo_lpr_video_cli_e2e_cpu(tmp_path):
    import cv2
    from inference.demo_lpr_video import main as demo_lpr_main

    video_path = tmp_path / "mini_lpr.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (128, 128))
    for i in range(3):
        frame = np.full((128, 128, 3), 40 * (i + 1), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    ds_yaml = tmp_path / "arabic_lpr.yaml"
    ds_yaml.write_text(
        json.dumps(
            {
                "path": tmp_path.as_posix(),
                "train": "train",
                "validation": "val",
                "class_num": 30,
                "class_list": LPR_CLASSES,
                "auto_download": None,
            }
        ),
        encoding="utf-8",
    )
    cfg = OmegaConf.load(project_root / "yolo" / "config" / "model" / "v9-t.yaml")
    model = create_model(cfg, weight_path=None, class_num=30).eval()
    ckpt_path = tmp_path / "v9t_lpr.ckpt"
    torch.save({"state_dict": {f"ema.model.{k}": v for k, v in model.model.state_dict().items()}}, ckpt_path)

    out_dir = tmp_path / "out"
    stats_json = tmp_path / "stats.json"
    rc = demo_lpr_main(
        [
            "--model",
            "v9-t",
            "--weights",
            str(ckpt_path),
            "--source",
            str(video_path),
            "--dataset",
            str(ds_yaml),
            "--output-dir",
            str(out_dir),
            "--output-name",
            "mini_out.mp4",
            "--imgsz",
            "128",
            "--zoom-imgsz",
            "128",
            "--device",
            "cpu",
            "--no-fp16",
            "--stats-json",
            str(stats_json),
        ]
    )
    assert rc == 0
    assert (out_dir / "mini_out.mp4").is_file()
    stats = json.loads(stats_json.read_text(encoding="utf-8"))
    assert stats["processed_frames"] == 3

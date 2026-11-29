"""Unit and integration tests for IMPROVEMENT_PLAN.md Phases 0, 1, 3, and 7."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv
import torch
from hydra import compose, initialize
from omegaconf import OmegaConf

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from inference.demo_stream_count import run_stream_pipeline
from inference.detector_ov import OpenVINODetector, default_throughput_streams
from scripts.benchmark_compare import collect_cpu_info, run_benchmark_suite
from scripts.export_openvino import ExportYOLOWrapper, export_pipeline, slice_detection_head_classes
from scripts.init_subset_head import init_subset_head_model
from yolo.model.yolo import create_model
from yolo.utils.dataset_utils import scale_segmentation
from yolo.utils.model_utils import build_idx_to_id, predicts_to_json


def test_phase0_eval_classes_and_per_class_ap(tmp_path: Path):
    """Verify --eval-classes filters GT + predictions and computes per-class AP even for 15-class/2-class models on larger COCO GT."""
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True)
    for i in range(2):
        frame = np.full((128, 128, 3), 120 + i * 20, dtype=np.uint8)
        cv2.imwrite(str(img_dir / f"{i+1:012d}.jpg"), frame)

    # Full 4-category COCO annotation with non-contiguous category IDs (1, 10, 15, 77)
    ann_path = tmp_path / "instances_val.json"
    ann_path.write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 1, "name": "person"},
                    {"id": 10, "name": "traffic light"},
                    {"id": 15, "name": "bench"},
                    {"id": 77, "name": "cell phone"},
                ],
                "images": [
                    {"id": 1, "file_name": "000000000001.jpg", "width": 128, "height": 128},
                    {"id": 2, "file_name": "000000000002.jpg", "width": 128, "height": 128},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "area": 1600, "iscrowd": 0},
                    {"id": 2, "image_id": 2, "category_id": 77, "bbox": [20, 20, 30, 30], "area": 900, "iscrowd": 0},
                ],
            }
        ),
        encoding="utf-8",
    )

    exp_res = export_pipeline(
        model_arg="v9-t",
        class_num_arg=4,
        class_names_arg="person,traffic light,bench,cell phone",
        keep_class_indices_arg="0,3",
        image_size=(128, 128),
        output_dir=tmp_path / "exp_sliced",
        name="sliced2",
    )
    assert exp_res["meta"]["class_num"] == 2
    assert exp_res["meta"]["class_names"] == ["person", "cell phone"]
    assert exp_res["meta"]["sliced_from_class_indices"] == [0, 3]

    report = run_benchmark_suite(
        model_specs=[f"sliced2={exp_res['xml_path']}"],
        val_images=img_dir,
        val_ann=ann_path,
        eval_classes=["person", "cell phone"],
        max_eval_images=2,
        threads=2,
        async_requests=1,
        warmup=1,
        iters=3,
        output_md=tmp_path / "bench.md",
        output_json=tmp_path / "bench.json",
        isolated=False,
    )
    res = report["results"][0]
    assert res["evaluated_classes"] == ["person", "cell phone"]
    assert set(res["per_class_ap"].keys()) == {"person", "cell phone"}
    assert res["per_class_ap"]["cell phone"]["category_id"] == 77
    assert "Host CPU Probe" in (tmp_path / "bench.md").read_text(encoding="utf-8")


def test_phase1_slice_equivalence_and_early_filter(tmp_path: Path):
    """Phase 1.3 slice yields bit-identical scores for kept rows; Phase 1.4 pre-NMS filter isolates kept classes."""
    with initialize(config_path="../yolo/config", version_base=None):
        cfg = compose(config_name="config", overrides=["model=v9-t", "weight=False"])
    model_full = create_model(cfg.model, weight_path=None, class_num=80).eval()
    model_full.strip_auxiliary_branches()

    keep_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 67]
    import copy

    model_sliced = copy.deepcopy(model_full).eval()
    sliced_heads = slice_detection_head_classes(model_sliced, keep_idx)
    assert sliced_heads == 3
    assert model_sliced.num_classes == 15

    wrapper_full = ExportYOLOWrapper(model_full, (128, 128), [8, 16, 32]).eval()
    wrapper_sliced = ExportYOLOWrapper(model_sliced, (128, 128), [8, 16, 32]).eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        b_full, s_full = wrapper_full(x)
        b_sliced, s_sliced = wrapper_sliced(x)

    torch.testing.assert_close(b_sliced, b_full, rtol=0.0, atol=0.0)
    torch.testing.assert_close(s_sliced, s_full[:, :, keep_idx], rtol=0.0, atol=0.0)

    # Test pre-NMS class filter and headless stream mode
    exp = export_pipeline(
        model_arg="v9-t",
        class_num_arg=80,
        image_size=(128, 128),
        output_dir=tmp_path / "exp_80",
        name="v9t_80",
    )
    det = OpenVINODetector(exp["xml_path"], num_threads=2, allowed_classes=["Person", "Cell phone"])
    assert det.allowed_class_ids.tolist() == [0, 67]
    _, geom = det.prepare_input(np.zeros((128, 128, 3), dtype=np.uint8))
    fake_boxes = np.array([[[10, 10, 50, 50], [15, 15, 55, 55]]], dtype=np.float32)
    fake_scores = np.zeros((1, 2, 80), dtype=np.float32)
    fake_scores[0, 0, 16] = 0.99  # Dog/Bird (not allowed)
    fake_scores[0, 1, 67] = 0.85  # Cell phone (allowed)
    filtered = det.postprocess(fake_boxes, fake_scores, geom, conf_threshold=0.25)
    assert len(filtered) == 1
    assert int(filtered.class_id[0]) == 67

    # Headless stream pipeline (no output video, no display)
    vid_path = tmp_path / "headless.mp4"
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (128, 128))
    for _ in range(3):
        vw.write(np.zeros((128, 128, 3), dtype=np.uint8))
    vw.release()
    stats = run_stream_pipeline(
        model_xml=Path(exp["xml_path"]),
        source=str(vid_path),
        num_threads=2,
        async_requests=0,
        output_video=None,
        display=False,
        target_classes=["Person", "Cell phone"],
    )
    assert stats["frames_processed"] == 3
    assert 1 <= default_throughput_streams() <= 4


def test_phase3_subset_idx_mapping_v9tc15_and_warm_start(tmp_path: Path):
    """Phase 3: config-driven IDX_TO_ID, v9-t-c15 model shapes, warm-start script, and empty-segmentation fallback."""
    ann_file = tmp_path / "annotations" / "instances_val2017.json"
    ann_file.parent.mkdir(parents=True)
    ann_file.write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 1, "name": "person"},
                    {"id": 15, "name": "bench"},
                    {"id": 77, "name": "cell phone"},
                ]
            }
        ),
        encoding="utf-8",
    )
    ds_cfg = OmegaConf.create({"path": str(tmp_path), "validation": "val2017", "class_num": 3})
    idx_map = build_idx_to_id(ds_cfg)
    assert idx_map == [1, 15, 77]

    preds = [torch.tensor([[2.0, 10.0, 20.0, 50.0, 60.0, 0.9]])]
    rev = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])
    out_json = predicts_to_json(["000000000042.jpg"], preds, rev, idx_to_id=idx_map)
    assert out_json[0]["category_id"] == 77
    assert out_json[0]["image_id"] == 42

    # Verify empty segmentation falls back cleanly to bbox
    seg = scale_segmentation(
        [{"category_id": 0, "segmentation": [], "bbox": [10, 20, 30, 40]}],
        {"width": 100, "height": 100},
    )
    assert len(seg) == 1 and len(seg[0]) == 9

    # Verify v9-t-c15 builds with class_neck=64 and override class_neck=48
    with initialize(config_path="../yolo/config", version_base=None):
        c15_cfg = compose(config_name="config", overrides=["model=v9-t-c15", "dataset.class_num=15", "weight=False"])
        c15_48_cfg = compose(
            config_name="config",
            overrides=["model=v9-t-c15", "model.class_neck=48", "dataset.class_num=15", "weight=False"],
        )
    m64 = create_model(c15_cfg.model, weight_path=None, class_num=15).eval()
    m48 = create_model(c15_48_cfg.model, weight_path=None, class_num=15).eval()
    main64 = m64.model[m64.layer_index["Main"] - 1]
    main48 = m48.model[m48.layer_index["Main"] - 1]
    assert main64.heads[0].class_conv[0].conv.out_channels == 64
    assert main48.heads[0].class_conv[0].conv.out_channels == 48
    assert main48.heads[0].class_conv[2].out_channels == 15

    # Warm-start from synthetic 80-class v9-t checkpoint into 15-class class_neck=48
    with initialize(config_path="../yolo/config", version_base=None):
        v9t_cfg = compose(config_name="config", overrides=["model=v9-t", "weight=False"])
    v9t = create_model(v9t_cfg.model, weight_path=None, class_num=80).eval()
    src_ckpt = tmp_path / "v9t_80.pt"
    torch.save(v9t.model.state_dict(), src_ckpt)

    warm_model, stats = init_subset_head_model(
        source_model_arg="v9-t",
        target_model_arg="v9-t-c15",
        weights_path=src_ckpt,
        keep_indices=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 67],
        class_neck=48,
    )
    assert stats["target_class_num"] == 15
    assert stats["class_neck"] == 48
    with torch.no_grad():
        out = warm_model(torch.randn(1, 3, 128, 128))
    assert out["Main"][0][0].shape[1] == 15

    cpu_info = collect_cpu_info(core_limit=2)
    assert cpu_info["logical_cores"] >= 1
    assert isinstance(cpu_info["optimization_capabilities"], list)


def test_phase5_pruning_stem_protection_kd_and_ckpt_roundtrip(tmp_path: Path):
    """Verify protect_stem_layers keeps backbone intact, KD measures runtime pruned channels, and pruned ckpts reload unfrozen."""
    from scripts.prune_model import prune_yolo_model
    from yolo.tools.data_loader import create_dataloader
    from yolo.tools.distillation import KnowledgeDistillationLoss
    from yolo.tools.solver import TrainModel, ValidateModel

    with initialize(config_path="../yolo/config", version_base=None):
        cfg_n32 = compose(
            config_name="config",
            overrides=["model=v9-t-c15", "model.class_neck=32", "dataset.class_num=15", "weight=False"],
        )
        cfg_n80 = compose(
            config_name="config",
            overrides=["model=v9-t-c15", "model.class_neck=80", "dataset.class_num=15", "weight=False"],
        )

    student = create_model(cfg_n32.model, weight_path=None, class_num=15).eval()
    stem_shapes_before = [tuple(p.shape) for idx in range(9) for p in student.model[idx].parameters()]
    stats = prune_yolo_model(
        student,
        pruning_ratio=0.15,
        importance_type="l1",
        image_size=128,
        round_to=8,
        protect_stem_layers=9,
    )
    assert stats["pruned_params"] < stats["base_params"]
    stem_shapes_after = [tuple(p.shape) for idx in range(9) for p in student.model[idx].parameters()]
    assert stem_shapes_after == stem_shapes_before

    # Save pruned model with frozen stem parameters, reload in TrainModel -> must unfreeze when freeze_layers=0
    for idx in range(9):
        for p in student.model[idx].parameters():
            p.requires_grad_(False)
    pruned_ckpt = tmp_path / "pruned_frozen_stem.pt"
    torch.save({"pruned_model": student, "class_num": 15, "class_neck": 32}, pruned_ckpt)

    # KD builds adapters cleanly from runtime pruned student channels -> unpruned n80 teacher
    teacher = create_model(cfg_n80.model, weight_path=None, class_num=15).eval()
    kd = KnowledgeDistillationLoss(student=student, teacher=teacher, lambda_kd=1.0)
    assert len(kd.adapters) == 3
    assert kd.adapters["P5"].in_channels <= 128
    assert kd.adapters["P5"].out_channels == 128

    with initialize(config_path="../yolo/config", version_base=None):
        train_cfg = compose(
            config_name="config",
            overrides=[
                "task=train",
                "model=v9-t-c15",
                "model.class_neck=32",
                "dataset=coco",
                f"weight={pruned_ckpt.as_posix()}",
                "image_size=[128,128]",
                "task.data.cpu_num=0",
                "task.validation.data.cpu_num=0",
                "+task.freeze_layers=0",
                "use_wandb=False",
                "use_tensorboard=False",
            ],
        )
    # Build TrainModel directly with patched dataloader paths? Use mock dataset paths via tests/data.
    train_cfg.dataset.path = str(project_root / "tests" / "data")
    train_cfg.dataset.train = "train"
    train_cfg.dataset.validation = "val"
    train_cfg.dataset.class_num = 15
    trainer_mod = TrainModel(train_cfg)
    assert all(p.requires_grad for p in trainer_mod.model.model[0].parameters())
    assert trainer_mod.train_loader.persistent_workers is False

    # Validate checkpoint save clears hooks and reloads for OpenVINO export
    trainer_mod.model.model[12].register_forward_hook(lambda m, i, o: None)
    saved_ckpt = {"state_dict": {f"ema.{k}": v for k, v in trainer_mod.model.state_dict().items()}}
    trainer_mod.on_save_checkpoint(saved_ckpt)
    assert "pruned_model" in saved_ckpt
    assert saved_ckpt["class_num"] == 15
    assert all(len(m._forward_hooks) == 0 for m in saved_ckpt["pruned_model"].modules())

    reloaded_ckpt_path = tmp_path / "reloaded_pruned.ckpt"
    torch.save(saved_ckpt, reloaded_ckpt_path)
    exp_res = export_pipeline(
        model_arg="v9-t-c15",
        weights_arg=str(reloaded_ckpt_path),
        class_num_arg=15,
        class_neck_arg=32,
        image_size=(128, 128),
        output_dir=tmp_path / "exp_pruned",
        name="pruned_ov",
    )
    assert Path(exp_res["xml_path"]).is_file()

    # ValidateModel AMP safety: validation_step runs decode/PostProcess cleanly outside autocast
    val_loader = create_dataloader(train_cfg.task.validation.data, train_cfg.dataset, "validation")
    assert val_loader.persistent_workers is False
    val_mod = ValidateModel(train_cfg).eval()
    val_mod.setup("validate")
    dummy_imgs = torch.zeros(1, 3, 128, 128)
    dummy_targets = torch.zeros(1, 1, 5)
    dummy_targets[:, :, 0] = -1
    dummy_rev = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])
    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        preds, _ = val_mod.validation_step((1, dummy_imgs, dummy_targets, dummy_rev, ["000000000001.jpg"]), 0)
    assert len(preds) == 1
    assert preds[0].dtype == torch.float32


def test_phase6_protect_layers_aux_strip_and_logit_kd(tmp_path):
    """Verify --protect-layers protection, teacher aux stripping, and feature_weight=0 foreground KD."""
    from hydra import compose, initialize
    from scripts.prune_model import main as prune_main
    from yolo.model.yolo import create_model
    from yolo.tools.distillation import KnowledgeDistillationLoss

    with initialize(config_path="../yolo/config", version_base=None):
        cfg_n32 = compose(
            config_name="config",
            overrides=["model=v9-t-c15", "model.class_neck=32", "dataset.class_num=15", "weight=False"],
        )
        cfg_n80 = compose(
            config_name="config",
            overrides=["model=v9-t-c15", "model.class_neck=80", "dataset.class_num=15", "weight=False"],
        )

    ref_student = create_model(cfg_n32.model, weight_path=None, class_num=15).eval()
    p3_out_channels_before = [m.out_channels for m in ref_student.model[15].modules() if isinstance(m, torch.nn.Conv2d)]
    a3_out_channels_before = [m.out_channels for m in ref_student.model[29].modules() if isinstance(m, torch.nn.Conv2d)]
    p3_out_c_before = ref_student.model[15].out_c
    a3_out_c_before = ref_student.model[29].out_c

    out_ckpt = tmp_path / "pruned_p3_prot.pt"
    rc = prune_main(
        [
            "--model",
            "v9-t-c15",
            "--class-num",
            "15",
            "--class-neck",
            "32",
            "--pruning-ratio",
            "0.20",
            "--importance",
            "l1",
            "--image-size",
            "128",
            "--round-to",
            "4",
            "--protect-stem-layers",
            "9",
            "--protect-layers",
            "15,29",
            "--output",
            str(out_ckpt),
        ]
    )
    assert rc == 0
    payload = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    assert payload["protect_layers"] == [15, 29]
    assert payload["stats"]["pruned_params"] < payload["stats"]["base_params"]
    student = payload["pruned_model"].train()
    assert student.model[15].out_c == p3_out_c_before
    assert student.model[29].out_c == a3_out_c_before
    assert [m.out_channels for m in student.model[15].modules() if isinstance(m, torch.nn.Conv2d)] == p3_out_channels_before
    assert [m.out_channels for m in student.model[29].modules() if isinstance(m, torch.nn.Conv2d)] == a3_out_channels_before

    raw_teacher = create_model(cfg_n80.model, weight_path=None, class_num=15).eval()
    raw_teacher_layers = len(raw_teacher.model)
    kd = KnowledgeDistillationLoss(
        student=student,
        teacher=raw_teacher,
        lambda_kd=1.0,
        feature_weight=0.0,
        logit_weight=1.0,
    )
    assert len(kd.adapters) == 0
    assert kd.matched_tags == []
    assert len(kd.teacher_wrapper.teacher.model) < raw_teacher_layers

    dummy_x = torch.randn(1, 3, 128, 128)
    student.zero_grad()
    student_out = student(dummy_x)
    kd_loss, metrics = kd(dummy_x, student_out)
    assert metrics["Loss/KDFeatLoss"] == 0.0
    assert metrics["Loss/KDLogitLoss"] > 0.0
    assert torch.isfinite(kd_loss)
    kd_loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in student.parameters())
    assert all(p.grad is None for p in kd.teacher_wrapper.parameters())

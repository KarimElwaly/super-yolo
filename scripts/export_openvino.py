"""Export YOLOv9 PyTorch models (vanilla, -opt, -p2, or pruned) to ONNX & OpenVINO FP16/INT8."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import nncf
import numpy as np
import onnx
import onnxruntime as ort
import onnxsim
import openvino as ov
import torch
import yaml
from omegaconf import OmegaConf
from torch import nn

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from inference.detector_ov import letterbox_bgr
from yolo.model.module import MultiheadDetection, RepConv
from yolo.model.yolo import YOLO, create_model
from yolo.utils.bounding_box_utils import generate_anchors


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class ExportYOLOWrapper(nn.Module):
    """Static-shape export wrapper stripping AUX branches and decoding (boxes, scores)."""

    def __init__(self, yolo_model: YOLO, image_size: Tuple[int, int], strides: Sequence[int]):
        super().__init__()
        self.yolo_model = yolo_model
        anchor_grid, scaler = generate_anchors(list(image_size), list(strides))
        self.register_buffer("anchor_grid", anchor_grid.float().unsqueeze(0))  # [1, N, 2]
        self.register_buffer("scaler", scaler.float().view(1, -1, 1))  # [1, N, 1]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.yolo_model(x)
        main_heads = out["Main"]
        cls_list: List[torch.Tensor] = []
        vec_list: List[torch.Tensor] = []
        for cls_x, _anc_x, vec_x in main_heads:
            cls_list.append(cls_x.flatten(2).transpose(1, 2))
            vec_list.append(vec_x.flatten(2).transpose(1, 2))
        all_cls = torch.cat(cls_list, dim=1)
        all_vec = torch.cat(vec_list, dim=1)

        pred_ltrb = all_vec * self.scaler
        lt, rb = pred_ltrb.split(2, dim=-1)
        boxes = torch.cat([self.anchor_grid - lt, self.anchor_grid + rb], dim=-1)
        scores = torch.sigmoid(all_cls)
        return boxes, scores


def _resolve_model_cfg(model_arg: str):
    p = Path(model_arg)
    if not p.is_file():
        p = project_root / "yolo" / "config" / "model" / f"{model_arg}.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"Model YAML config not found: {model_arg} ({p})")
    return OmegaConf.load(p)


def _resolve_class_info(
    dataset_arg: Optional[str],
    class_num_arg: Optional[int],
    class_names_arg: Optional[str],
    ckpt_class_num: Optional[int] = None,
) -> Tuple[int, List[str]]:
    if dataset_arg:
        ds_path = Path(dataset_arg)
        if not ds_path.is_file():
            ds_path = project_root / "yolo" / "config" / "dataset" / f"{dataset_arg}.yaml"
        if not ds_path.is_file():
            raise FileNotFoundError(f"Dataset YAML not found: {dataset_arg} ({ds_path})")
        with open(ds_path, "r", encoding="utf-8") as fh:
            ds_cfg = yaml.safe_load(fh) or {}
        names = [str(x) for x in ds_cfg.get("class_list", [])]
        cnum = int(ds_cfg.get("class_num", len(names) or 80))
        return cnum, names

    if class_names_arg:
        p = Path(class_names_arg)
        if p.is_file():
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
            names = [str(x) for x in (raw.get("class_list", raw) if isinstance(raw, dict) else raw)]
        else:
            names = [c.strip() for c in class_names_arg.split(",") if c.strip()]
        return int(class_num_arg or len(names)), names

    cnum = int(class_num_arg or ckpt_class_num or 80)
    if cnum == 80:
        coco_yaml = project_root / "yolo" / "config" / "dataset" / "coco.yaml"
        if coco_yaml.is_file():
            with open(coco_yaml, "r", encoding="utf-8") as fh:
                ds_cfg = yaml.safe_load(fh) or {}
            names = [str(x) for x in ds_cfg.get("class_list", [])]
            if len(names) == 80:
                return 80, names
    return cnum, [f"class_{i}" for i in range(cnum)]


def _load_yolo_for_export(
    model_arg: str,
    weights_arg: Optional[str],
    class_num: int,
    class_neck: Optional[int] = None,
) -> Tuple[YOLO, Any, str]:
    model_cfg = _resolve_model_cfg(model_arg)
    if class_neck is not None:
        OmegaConf.set_struct(model_cfg, False)
        model_cfg.class_neck = int(class_neck)
    weight_source = "random_init"

    if weights_arg and weights_arg.lower() not in {"none", "false", "null"}:
        if weights_arg.lower() in {"true", "auto"}:
            model = create_model(model_cfg, weight_path=True, class_num=class_num, partial_load=False)
            weight_source = f"weights/{model_cfg.name}.pt"
        else:
            wpath = Path(weights_arg)
            if not wpath.is_file():
                raise FileNotFoundError(f"Checkpoint file not found: {wpath}")
            ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and "pruned_model" in ckpt:
                model = ckpt["pruned_model"]
                sd = ckpt.get("state_dict")
                if isinstance(sd, dict) and sd:
                    if any(k.startswith("ema.model.") for k in sd):
                        mapped = {k[len("ema.") :]: v for k, v in sd.items() if k.startswith("ema.model.")}
                        model.load_state_dict(mapped, strict=True)
                    elif any(k.startswith("model.model.") for k in sd):
                        mapped = {k[len("model.") :]: v for k, v in sd.items() if k.startswith("model.model.")}
                        model.load_state_dict(mapped, strict=True)
                weight_source = str(wpath)
            else:
                model = create_model(model_cfg, weight_path=wpath, class_num=class_num, partial_load=False)
                weight_source = str(wpath)
    else:
        model = create_model(model_cfg, weight_path=None, class_num=class_num, partial_load=False)

    model = model.cpu().eval()
    return model, model_cfg, weight_source


def _infer_strides(model: YOLO, model_cfg: Any, image_size: Tuple[int, int]) -> List[int]:
    if hasattr(model_cfg, "anchor") and hasattr(model_cfg.anchor, "strides") and model_cfg.anchor.strides:
        return [int(s) for s in model_cfg.anchor.strides]
    w, h = image_size
    dummy = torch.zeros(1, 3, h, w)
    with torch.no_grad():
        out = model(dummy)
    return [w // head[0].shape[-1] for head in out["Main"]]


def inspect_onnx_no_aux(onnx_path: Path, expected_max_convs: int) -> Dict[str, Any]:
    """Verify simplified ONNX model has valid structure, 2 outputs, and zero auxiliary PGI nodes."""
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    graph = model.graph
    if len(graph.output) != 2:
        raise AssertionError(f"Expected 2 outputs (boxes, scores) in exported ONNX, got {len(graph.output)}")

    forbidden_tokens = ("auxiliary", "/aux", ".aux.", "cblinear", "cbfuse")
    bad_names: List[str] = []
    conv_count = 0
    for node in graph.node:
        if node.op_type == "Conv":
            conv_count += 1
        combined = " ".join([node.name, *node.input, *node.output]).lower()
        if any(tok in combined for tok in forbidden_tokens):
            bad_names.append(node.name or str(node.output))

    if bad_names:
        raise AssertionError(f"Found auxiliary PGI nodes in exported ONNX: {bad_names[:10]}")
    if conv_count > expected_max_convs:
        raise AssertionError(
            f"ONNX Conv count ({conv_count}) exceeds stripped PyTorch Conv count ({expected_max_convs}); "
            "auxiliary branch may not have been stripped."
        )

    return {
        "onnx_nodes": len(graph.node),
        "onnx_convs": conv_count,
        "expected_max_convs": expected_max_convs,
        "outputs": [o.name for o in graph.output],
    }


def _fuse_reparameterizable_blocks(model: nn.Module) -> int:
    """Fuse evaluation-mode RepConv blocks before tracing/export."""
    blocks = [module for module in model.modules() if isinstance(module, RepConv)]
    for block in blocks:
        block.switch_to_deploy()
    return len(blocks)


def parse_class_index_spec(spec: str) -> List[int]:
    """Parse a comma-separated list of integer indices and inclusive ranges (e.g. '0-13,67')."""
    indices: List[int] = []
    seen: Set[int] = set()
    for part in str(spec).split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid descending range '{token}' in class index spec")
            items = range(lo, hi + 1)
        else:
            items = [int(token)]
        for idx in items:
            if idx in seen:
                raise ValueError(f"Duplicate class index {idx} in spec '{spec}'")
            seen.add(idx)
            indices.append(idx)
    if not indices:
        raise ValueError(f"No class indices parsed from '{spec}'")
    return indices


def _parse_keep_class_indices(
    keep_indices_arg: Optional[str],
    slice_classes_arg: Optional[str],
    class_names: Sequence[str],
) -> Optional[List[int]]:
    if keep_indices_arg and slice_classes_arg:
        raise ValueError("Provide either --keep-class-indices or --slice-classes, not both.")
    if keep_indices_arg:
        return parse_class_index_spec(keep_indices_arg)
    if slice_classes_arg:
        name_to_idx = {str(n).strip().lower(): i for i, n in enumerate(class_names)}
        indices: List[int] = []
        seen: Set[int] = set()
        for raw in slice_classes_arg.split(","):
            cname = raw.strip()
            if not cname:
                continue
            if cname.lower() not in name_to_idx:
                raise ValueError(f"Slice class '{cname}' not found in model class_names: {list(class_names)}")
            idx = name_to_idx[cname.lower()]
            if idx in seen:
                raise ValueError(f"Duplicate slice class '{cname}'")
            seen.add(idx)
            indices.append(idx)
        if not indices:
            raise ValueError("No classes parsed from --slice-classes")
        return indices
    return None


def slice_detection_head_classes(yolo_model: YOLO, keep_indices: Sequence[int]) -> int:
    """Slice final class_conv 1x1 outputs across MultiheadDetection layers to `keep_indices`."""
    num_src = int(yolo_model.num_classes)
    keep_list = [int(i) for i in keep_indices]
    if any(i < 0 or i >= num_src for i in keep_list):
        raise ValueError(f"Class indices {keep_list} out of bounds for num_classes={num_src}")

    idx_tensor = torch.tensor(keep_list, dtype=torch.long)
    sliced_heads = 0
    for layer in yolo_model.model:
        if not isinstance(layer, MultiheadDetection):
            continue
        for head in layer.heads:
            old_conv = head.class_conv[2]
            if not isinstance(old_conv, nn.Conv2d):
                raise TypeError(f"Expected nn.Conv2d at class_conv[2], got {type(old_conv)}")
            new_conv = nn.Conv2d(
                in_channels=old_conv.in_channels,
                out_channels=len(keep_list),
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                dilation=old_conv.dilation,
                groups=old_conv.groups,
                bias=(old_conv.bias is not None),
                device=old_conv.weight.device,
                dtype=old_conv.weight.dtype,
            )
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight[idx_tensor])
                if old_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias[idx_tensor])
            head.class_conv[2] = new_conv
            head.num_classes = len(keep_list)
            sliced_heads += 1

    yolo_model.num_classes = len(keep_list)
    return sliced_heads


def _collect_protected_head_ops(ov_model: ov.Model) -> List[str]:
    """Trace backward from model outputs to protect final Detection head Convs and decode tail."""
    protected_names: Set[str] = set()
    visited_ids: Set[int] = set()
    queue: List[ov.Node] = [out.get_node() for out in ov_model.outputs]

    while queue:
        node = queue.pop(0)
        nid = id(node)
        if nid in visited_ids:
            continue
        visited_ids.add(nid)

        op_type = node.get_type_name()
        name = node.get_friendly_name()
        if name:
            protected_names.add(name)

        # Stop tracing deeper past the terminal 1x1 detection Convs (`anchor_conv.2` / `class_conv.2`),
        # while continuing past internal `anc2vec` Conv3d / Constant / Reshape ops.
        is_conv = op_type in {"Convolution", "GroupConvolution", "ConvolutionBackpropData"}
        is_anc2vec = "anc2vec" in name.lower()
        if is_conv and not is_anc2vec:
            continue

        for inp in node.input_values():
            parent = inp.get_node()
            if parent.get_type_name() != "Parameter":
                queue.append(parent)

    # Also include any explicitly named final head/decode ops
    for op in ov_model.get_ordered_ops():
        lname = op.get_friendly_name().lower()
        if any(k in lname for k in ("anc2vec", "anchor_conv.2", "class_conv.2", "sigmoid")):
            if op.get_friendly_name():
                protected_names.add(op.get_friendly_name())

    return sorted(protected_names)


def _attach_embedded_preprocess(ov_model: ov.Model, image_size: Tuple[int, int], dynamic_spatial: bool = True) -> ov.Model:
    """Fuse uint8 NHWC BGR -> RGB resize/normalize/NCHW PrePostProcessor into OpenVINO IR."""
    ppp = ov.preprocess.PrePostProcessor(ov_model)
    inp = ppp.input()
    tensor_builder = (
        inp.tensor()
        .set_element_type(ov.Type.u8)
        .set_layout(ov.Layout("NHWC"))
        .set_color_format(ov.preprocess.ColorFormat.BGR)
    )
    if dynamic_spatial:
        tensor_builder.set_spatial_dynamic_shape()
        inp.preprocess().convert_color(ov.preprocess.ColorFormat.RGB).resize(
            ov.preprocess.ResizeAlgorithm.RESIZE_LINEAR
        ).convert_element_type(ov.Type.f32).scale(255.0)
    else:
        w, h = image_size
        tensor_builder.set_shape([1, h, w, 3])
        inp.preprocess().convert_color(ov.preprocess.ColorFormat.RGB).convert_element_type(ov.Type.f32).scale(255.0)

    inp.model().set_layout(ov.Layout("NCHW"))
    return ppp.build()


def _load_calibration_tensors(
    calib_dir: Path,
    image_size: Tuple[int, int],
    max_samples: int,
    excluded_filenames: Optional[Set[str]] = None,
) -> List[np.ndarray]:
    if not calib_dir.is_dir():
        raise FileNotFoundError(f"Calibration image directory not found: {calib_dir}")
    excluded = excluded_filenames or set()
    img_paths = [
        p
        for p in sorted(p for p in calib_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if p.name not in excluded
    ][:max_samples]
    if not img_paths:
        raise FileNotFoundError(f"No calibration images found in {calib_dir}")

    tensors: List[np.ndarray] = []
    for p in img_paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        tensor, _, _ = letterbox_bgr(img, target_size=image_size, return_uint8_nhwc=False)
        tensors.append(tensor)
    if not tensors:
        raise RuntimeError(f"Failed to read any valid images from {calib_dir}")
    return tensors


def export_pipeline(
    *,
    model_arg: str,
    weights_arg: Optional[str] = None,
    output_dir: Path,
    name: Optional[str] = None,
    dataset_arg: Optional[str] = None,
    class_num_arg: Optional[int] = None,
    class_names_arg: Optional[str] = None,
    class_neck_arg: Optional[int] = None,
    keep_class_indices_arg: Optional[str] = None,
    slice_classes_arg: Optional[str] = None,
    image_size: Tuple[int, int] = (640, 640),
    opset: int = 17,
    simplify: bool = True,
    int8: bool = False,
    calib_dir: Optional[Path] = None,
    calib_samples: int = 250,
    calib_exclude_ann: Optional[Path] = None,
    calib_exclude_first_images: int = 0,
    protect_heads: bool = False,
    embed_preprocess: bool = False,
    static_preprocess: bool = False,
) -> Dict[str, Any]:
    """Run full PyTorch -> stripped ONNX -> OpenVINO FP16/INT8 + PrePostProcessor export."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_class_num = None
    ckpt_class_neck = None
    ckpt_class_names: Optional[List[str]] = None
    if weights_arg and weights_arg.lower() not in {"none", "false", "null", "true", "auto"}:
        wp = Path(weights_arg)
        if wp.is_file():
            raw_ckpt = torch.load(wp, map_location="cpu", weights_only=False)
            if isinstance(raw_ckpt, dict):
                if "class_num" in raw_ckpt:
                    ckpt_class_num = int(raw_ckpt["class_num"])
                if "class_neck" in raw_ckpt and raw_ckpt["class_neck"] is not None:
                    ckpt_class_neck = int(raw_ckpt["class_neck"])
                if "class_names" in raw_ckpt and isinstance(raw_ckpt["class_names"], (list, tuple)):
                    ckpt_class_names = [str(x) for x in raw_ckpt["class_names"]]

    eff_class_neck = class_neck_arg if class_neck_arg is not None else ckpt_class_neck
    class_num, class_names = _resolve_class_info(dataset_arg, class_num_arg, class_names_arg, ckpt_class_num)
    if ckpt_class_names and not dataset_arg and not class_names_arg and len(ckpt_class_names) == class_num:
        class_names = ckpt_class_names
    yolo_model, model_cfg, weight_source = _load_yolo_for_export(
        model_arg, weights_arg, class_num, class_neck=eff_class_neck
    )

    strip_stats = yolo_model.strip_auxiliary_branches()
    fused_repconv_count = _fuse_reparameterizable_blocks(yolo_model)
    keep_class_indices = _parse_keep_class_indices(keep_class_indices_arg, slice_classes_arg, class_names)
    sliced_heads_count = 0
    if keep_class_indices is not None:
        sliced_heads_count = slice_detection_head_classes(yolo_model, keep_class_indices)
        class_names = [class_names[i] if i < len(class_names) else f"class_{i}" for i in keep_class_indices]
        class_num = len(keep_class_indices)
    strides = _infer_strides(yolo_model, model_cfg, image_size)
    wrapper = ExportYOLOWrapper(yolo_model, image_size=image_size, strides=strides).eval()

    w, h = int(image_size[0]), int(image_size[1])
    dummy = torch.rand(1, 3, h, w, dtype=torch.float32)
    with torch.no_grad():
        pt_boxes, pt_scores = wrapper(dummy)
    pt_boxes_np = pt_boxes.numpy()
    pt_scores_np = pt_scores.numpy()

    stem = name or f"{model_cfg.name}_{'int8' if int8 else 'fp16'}"
    onnx_path = output_dir / f"{stem}.onnx"

    export_kwargs = dict(
        input_names=["images"],
        output_names=["boxes", "scores"],
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(onnx_path), **export_kwargs)

    if simplify:
        onnx_model = onnx.load(str(onnx_path))
        onnx_sim, ok = onnxsim.simplify(onnx_model)
        if ok:
            onnx.save(onnx_sim, str(onnx_path))
        else:
            print("[WARN] onnxsim simplification returned ok=False; keeping unsimplified ONNX.")

    expected_convs = sum(1 for m in wrapper.yolo_model.modules() if isinstance(m, (nn.Conv2d, nn.Conv3d)))
    onnx_info = inspect_onnx_no_aux(onnx_path, expected_max_convs=expected_convs)

    # Numerical parity: ONNX Runtime vs PyTorch
    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = ort_sess.run(None, {"images": dummy.numpy()})
    ort_boxes, ort_scores = (ort_outs[0], ort_outs[1]) if ort_outs[0].shape[-1] == 4 else (ort_outs[1], ort_outs[0])
    onnx_box_diff = float(np.max(np.abs(pt_boxes_np - ort_boxes)))
    onnx_score_diff = float(np.max(np.abs(pt_scores_np - ort_scores)))
    if not (np.allclose(pt_boxes_np, ort_boxes, atol=1e-2, rtol=1e-3) and np.allclose(pt_scores_np, ort_scores, atol=1e-3, rtol=1e-3)):
        raise AssertionError(f"ONNX vs PyTorch parity failed: box_diff={onnx_box_diff}, score_diff={onnx_score_diff}")

    # Convert ONNX -> OpenVINO IR
    ov_model = ov.convert_model(str(onnx_path))

    # Check OpenVINO FP16 IR parity before optional INT8 / PPP
    core = ov.Core()
    fp16_tmp_xml = output_dir / f"{stem}_parity_tmp.xml"
    ov.save_model(ov_model, str(fp16_tmp_xml), compress_to_fp16=True)
    cm_fp16 = core.compile_model(str(fp16_tmp_xml), "CPU")
    ov_fp16_res = list(cm_fp16({cm_fp16.inputs[0].any_name: dummy.numpy()}).values())
    ov_boxes, ov_scores = (ov_fp16_res[0], ov_fp16_res[1]) if ov_fp16_res[0].shape[-1] == 4 else (ov_fp16_res[1], ov_fp16_res[0])
    fp16_box_diff = float(np.max(np.abs(pt_boxes_np - ov_boxes)))
    fp16_score_diff = float(np.max(np.abs(pt_scores_np - ov_scores)))
    fp16_tmp_xml.unlink(missing_ok=True)
    fp16_tmp_xml.with_suffix(".bin").unlink(missing_ok=True)

    protected_ops_count = 0
    excluded_calib_filenames: Set[str] = set()
    if int8:
        if calib_dir is None:
            raise ValueError("--calib-dir is required when --int8 is enabled.")
        if calib_exclude_first_images < 0:
            raise ValueError("--calib-exclude-first-images cannot be negative.")
        if calib_exclude_first_images:
            if calib_exclude_ann is None or not calib_exclude_ann.is_file():
                raise ValueError("--calib-exclude-ann is required when excluding evaluation images from calibration.")
            ann = json.loads(calib_exclude_ann.read_text(encoding="utf-8"))
            excluded_calib_filenames = {
                Path(str(image["file_name"])).name
                for image in sorted(ann.get("images", []), key=lambda item: int(item["id"]))[
                    :calib_exclude_first_images
                ]
            }
        calib_tensors = _load_calibration_tensors(
            calib_dir,
            image_size=(w, h),
            max_samples=calib_samples,
            excluded_filenames=excluded_calib_filenames,
        )
        input_name = ov_model.inputs[0].any_name
        calib_dataset = nncf.Dataset(calib_tensors, lambda item: {input_name: item})

        ignored_scope = None
        if protect_heads:
            protected_names = _collect_protected_head_ops(ov_model)
            protected_ops_count = len(protected_names)
            ignored_scope = nncf.IgnoredScope(names=protected_names)

        ov_model = nncf.quantize(
            ov_model,
            calibration_dataset=calib_dataset,
            preset=nncf.QuantizationPreset.MIXED,
            ignored_scope=ignored_scope,
            subset_size=len(calib_tensors),
            fast_bias_correction=False,
        )

    dynamic_spatial = bool(embed_preprocess and not static_preprocess)
    if embed_preprocess:
        ov_model = _attach_embedded_preprocess(ov_model, image_size=(w, h), dynamic_spatial=dynamic_spatial)

    xml_path = output_dir / f"{stem}.xml"
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=not int8)

    meta = {
        "model_xml": xml_path.name,
        "model_variant": str(model_cfg.name),
        "precision": "INT8" if int8 else "FP16",
        "input_size": [w, h],
        "strides": strides,
        "embedded_preprocess": bool(embed_preprocess),
        "dynamic_spatial": dynamic_spatial,
        "protect_heads": bool(protect_heads and int8),
        "protected_ops_count": protected_ops_count,
        "fused_repconv_count": fused_repconv_count,
        "calibration_samples": len(calib_tensors) if int8 else 0,
        "calibration_excluded_images": len(excluded_calib_filenames),
        "fast_bias_correction": False if int8 else None,
        "class_num": class_num,
        "class_names": class_names,
        "sliced_from_class_indices": keep_class_indices,
        "sliced_heads_count": sliced_heads_count,
        "source_weights": weight_source,
        "onnx_path": onnx_path.name,
        "stripped_aux": strip_stats,
        "onnx_info": onnx_info,
        "parity": {
            "onnx_max_box_diff": round(onnx_box_diff, 6),
            "onnx_max_score_diff": round(onnx_score_diff, 6),
            "ov_fp16_max_box_diff": round(fp16_box_diff, 6),
            "ov_fp16_max_score_diff": round(fp16_score_diff, 6),
        },
    }
    stem_meta_path = xml_path.with_suffix(".meta.json")
    dir_meta_path = output_dir / "export_meta.json"
    meta_text = json.dumps(meta, indent=2)
    stem_meta_path.write_text(meta_text, encoding="utf-8")
    dir_meta_path.write_text(meta_text, encoding="utf-8")

    return {
        "xml_path": str(xml_path),
        "onnx_path": str(onnx_path),
        "meta_path": str(stem_meta_path),
        "meta": meta,
    }


def _parse_imgsz(raw: str) -> Tuple[int, int]:
    parts = [int(p.strip()) for p in raw.lower().replace("x", ",").split(",") if p.strip()]
    if len(parts) == 1:
        return parts[0], parts[0]
    if len(parts) == 2:
        return parts[0], parts[1]
    raise ValueError(f"Invalid --imgsz format: {raw} (use e.g. 640 or 640,480)")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export YOLOv9 to ONNX & OpenVINO FP16/INT8 IR.")
    parser.add_argument("--model", required=True, help="Model name (e.g. v9-t, v9-t-opt, v9-t-opt-p2) or YAML path.")
    parser.add_argument("--weights", default=None, help="Path to .pt/.ckpt, 'auto' to download, or omit for random init.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save ONNX, IR XML/BIN, and export_meta.json.")
    parser.add_argument("--name", default=None, help="Output file stem (defaults to <model>_<precision>).")
    parser.add_argument("--dataset", default=None, help="Hydra dataset name or YAML path for class names/count.")
    parser.add_argument("--class-num", type=int, default=None, help="Override number of classes.")
    parser.add_argument("--class-names", default=None, help="Comma-separated class names or YAML/JSON path.")
    parser.add_argument("--class-neck", type=int, default=None, help="Override Detection class_conv neck channels.")
    parser.add_argument("--keep-class-indices", default=None, help="Slice final class_conv to output indices (e.g. '0-13,67').")
    parser.add_argument("--slice-classes", default=None, help="Slice final class_conv to comma-separated class names.")
    parser.add_argument("--imgsz", default="640", help="Input size W or W,H (default: 640).")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    parser.add_argument("--no-simplify", action="store_true", help="Disable onnxsim graph simplification.")
    parser.add_argument("--int8", action="store_true", help="Run NNCF INT8 PTQ quantization.")
    parser.add_argument("--calib-dir", type=Path, default=None, help="Calibration images directory for NNCF INT8.")
    parser.add_argument("--calib-samples", type=int, default=250, help="Number of calibration samples (default: 250).")
    parser.add_argument("--calib-exclude-ann", type=Path, default=None, help="COCO annotation JSON used to exclude evaluation images from calibration.")
    parser.add_argument("--calib-exclude-first-images", type=int, default=0, help="Exclude this many images ordered by COCO image ID from calibration.")
    parser.add_argument("--protect-heads", action="store_true", help="Keep detection output heads in higher precision via nncf.IgnoredScope.")
    parser.add_argument("--embed-preprocess", action="store_true", help="Fuse OpenVINO PrePostProcessor (uint8 NHWC BGR input).")
    parser.add_argument("--static-preprocess", action="store_true", help="Use fixed [1,H,W,3] input shape with PrePostProcessor instead of dynamic spatial resize.")
    args = parser.parse_args(argv)

    result = export_pipeline(
        model_arg=args.model,
        weights_arg=args.weights,
        output_dir=args.output_dir,
        name=args.name,
        dataset_arg=args.dataset,
        class_num_arg=args.class_num,
        class_names_arg=args.class_names,
        class_neck_arg=args.class_neck,
        keep_class_indices_arg=args.keep_class_indices,
        slice_classes_arg=args.slice_classes,
        image_size=_parse_imgsz(args.imgsz),
        opset=args.opset,
        simplify=not args.no_simplify,
        int8=args.int8,
        calib_dir=args.calib_dir,
        calib_samples=args.calib_samples,
        calib_exclude_ann=args.calib_exclude_ann,
        calib_exclude_first_images=args.calib_exclude_first_images,
        protect_heads=args.protect_heads,
        embed_preprocess=args.embed_preprocess,
        static_preprocess=args.static_preprocess,
    )
    meta = result["meta"]
    print(
        f"[OK] Exported {meta['model_variant']} ({meta['precision']}, PPP={meta['embedded_preprocess']}) -> {result['xml_path']}\n"
        f"     Stripped AUX: {meta['stripped_aux']['removed_layers']} layers ({meta['stripped_aux']['removed_params']:,} params)\n"
        f"     ONNX Convs: {meta['onnx_info']['onnx_convs']} | Parity: "
        f"ONNX box/score diff=({meta['parity']['onnx_max_box_diff']:.2e}, {meta['parity']['onnx_max_score_diff']:.2e}), "
        f"OV FP16 diff=({meta['parity']['ov_fp16_max_box_diff']:.2e}, {meta['parity']['ov_fp16_max_score_diff']:.2e})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

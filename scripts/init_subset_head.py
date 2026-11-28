"""Warm-start a subset-class YOLOv9-t model (e.g. 15 classes) from pretrained 80-class weights."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import yaml
from omegaconf import OmegaConf
from torch import nn

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.export_openvino import parse_class_index_spec
from yolo.model.module import Conv, Detection, MultiheadDetection
from yolo.model.yolo import YOLO, create_model


def _copy_conv_bn_subset(
    src_conv: Conv,
    dst_conv: Conv,
    out_idx: torch.Tensor,
    in_idx: Optional[torch.Tensor] = None,
) -> None:
    """Copy a subset of input/output channels from a Conv-BN block."""
    w = src_conv.conv.weight.detach()
    w = w[out_idx]
    if in_idx is not None:
        w = w[:, in_idx]
    if w.shape != dst_conv.conv.weight.shape:
        raise ValueError(f"Weight shape mismatch: {tuple(w.shape)} vs {tuple(dst_conv.conv.weight.shape)}")
    dst_conv.conv.weight.copy_(w)
    if dst_conv.conv.bias is not None and src_conv.conv.bias is not None:
        dst_conv.conv.bias.copy_(src_conv.conv.bias.detach()[out_idx])

    for attr in ("weight", "bias", "running_mean", "running_var"):
        src_t = getattr(src_conv.bn, attr, None)
        dst_t = getattr(dst_conv.bn, attr, None)
        if src_t is not None and dst_t is not None:
            dst_t.copy_(src_t.detach()[out_idx])
    if hasattr(dst_conv.bn, "num_batches_tracked") and hasattr(src_conv.bn, "num_batches_tracked"):
        dst_conv.bn.num_batches_tracked.copy_(src_conv.bn.num_batches_tracked.detach())


def _select_important_channels(
    src_head: Detection,
    keep_class_idx: torch.Tensor,
    target_neck: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank class-branch channels by |BN gamma| * L1 norm of outgoing weights to kept classes."""
    conv0: Conv = src_head.class_conv[0]
    conv1: Conv = src_head.class_conv[1]
    conv2: nn.Conv2d = src_head.class_conv[2]

    src_neck_1 = int(conv1.conv.out_channels)
    if target_neck > src_neck_1:
        raise ValueError(f"target class_neck ({target_neck}) exceeds source class_neck ({src_neck_1})")

    if target_neck == src_neck_1:
        idx1 = torch.arange(src_neck_1, dtype=torch.long)
    else:
        gamma1 = conv1.bn.weight.detach().abs() if conv1.bn.weight is not None else torch.ones(src_neck_1)
        out_l1_1 = conv2.weight.detach()[keep_class_idx].abs().sum(dim=(0, 2, 3))
        imp1 = gamma1 * out_l1_1
        idx1 = torch.topk(imp1, k=target_neck, largest=True).indices.sort().values

    src_neck_0 = int(conv0.conv.out_channels)
    if target_neck > src_neck_0:
        raise ValueError(f"target class_neck ({target_neck}) exceeds source class_neck_0 ({src_neck_0})")

    if target_neck == src_neck_0:
        idx0 = torch.arange(src_neck_0, dtype=torch.long)
    else:
        gamma0 = conv0.bn.weight.detach().abs() if conv0.bn.weight is not None else torch.ones(src_neck_0)
        w1_kept = conv1.conv.weight.detach()[idx1]
        out_l1_0 = w1_kept.abs().sum(dim=(0, 2, 3))
        imp0 = gamma0 * out_l1_0
        idx0 = torch.topk(imp0, k=target_neck, largest=True).indices.sort().values

    return idx0, idx1


def _transfer_detection_head(
    src_head: Detection,
    dst_head: Detection,
    keep_class_idx: torch.Tensor,
) -> None:
    """Copy anchor branch verbatim and shrink/slice class branch onto subset classes."""
    dst_head.anchor_conv.load_state_dict(src_head.anchor_conv.state_dict())
    dst_head.anc2vec.load_state_dict(src_head.anc2vec.state_dict())

    target_neck = int(dst_head.class_conv[0].conv.out_channels)
    idx0, idx1 = _select_important_channels(src_head, keep_class_idx, target_neck)

    _copy_conv_bn_subset(src_head.class_conv[0], dst_head.class_conv[0], out_idx=idx0)
    _copy_conv_bn_subset(src_head.class_conv[1], dst_head.class_conv[1], out_idx=idx1, in_idx=idx0)

    src_cls = src_head.class_conv[2]
    dst_cls = dst_head.class_conv[2]
    w_cls = src_cls.weight.detach()[keep_class_idx][:, idx1]
    dst_cls.weight.copy_(w_cls)
    if dst_cls.bias is not None and src_cls.bias is not None:
        dst_cls.bias.copy_(src_cls.bias.detach()[keep_class_idx])


def init_subset_head_model(
    *,
    source_model_arg: str = "v9-t",
    target_model_arg: str = "v9-t-c15",
    weights_path: Path,
    keep_indices: Sequence[int],
    class_neck: Optional[int] = None,
    source_class_num: int = 80,
) -> tuple[YOLO, Dict[str, Any]]:
    """Build target subset model warm-started from pretrained weights."""
    src_cfg_path = Path(source_model_arg)
    if not src_cfg_path.is_file():
        src_cfg_path = project_root / "yolo" / "config" / "model" / f"{source_model_arg}.yaml"
    dst_cfg_path = Path(target_model_arg)
    if not dst_cfg_path.is_file():
        dst_cfg_path = project_root / "yolo" / "config" / "model" / f"{target_model_arg}.yaml"

    src_cfg = OmegaConf.load(src_cfg_path)
    dst_cfg = OmegaConf.load(dst_cfg_path)
    if class_neck is not None:
        OmegaConf.set_struct(dst_cfg, False)
        dst_cfg.class_neck = int(class_neck)

    src_model = create_model(src_cfg, weight_path=weights_path, class_num=source_class_num, partial_load=False).cpu().eval()
    dst_model = create_model(dst_cfg, weight_path=None, class_num=len(keep_indices), partial_load=False).cpu().eval()

    keep_tensor = torch.tensor([int(i) for i in keep_indices], dtype=torch.long)
    if int(keep_tensor.min()) < 0 or int(keep_tensor.max()) >= source_class_num:
        raise ValueError(f"keep_indices out of bounds for source_class_num={source_class_num}")

    copied_layers = 0
    transferred_heads = 0
    with torch.no_grad():
        for src_layer, dst_layer in zip(src_model.model, dst_model.model):
            if isinstance(src_layer, MultiheadDetection) and isinstance(dst_layer, MultiheadDetection):
                if len(src_layer.heads) != len(dst_layer.heads):
                    raise RuntimeError("Source and target MultiheadDetection head counts differ.")
                for src_head, dst_head in zip(src_layer.heads, dst_layer.heads):
                    _transfer_detection_head(src_head, dst_head, keep_tensor)
                    transferred_heads += 1
            else:
                dst_layer.load_state_dict(src_layer.state_dict())
                copied_layers += 1

    eff_neck = int(dst_model.model[list(dst_model.layer_index.get("Main", 0) and [dst_model.layer_index["Main"] - 1] or [])[0]].heads[0].class_conv[0].conv.out_channels) if "Main" in dst_model.layer_index else class_neck
    stats = {
        "source_model": str(src_cfg.name),
        "target_model": str(dst_cfg.name),
        "source_class_num": int(source_class_num),
        "target_class_num": len(keep_indices),
        "class_neck": eff_neck,
        "copied_non_head_layers": copied_layers,
        "transferred_detection_heads": transferred_heads,
        "kept_class_indices": [int(i) for i in keep_indices],
    }
    return dst_model, stats


def _resolve_class_names(dataset_arg: Optional[str], keep_indices: Sequence[int]) -> List[str]:
    if dataset_arg:
        ds_path = Path(dataset_arg)
        if not ds_path.is_file():
            ds_path = project_root / "yolo" / "config" / "dataset" / f"{dataset_arg}.yaml"
        if ds_path.is_file():
            ds_cfg = yaml.safe_load(ds_path.read_text(encoding="utf-8")) or {}
            names = [str(x) for x in ds_cfg.get("class_list", [])]
            if len(names) == len(keep_indices):
                return names
    coco_yaml = project_root / "yolo" / "config" / "dataset" / "coco.yaml"
    if coco_yaml.is_file():
        coco_cfg = yaml.safe_load(coco_yaml.read_text(encoding="utf-8")) or {}
        all_names = [str(x) for x in coco_cfg.get("class_list", [])]
        if all(0 <= i < len(all_names) for i in keep_indices):
            return [all_names[i] for i in keep_indices]
    return [f"class_{i}" for i in keep_indices]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Warm-start subset YOLOv9-t head from 80-class checkpoint.")
    parser.add_argument("--source-model", default="v9-t", help="Source model name or YAML (default: v9-t).")
    parser.add_argument("--target-model", default="v9-t-c15", help="Target model name or YAML (default: v9-t-c15).")
    parser.add_argument("--weights", type=Path, default=Path("weights/v9-t.pt"), help="Source 80-class .pt checkpoint.")
    parser.add_argument("--keep-class-indices", default="0-13,67", help="Kept class indices (default: '0-13,67').")
    parser.add_argument("--class-neck", type=int, default=None, help="Target class_conv neck width (e.g. 64, 48, 32).")
    parser.add_argument("--dataset", default="coco15", help="Dataset name/YAML for metadata class names.")
    parser.add_argument("--output", type=Path, required=True, help="Output warm-started .pt path.")
    args = parser.parse_args(argv)

    keep_indices = parse_class_index_spec(args.keep_class_indices)
    model, stats = init_subset_head_model(
        source_model_arg=args.source_model,
        target_model_arg=args.target_model,
        weights_path=args.weights,
        keep_indices=keep_indices,
        class_neck=args.class_neck,
    )
    class_names = _resolve_class_names(args.dataset, keep_indices)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.model.state_dict(),
        "model_name": stats["target_model"],
        "class_num": len(keep_indices),
        "class_names": class_names,
        "class_neck": stats["class_neck"],
        "kept_class_indices": stats["kept_class_indices"],
    }
    torch.save(payload, args.output)
    print(f"[OK] Warm-started {stats['target_model']} (class_num={len(keep_indices)}, class_neck={stats['class_neck']}) -> {args.output}")
    print(f"     Copied {stats['copied_non_head_layers']} non-head layers, transferred {stats['transferred_detection_heads']} detection heads")
    return 0


if __name__ == "__main__":
    sys.exit(main())

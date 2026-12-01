from collections.abc import Mapping
from typing import List, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF


class AugmentationComposer:
    """Composes several transforms together."""

    def __init__(self, transforms, image_size: int = [640, 640], base_size: int = 640):
        self.transforms = transforms
        # TODO: handle List of image_size [640, 640]
        self.pad_resize = PadAndResize(image_size)
        self.base_size = base_size

        for transform in self.transforms:
            if hasattr(transform, "set_parent"):
                transform.set_parent(self)

    def __call__(self, image, boxes=torch.zeros(0, 5)):
        for transform in self.transforms:
            image, boxes = transform(image, boxes)
        image, boxes, rev_tensor = self.pad_resize(image, boxes)
        image = TF.to_tensor(image)
        return image, boxes, rev_tensor


class RemoveOutliers:
    """Removes outlier bounding boxes that are too small or have invalid dimensions."""

    def __init__(self, min_box_area=1e-8):
        """
        Args:
            min_box_area (float): Minimum area for a box to be kept, as a fraction of the image area.
        """
        self.min_box_area = min_box_area

    def __call__(self, image, boxes):
        """
        Args:
            image (PIL.Image): The cropped image.
            boxes (torch.Tensor): Bounding boxes in normalized coordinates (x_min, y_min, x_max, y_max).
        Returns:
            PIL.Image: The input image (unchanged).
            torch.Tensor: Filtered bounding boxes.
        """
        box_areas = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 4] - boxes[:, 2])

        valid_boxes = (box_areas > self.min_box_area) & (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 4] > boxes[:, 2])

        return image, boxes[valid_boxes]


class PadAndResize:
    def __init__(self, image_size, background_color=(114, 114, 114)):
        """Initialize the object with the target image size."""
        self.target_width, self.target_height = image_size
        self.background_color = background_color

    def set_size(self, image_size: List[int]):
        self.target_width, self.target_height = image_size

    def __call__(self, image: Image, boxes):
        img_width, img_height = image.size
        if img_width == self.target_width and img_height == self.target_height:
            return image, boxes, torch.tensor([1.0, 0, 0, 0, 0])
        scale = min(self.target_width / img_width, self.target_height / img_height)
        new_width, new_height = int(img_width * scale), int(img_height * scale)

        resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        pad_left = (self.target_width - new_width) // 2
        pad_top = (self.target_height - new_height) // 2
        padded_image = Image.new("RGB", (self.target_width, self.target_height), self.background_color)
        padded_image.paste(resized_image, (pad_left, pad_top))

        boxes[:, [1, 3]] = (boxes[:, [1, 3]] * new_width + pad_left) / self.target_width
        boxes[:, [2, 4]] = (boxes[:, [2, 4]] * new_height + pad_top) / self.target_height

        transform_info = torch.tensor([scale, pad_left, pad_top, pad_left, pad_top])
        return padded_image, boxes, transform_info


class HorizontalFlip:
    """Randomly horizontally flips the image along with the bounding boxes."""

    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, boxes):
        if torch.rand(1) < self.prob:
            image = TF.hflip(image)
            boxes[:, [1, 3]] = 1 - boxes[:, [3, 1]]
        return image, boxes


class VerticalFlip:
    """Randomly vertically flips the image along with the bounding boxes."""

    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, image, boxes):
        if torch.rand(1) < self.prob:
            image = TF.vflip(image)
            boxes[:, [2, 4]] = 1 - boxes[:, [4, 2]]
        return image, boxes


class Mosaic:
    """Applies the Mosaic augmentation to a batch of images and their corresponding boxes."""

    def __init__(self, prob=0.5):
        self.prob = prob
        self.parent = None

    def set_parent(self, parent):
        self.parent = parent

    def __call__(self, image, boxes):
        if torch.rand(1) >= self.prob:
            return image, boxes

        assert self.parent is not None, "Parent is not set. Mosaic cannot retrieve image size."

        img_sz = self.parent.base_size  # Assuming `image_size` is defined in parent
        more_data = self.parent.get_more_data(3)  # get 3 more images randomly

        data = [(image, boxes)] + more_data
        mosaic_image = Image.new("RGB", (2 * img_sz, 2 * img_sz), (114, 114, 114))
        vectors = np.array([(-1, -1), (0, -1), (-1, 0), (0, 0)])
        center = np.array([img_sz, img_sz])
        all_labels = []

        for (image, boxes), vector in zip(data, vectors):
            this_w, this_h = image.size
            coord = tuple(center + vector * np.array([this_w, this_h]))

            mosaic_image.paste(image, coord)
            xmin, ymin, xmax, ymax = boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]
            xmin = (xmin * this_w + coord[0]) / (2 * img_sz)
            xmax = (xmax * this_w + coord[0]) / (2 * img_sz)
            ymin = (ymin * this_h + coord[1]) / (2 * img_sz)
            ymax = (ymax * this_h + coord[1]) / (2 * img_sz)

            adjusted_boxes = torch.stack([boxes[:, 0], xmin, ymin, xmax, ymax], dim=1)
            all_labels.append(adjusted_boxes)

        all_labels = torch.cat(all_labels, dim=0)
        mosaic_image = mosaic_image.resize((img_sz, img_sz), Image.Resampling.BILINEAR)
        return mosaic_image, all_labels


class MixUp:
    """Applies the MixUp augmentation to a pair of images and their corresponding boxes."""

    def __init__(self, prob: Union[float, Mapping] = 0.5, alpha: float = 1.0):
        if isinstance(prob, Mapping):
            self.prob = float(prob.get("prob", 0.5))
            self.alpha = float(prob.get("alpha", alpha))
        else:
            self.prob = float(prob)
            self.alpha = float(alpha)
        self.parent = None

    def set_parent(self, parent):
        """Set the parent dataset object for accessing dataset methods."""
        self.parent = parent

    def __call__(self, image, boxes):
        if torch.rand(1) >= self.prob:
            return image, boxes

        assert self.parent is not None, "Parent is not set. MixUp cannot retrieve additional data."

        # Retrieve another image and its boxes randomly from the dataset
        image2, boxes2 = self.parent.get_more_data()[0]
        if image2.size != image.size:
            image2 = image2.resize(image.size, Image.Resampling.BILINEAR)

        # Calculate the mixup lambda parameter
        lam = np.random.beta(self.alpha, self.alpha) if self.alpha > 0 else 0.5

        # Mix images
        image1, image2 = TF.to_tensor(image), TF.to_tensor(image2)
        mixed_image = (lam * image1 + (1.0 - lam) * image2).clamp(0.0, 1.0)

        # Merge bounding boxes (boxes remain normalized to image coordinates)
        boxes2 = boxes2.to(dtype=boxes.dtype, device=boxes.device)
        merged_boxes = torch.cat((boxes, boxes2), dim=0)

        return TF.to_pil_image(mixed_image), merged_boxes


class RandomCrop:
    """Randomly crops the image to half its size along with adjusting the bounding boxes."""

    def __init__(self, prob=0.5):
        """
        Args:
            prob (float): Probability of applying the crop.
        """
        self.prob = prob

    def __call__(self, image, boxes):
        if torch.rand(1) < self.prob:
            original_width, original_height = image.size
            crop_height, crop_width = original_height // 2, original_width // 2
            top = torch.randint(0, original_height - crop_height + 1, (1,)).item()
            left = torch.randint(0, original_width - crop_width + 1, (1,)).item()

            image = TF.crop(image, top, left, crop_height, crop_width)

            boxes[:, [1, 3]] = boxes[:, [1, 3]] * original_width - left
            boxes[:, [2, 4]] = boxes[:, [2, 4]] * original_height - top

            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, crop_width)
            boxes[:, [2, 4]] = boxes[:, [2, 4]].clamp(0, crop_height)

            boxes[:, [1, 3]] /= crop_width
            boxes[:, [2, 4]] /= crop_height

        return image, boxes


class ColorJitterHSV:
    """Applies random HSV hue/saturation/value shifts without modifying bounding boxes."""

    def __init__(
        self,
        prob: Union[float, Mapping] = 0.5,
        h_gain: float = 0.015,
        s_gain: float = 0.7,
        v_gain: float = 0.4,
    ):
        if isinstance(prob, Mapping):
            self.prob = float(prob.get("prob", 0.5))
            self.h_gain = float(prob.get("h_gain", h_gain))
            self.s_gain = float(prob.get("s_gain", s_gain))
            self.v_gain = float(prob.get("v_gain", v_gain))
        else:
            self.prob = float(prob)
            self.h_gain = float(h_gain)
            self.s_gain = float(s_gain)
            self.v_gain = float(v_gain)

    def __call__(self, image: Image.Image, boxes: torch.Tensor):
        if float(torch.rand(1)) >= self.prob or (self.h_gain == 0.0 and self.s_gain == 0.0 and self.v_gain == 0.0):
            return image, boxes

        img_rgb = np.asarray(image, dtype=np.uint8)
        gains = np.random.uniform(-1.0, 1.0, 3) * np.array([self.h_gain, self.s_gain, self.v_gain], dtype=np.float32) + 1.0
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        hue, sat, val = cv2.split(hsv)

        x = np.arange(0, 256, dtype=np.float32)
        lut_hue = ((x * gains[0]) % 180).astype(np.uint8)
        lut_sat = np.clip(x * gains[1], 0, 255).astype(np.uint8)
        lut_val = np.clip(x * gains[2], 0, 255).astype(np.uint8)

        hsv_aug = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
        out_rgb = cv2.cvtColor(hsv_aug, cv2.COLOR_HSV2RGB)
        return Image.fromarray(out_rgb), boxes


class RandomScaleAffine:
    """Applies LPR-safe random zoom/scale, small rotation, and translation (zero horizontal flip)."""

    def __init__(
        self,
        prob: Union[float, Mapping] = 0.5,
        scale_range: Sequence[float] = (0.5, 1.25),
        degrees: float = 8.0,
        translate: float = 0.1,
        min_box_pixels: float = 2.0,
        min_area_ratio: float = 0.25,
    ):
        if isinstance(prob, Mapping):
            self.prob = float(prob.get("prob", 0.5))
            sr = prob.get("scale_range", scale_range)
            self.scale_range = (float(sr[0]), float(sr[1]))
            self.degrees = float(prob.get("degrees", degrees))
            self.translate = float(prob.get("translate", translate))
            self.min_box_pixels = float(prob.get("min_box_pixels", min_box_pixels))
            self.min_area_ratio = float(prob.get("min_area_ratio", min_area_ratio))
        else:
            self.prob = float(prob)
            self.scale_range = (float(scale_range[0]), float(scale_range[1]))
            self.degrees = float(degrees)
            self.translate = float(translate)
            self.min_box_pixels = float(min_box_pixels)
            self.min_area_ratio = float(min_area_ratio)

    def __call__(self, image: Image.Image, boxes: torch.Tensor):
        if float(torch.rand(1)) >= self.prob:
            return image, boxes

        img_rgb = np.asarray(image, dtype=np.uint8)
        h, w = img_rgb.shape[:2]
        if w <= 0 or h <= 0:
            return image, boxes

        scale = float(np.random.uniform(self.scale_range[0], self.scale_range[1]))
        angle = float(np.random.uniform(-self.degrees, self.degrees))
        tx = float(np.random.uniform(-self.translate, self.translate) * w)
        ty = float(np.random.uniform(-self.translate, self.translate) * h)

        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty

        warped = cv2.warpAffine(
            img_rgb,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114),
        )
        out_image = Image.fromarray(warped)

        if boxes is None or boxes.numel() == 0:
            return out_image, boxes

        boxes_np = boxes.detach().cpu().numpy().astype(np.float32)
        n = len(boxes_np)
        x1 = boxes_np[:, 1] * w
        y1 = boxes_np[:, 2] * h
        x2 = boxes_np[:, 3] * w
        y2 = boxes_np[:, 4] * h
        orig_area = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

        corners = np.empty((n * 4, 3), dtype=np.float32)
        corners[:, 0] = np.stack([x1, x2, x1, x2], axis=1).reshape(-1)
        corners[:, 1] = np.stack([y1, y1, y2, y2], axis=1).reshape(-1)
        corners[:, 2] = 1.0

        transformed = (corners @ mat.T).reshape(n, 4, 2)
        nx1 = np.clip(transformed[:, :, 0].min(axis=1), 0.0, float(w))
        ny1 = np.clip(transformed[:, :, 1].min(axis=1), 0.0, float(h))
        nx2 = np.clip(transformed[:, :, 0].max(axis=1), 0.0, float(w))
        ny2 = np.clip(transformed[:, :, 1].max(axis=1), 0.0, float(h))

        nw = nx2 - nx1
        nh = ny2 - ny1
        new_area = nw * nh
        expected_area = np.maximum(orig_area * (scale * scale), 1.0)
        keep = (
            (nw >= self.min_box_pixels)
            & (nh >= self.min_box_pixels)
            & (new_area >= self.min_area_ratio * expected_area)
        )
        if not np.any(keep):
            return out_image, torch.zeros((0, 5), dtype=boxes.dtype)

        kept_cls = boxes_np[keep, 0]
        updated = np.stack(
            [
                kept_cls,
                nx1[keep] / float(w),
                ny1[keep] / float(h),
                nx2[keep] / float(w),
                ny2[keep] / float(h),
            ],
            axis=1,
        ).astype(np.float32)
        return out_image, torch.from_numpy(updated).to(dtype=boxes.dtype)

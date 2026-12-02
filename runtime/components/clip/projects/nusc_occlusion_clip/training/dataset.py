from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms

from projects.nusc_occlusion_clip.data.prompt_bank import ALL_LABELS

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class AspectPadResize:
    def __init__(self, size: int, fill: tuple[int, int, int] = (0, 0, 0)):
        self.size = size
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        scale = self.size / max(width, height)
        resized = image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        offset_x = (self.size - resized.size[0]) // 2
        offset_y = (self.size - resized.size[1]) // 2
        canvas.paste(resized, (offset_x, offset_y))
        return canvas


class AddGaussianNoise:
    def __init__(self, std: float = 0.01):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return tensor
        return tensor + torch.randn_like(tensor) * self.std


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_image_transform(image_size: int, is_train: bool, cfg: dict[str, Any]) -> transforms.Compose:
    ops: list[Any] = [AspectPadResize(image_size)]
    if is_train:
        jitter_strength = float(cfg["training"]["color_jitter_strength"])
        if jitter_strength > 0:
            ops.append(
                transforms.ColorJitter(
                    brightness=jitter_strength,
                    contrast=jitter_strength,
                    saturation=jitter_strength,
                    hue=min(0.02, jitter_strength / 4.0),
                )
            )
        if float(cfg["training"]["blur_probability"]) > 0:
            ops.append(
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=int(cfg["training"]["blur_kernel_size"]))],
                    p=float(cfg["training"]["blur_probability"]),
                )
            )
    ops.extend(
        [
            transforms.ToTensor(),
            AddGaussianNoise(std=float(cfg["training"]["gaussian_noise_std"]) if is_train else 0.0),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )
    return transforms.Compose(ops)


def load_label_rows(labels_jsonl_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with labels_jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


class OcclusionClipDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        image_size: int,
        is_train: bool,
        cfg: dict[str, Any],
        label_names: list[str] | None = None,
    ):
        self.rows = rows
        self.label_names = label_names or list(ALL_LABELS)
        self.transform = build_image_transform(image_size=image_size, is_train=is_train, cfg=cfg)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        image = Image.open(row["crop_path"]).convert("RGB")
        image_tensor = self.transform(image)
        image.close()

        targets = torch.tensor([float(row["label_targets"][label]) for label in self.label_names], dtype=torch.float32)
        mask = torch.tensor([float(row["label_mask"][label]) for label in self.label_names], dtype=torch.float32)
        return {
            "image": image_tensor,
            "targets": targets,
            "mask": mask,
            "metadata": row,
        }


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "images": torch.stack([item["image"] for item in batch], dim=0),
        "targets": torch.stack([item["targets"] for item in batch], dim=0),
        "mask": torch.stack([item["mask"] for item in batch], dim=0),
        "metadata": [item["metadata"] for item in batch],
    }


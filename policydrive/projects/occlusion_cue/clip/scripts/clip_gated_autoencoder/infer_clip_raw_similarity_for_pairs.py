#!/usr/bin/env python3
r"""Infer raw CLIP cosine similarities for autoencoder pair records.

This utility reads the autoencoder pair JSONL/JSON, loads each crop image,
and writes 13 prompt-wise cosine similarities compatible with the
CLIP-gated keypoint autoencoder pipeline.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoProcessor, CLIPModel

try:
    from .pipeline_core import compute_clip_cosine_similarity
except ImportError:  # Direct script execution.
    from pipeline_core import compute_clip_cosine_similarity


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import train_clip_multilabel as clip_train

SCRIPT_DIR = Path(__file__).resolve().parent
CLIP_COMPONENT_ROOT = SCRIPT_DIR.parents[1]

def to_local_path(path_value: str | None) -> Path | None:
    if not path_value:
        return None
    if path_value.startswith("/mnt/") and len(path_value) > 6:
        parts = PurePosixPath(path_value).parts
        drive = parts[2].upper() + ":"
        rest = parts[3:]
        return Path(drive + "\\", *rest)
    windows_drive_match = re.match(r"^([A-Za-z]):[\\/](.*)$", path_value)
    if windows_drive_match:
        return Path(path_value)
    return Path(path_value)


def load_json_records(path: Path, max_records: int | None) -> Tuple[List[Dict[str, Any]], bool]:
    if path.suffix.lower() == ".jsonl":
        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                records.append(json.loads(line))
                if max_records is not None and len(records) >= max_records:
                    break
        return records, True

    content = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(content, list):
        return (content[:max_records] if max_records is not None else content), False
    return [content], False


def save_json_records(path: Path, records: Sequence[Dict[str, Any]], as_jsonl: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if as_jsonl:
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return
    payload: Any = records[0] if len(records) == 1 else list(records)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_image_path(record: Dict[str, Any]) -> Path:
    for key in ("image_path", "crop_path", "relative_path"):
        value = record.get(key)
        local_path = to_local_path(value) if isinstance(value, str) else None
        if local_path is None:
            continue
        if key == "relative_path":
            image_root = to_local_path(record.get("image_root")) if isinstance(record.get("image_root"), str) else None
            if image_root is not None:
                candidate = image_root / value
                if candidate.exists():
                    return candidate
            candidate = REPO_ROOT / value
            if candidate.exists():
                return candidate
        if local_path.exists():
            return local_path
    raise FileNotFoundError(f"Could not resolve image path for record_id={record.get('record_id')!r}")


class PairImageDataset(Dataset):
    def __init__(self, records: Sequence[Dict[str, Any]], processor) -> None:
        self.records = list(records)
        self.processor = processor

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        image_path = resolve_image_path(record)
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        return {
            "index": index,
            "record_id": record.get("record_id", str(index)),
            "image_path": str(image_path),
            "pixel_values": pixel_values,
        }


def collate_batch(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "indices": [item["index"] for item in batch],
        "record_ids": [item["record_id"] for item in batch],
        "image_paths": [item["image_path"] for item in batch],
        "pixel_values": torch.stack([item["pixel_values"] for item in batch], dim=0),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", type=Path, required=True, help="Pair JSONL or JSON.")
    parser.add_argument("--output-json", type=Path, required=True, help="Output JSONL or JSON with cosine similarities.")
    parser.add_argument("--checkpoint", type=Path, default=CLIP_COMPONENT_ROOT / "runs" / "checkpoints" / "best.pt")
    parser.add_argument("--prompt-file", type=Path, default=SCRIPT_DIR.parent / "clip_occlusion_prompts_13.txt")
    parser.add_argument("--model-name-or-path", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "amp"],
        default="fp32",
        help="Inference precision. fp16 is fastest on CUDA; amp keeps model weights in fp32 and autocasts forward.",
    )
    parser.add_argument(
        "--use-fast-image-processor",
        action="store_true",
        help="Use the fast CLIP image processor for image preprocessing. Text is still processed with AutoProcessor.",
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help="Allow TF32 matmul/cuDNN on CUDA for faster fp32 inference.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device(args.device)
    if args.precision in {"fp16", "amp"} and device.type != "cuda":
        raise ValueError(f"--precision {args.precision} requires CUDA.")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)

    records, as_jsonl = load_json_records(args.input_json, args.max_records)
    print(f"[load] records={len(records)} input={args.input_json}", flush=True)

    prompts = clip_train.load_prompts(args.prompt_file if args.prompt_file.exists() else None)
    text_processor = AutoProcessor.from_pretrained(args.model_name_or_path)
    if args.use_fast_image_processor:
        image_processor = AutoImageProcessor.from_pretrained(args.model_name_or_path, use_fast=True)
    else:
        image_processor = text_processor
    model = CLIPModel.from_pretrained(args.model_name_or_path)
    head = clip_train.SimilarityHead(num_labels=len(clip_train.LABEL_NAMES), initial_log_scale=float(model.logit_scale.detach().cpu()))
    clip_train.load_resume_checkpoint(args.checkpoint, model, head)
    model.to(device)
    head.to(device)
    if args.precision == "fp16":
        model.half()
        head.half()
    model.eval()
    head.eval()

    text_inputs = text_processor(text=prompts, padding=True, return_tensors="pt")
    text_inputs = {key: value.to(device) for key, value in text_inputs.items()}
    with torch.no_grad():
        if args.precision == "amp":
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
                text_features = clip_train.encode_text_features(model, text_inputs)
        else:
            text_features = clip_train.encode_text_features(model, text_inputs)

    dataset = PairImageDataset(records, image_processor)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_batch,
    )

    output_records: List[Dict[str, Any]] = [None] * len(records)  # type: ignore[list-item]
    inference_start = time.perf_counter()
    processed_total = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            if args.precision == "fp16":
                pixel_values = pixel_values.half()
            if args.precision == "amp":
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=True):
                    image_features = model.get_image_features(pixel_values=pixel_values)
                    cosine_similarity = compute_clip_cosine_similarity(image_features, text_features)
            else:
                image_features = model.get_image_features(pixel_values=pixel_values)
                cosine_similarity = compute_clip_cosine_similarity(image_features, text_features)
            cosine_similarity = cosine_similarity.detach().cpu().tolist()

            for row_index, record_index in enumerate(batch["indices"]):
                source = records[record_index]
                output_records[record_index] = {
                    "record_id": source.get("record_id"),
                    "relative_path": source.get("relative_path"),
                    "image_path": batch["image_paths"][row_index],
                    "cosine_similarity": {
                        prompt: round(float(score), 6)
                        for prompt, score in zip(prompts, cosine_similarity[row_index])
                    },
                }
            processed_total += len(batch["indices"])

            if args.log_every > 0 and (batch_index % args.log_every == 0 or batch_index == len(loader)):
                elapsed = time.perf_counter() - inference_start
                fps = processed_total / max(elapsed, 1e-9)
                print(f"[infer] processed={processed_total}/{len(records)} fps={fps:.2f}", flush=True)

    inference_seconds = time.perf_counter() - inference_start
    inference_fps = processed_total / max(inference_seconds, 1e-9)
    print(f"[throughput] processed={processed_total} seconds={inference_seconds:.3f} fps={inference_fps:.2f}", flush=True)

    save_json_records(args.output_json, output_records, as_jsonl=as_jsonl)
    print(f"[done] wrote={args.output_json}", flush=True)


if __name__ == "__main__":
    main()

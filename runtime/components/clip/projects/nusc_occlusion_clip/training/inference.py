from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from projects.nusc_occlusion_clip.data.prompt_bank import ALL_LABELS
from projects.nusc_occlusion_clip.training.common import (
    PromptSimilarityHead,
    build_prompt_direction_classifier,
    encode_prompt_bank,
    forward_logits,
    load_checkpoint,
    load_clip_model,
)
from projects.nusc_occlusion_clip.training.dataset import build_image_transform, load_label_rows
from projects.nusc_occlusion_clip.utils.io import load_project_config, resolve_output_path, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on one crop with the fine-tuned multi-label CLIP model.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--labels-jsonl", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--crop-path", type=Path, default=None)
    parser.add_argument("--record-id", type=str, default="")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_project_config(args.config)
    labels_jsonl = args.labels_jsonl or resolve_output_path(config, "labels_jsonl")
    checkpoint_path = args.checkpoint or (resolve_output_path(config, "checkpoints_dir") / "multilabel_clip_smoke.pt")
    inference_json_path = args.output_json or resolve_output_path(config, "inference_json")
    rows = load_label_rows(labels_jsonl)

    selected_rows = []
    if args.record_id:
        for row in rows:
            if row["record_id"] == args.record_id:
                selected_rows = [row]
                break
    elif args.crop_path is not None:
        for row in rows:
            if Path(row["crop_path"]) == args.crop_path:
                selected_rows = [row]
                break
    else:
        selected_rows = rows[: max(1, args.limit)]
    if not selected_rows:
        raise ValueError("Could not resolve an inference sample.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_clip_model(config["training"]["model_name"], device=device)
    model = model.float().to(device)
    head = PromptSimilarityHead(
        num_labels=len(ALL_LABELS),
        init_scale=float(config["training"]["similarity_scale_init"]),
        max_scale=float(config["training"]["similarity_scale_max"]),
        trainable_scale=bool(config["training"]["trainable_similarity_scale"]),
        trainable_bias=bool(config["training"]["trainable_label_bias"]),
    ).to(device)
    if checkpoint_path.exists():
        checkpoint = load_checkpoint(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        if "head_state" in checkpoint:
            head.load_state_dict(checkpoint["head_state"])
    model.eval()
    head.eval()

    transform = build_image_transform(int(config["training"]["image_size"]), is_train=False, cfg=config)
    samples = []
    with torch.no_grad():
        pos_embeddings, neg_embeddings = encode_prompt_bank(model, device=device, label_names=list(ALL_LABELS))
        classifier = build_prompt_direction_classifier(pos_embeddings, neg_embeddings)
        for selected_row in selected_rows:
            image = Image.open(selected_row["crop_path"]).convert("RGB")
            image_tensor = transform(image).unsqueeze(0).to(device)
            image.close()
            logits = forward_logits(model, image_tensor, classifier, head)
            probabilities = torch.sigmoid(logits).squeeze(0).cpu().tolist()
            ranked = sorted(zip(ALL_LABELS, probabilities), key=lambda item: item[1], reverse=True)
            samples.append(
                {
                    "record_id": selected_row["record_id"],
                    "crop_path": selected_row["crop_path"],
                    "predictions": [{"label": label, "probability": float(prob)} for label, prob in ranked],
                    "top_k_predictions": [{"label": label, "probability": float(prob)} for label, prob in ranked[: max(1, args.top_k)]],
                    "ground_truth_active_labels": selected_row["active_labels"],
                    "ignored_labels": selected_row["ignored_labels"],
                }
            )
    payload = {
        "count": len(samples),
        "top_k": max(1, args.top_k),
        "samples": samples,
    }
    write_json(inference_json_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Inference JSON: {inference_json_path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from projects.nusc_occlusion_clip.data.prompt_bank import ALL_LABELS
from projects.nusc_occlusion_clip.training.common import (
    PromptSimilarityHead,
    build_prompt_direction_classifier,
    encode_prompt_bank,
    forward_logits,
    load_checkpoint,
    load_clip_model,
)
from projects.nusc_occlusion_clip.training.dataset import OcclusionClipDataset, collate_batch, load_label_rows
from projects.nusc_occlusion_clip.utils.io import load_project_config, resolve_output_path, write_json
from projects.nusc_occlusion_clip.utils.metrics import compute_multilabel_metrics, render_metric_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate zero-shot and fine-tuned CLIP on the validation split.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--labels-jsonl", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--metrics-json", type=Path, default=None)
    parser.add_argument("--metrics-md", type=Path, default=None)
    parser.add_argument("--plots-dir", type=Path, default=None)
    return parser.parse_args()


def build_val_loader(config: dict[str, Any], rows: list[dict[str, Any]], val_limit: int) -> tuple[DataLoader, list[dict[str, Any]]]:
    val_rows = [row for row in rows if row.get("split") == "val"]
    if not val_rows and rows:
        fallback = max(1, len(rows) // 5)
        val_rows = rows[-fallback:]
    if val_limit > 0:
        val_rows = val_rows[:val_limit]
    dataset = OcclusionClipDataset(
        rows=val_rows,
        image_size=int(config["training"]["image_size"]),
        is_train=False,
        cfg=config,
        label_names=list(ALL_LABELS),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
        collate_fn=collate_batch,
    )
    return loader, val_rows


def build_head(config: dict[str, Any], device: torch.device) -> PromptSimilarityHead:
    return PromptSimilarityHead(
        num_labels=len(ALL_LABELS),
        init_scale=float(config["training"]["similarity_scale_init"]),
        max_scale=float(config["training"]["similarity_scale_max"]),
        trainable_scale=bool(config["training"]["trainable_similarity_scale"]),
        trainable_bias=bool(config["training"]["trainable_label_bias"]),
    ).to(device)


def predict_probabilities(
    model: torch.nn.Module,
    head: PromptSimilarityHead,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    head.eval()
    pos_embeddings, neg_embeddings = encode_prompt_bank(model, device=device, label_names=list(ALL_LABELS))
    classifier = build_prompt_direction_classifier(pos_embeddings, neg_embeddings)
    all_probs, all_targets, all_mask = [], [], []
    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            logits = forward_logits(model, images, classifier, head)
            probs = torch.sigmoid(logits).cpu()
            all_probs.append(probs)
            all_targets.append(batch["targets"])
            all_mask.append(batch["mask"])
    return torch.cat(all_probs, dim=0), torch.cat(all_targets, dim=0), torch.cat(all_mask, dim=0)


def markdown_summary(metrics_payload: dict[str, Any]) -> str:
    lines = ["# Evaluation Metrics", ""]
    for name, metrics in metrics_payload.items():
        summary = metrics["summary"]
        lines.extend(
            [
                f"## {name}",
                f"- threshold: `{summary['threshold']}`",
                f"- macro_f1: `{summary['macro_f1']:.4f}`",
                f"- micro_f1: `{summary['micro_f1']:.4f}`",
                f"- mAP: `{summary['mAP'] if summary['mAP'] is not None else 'None'}`",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    config = load_project_config(args.config)
    labels_jsonl = args.labels_jsonl or resolve_output_path(config, "labels_jsonl")
    checkpoint_path = args.checkpoint or (resolve_output_path(config, "checkpoints_dir") / "multilabel_clip_smoke.pt")
    metrics_json_path = args.metrics_json or resolve_output_path(config, "metrics_json")
    metrics_md_path = args.metrics_md or resolve_output_path(config, "metrics_md")
    plots_dir = args.plots_dir or resolve_output_path(config, "plots_dir")

    rows = load_label_rows(labels_jsonl)
    loader, val_rows = build_val_loader(config, rows, args.val_limit or int(config["training"]["val_limit"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    payload: dict[str, Any] = {"val_size": len(val_rows)}
    baseline_model = load_clip_model(config["training"]["model_name"], device=device)
    baseline_model = baseline_model.float().to(device)
    baseline_head = build_head(config, device)
    baseline_probs, targets, mask = predict_probabilities(baseline_model, baseline_head, loader, device)
    payload["zero_shot"] = compute_multilabel_metrics(
        probabilities=baseline_probs.numpy(),
        targets=targets.numpy(),
        mask=mask.numpy(),
        label_names=list(ALL_LABELS),
        thresholds=list(config["evaluation"]["threshold_sweep"]),
        default_threshold=float(config["evaluation"]["default_threshold"]),
    )
    payload["zero_shot"]["plots"] = render_metric_plots(payload["zero_shot"], plots_dir / "zero_shot")

    if checkpoint_path.exists():
        finetuned_model = load_clip_model(config["training"]["model_name"], device=device)
        finetuned_model = finetuned_model.float().to(device)
        finetuned_head = build_head(config, device)
        checkpoint = load_checkpoint(checkpoint_path, map_location=device)
        finetuned_model.load_state_dict(checkpoint["model_state"])
        if "head_state" in checkpoint:
            finetuned_head.load_state_dict(checkpoint["head_state"])
        finetuned_probs, targets, mask = predict_probabilities(finetuned_model, finetuned_head, loader, device)
        payload["fine_tuned"] = compute_multilabel_metrics(
            probabilities=finetuned_probs.numpy(),
            targets=targets.numpy(),
            mask=mask.numpy(),
            label_names=list(ALL_LABELS),
            thresholds=list(config["evaluation"]["threshold_sweep"]),
            default_threshold=float(config["evaluation"]["default_threshold"]),
        )
        payload["fine_tuned"]["plots"] = render_metric_plots(payload["fine_tuned"], plots_dir / "fine_tuned")

    write_json(metrics_json_path, payload)
    metrics_md_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_md_path.write_text(markdown_summary({k: v for k, v in payload.items() if isinstance(v, dict) and "summary" in v}), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Metrics JSON: {metrics_json_path}")
    print(f"Metrics Markdown: {metrics_md_path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from projects.nusc_occlusion_clip.data.prompt_bank import ALL_LABELS
from projects.nusc_occlusion_clip.training.common import (
    PromptSimilarityHead,
    build_prompt_direction_classifier,
    encode_prompt_bank,
    forward_logits,
    load_clip_model,
    save_checkpoint,
    set_trainable_flags,
)
from projects.nusc_occlusion_clip.training.dataset import OcclusionClipDataset, collate_batch, load_label_rows, set_random_seed
from projects.nusc_occlusion_clip.training.losses import MaskedAsymmetricLoss, MaskedBCEWithLogitsLoss
from projects.nusc_occlusion_clip.utils.io import ensure_dir, load_project_config, resolve_output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune CLIP with multi-label prompt similarity.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--labels-jsonl", type=Path, default=None)
    parser.add_argument("--split-json", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--checkpoint-name", type=str, default="multilabel_clip_smoke.pt")
    return parser.parse_args()


def assign_split(rows: list[dict[str, Any]], split_json_path: Path | None) -> list[dict[str, Any]]:
    if split_json_path is None or not split_json_path.exists():
        return rows
    split_payload = json.loads(split_json_path.read_text(encoding="utf-8"))
    record_to_split = {}
    for split_name, record_ids in split_payload["assignments"].items():
        for record_id in record_ids:
            record_to_split[record_id] = split_name
    for row in rows:
        row["split"] = record_to_split.get(row["record_id"], row.get("split", "ignore"))
    return rows


def compute_pos_weight(rows: list[dict[str, Any]], label_names: list[str], max_pos_weight: float) -> torch.Tensor:
    positives = torch.zeros(len(label_names), dtype=torch.float32)
    valids = torch.zeros(len(label_names), dtype=torch.float32)
    for row in rows:
        for idx, label_name in enumerate(label_names):
            valids[idx] += float(row["label_mask"][label_name])
            positives[idx] += float(row["label_targets"][label_name]) * float(row["label_mask"][label_name])
    negatives = torch.clamp(valids - positives, min=1.0)
    positives = torch.clamp(positives, min=1.0)
    return torch.clamp(negatives / positives, max=max_pos_weight)


def build_dataloaders(config: dict[str, Any], rows: list[dict[str, Any]], train_limit: int, val_limit: int) -> tuple[DataLoader, DataLoader, list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows = [row for row in rows if row.get("split") == "train"]
    val_rows = [row for row in rows if row.get("split") == "val"]
    if not val_rows and train_rows:
        fallback = max(1, len(train_rows) // 5)
        val_rows = train_rows[-fallback:]
        train_rows = train_rows[:-fallback] or train_rows
    if train_limit > 0:
        train_rows = train_rows[:train_limit]
    if val_limit > 0:
        val_rows = val_rows[:val_limit]

    train_dataset = OcclusionClipDataset(
        rows=train_rows,
        image_size=int(config["training"]["image_size"]),
        is_train=True,
        cfg=config,
        label_names=list(ALL_LABELS),
    )
    val_dataset = OcclusionClipDataset(
        rows=val_rows,
        image_size=int(config["training"]["image_size"]),
        is_train=False,
        cfg=config,
        label_names=list(ALL_LABELS),
    )
    batch_size = int(config["training"]["batch_size"])
    num_workers = int(config["training"]["num_workers"])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_batch)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_batch)
    return train_loader, val_loader, train_rows, val_rows


def run_epoch(
    model: torch.nn.Module,
    head: PromptSimilarityHead,
    loader: DataLoader,
    loss_fn: torch.nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    freeze_text: bool,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    head.train(is_train)
    running_loss = 0.0
    sample_count = 0
    cached_classifier = None
    if freeze_text:
        with torch.no_grad():
            pos_embeddings, neg_embeddings = encode_prompt_bank(model, device=device, label_names=list(ALL_LABELS))
            cached_classifier = build_prompt_direction_classifier(pos_embeddings, neg_embeddings)
    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            classifier = cached_classifier
            if classifier is None:
                pos_embeddings, neg_embeddings = encode_prompt_bank(model, device=device, label_names=list(ALL_LABELS))
                classifier = build_prompt_direction_classifier(pos_embeddings, neg_embeddings)
            logits = forward_logits(model, images, classifier, head)
            loss = loss_fn(logits, targets, mask)
        if is_train:
            assert optimizer is not None and scaler is not None
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        batch_size = images.shape[0]
        running_loss += float(loss.item()) * batch_size
        sample_count += batch_size
    return running_loss / max(1, sample_count)


def main() -> None:
    args = parse_args()
    config = load_project_config(args.config)
    labels_jsonl = args.labels_jsonl or resolve_output_path(config, "labels_jsonl")
    split_json = args.split_json or resolve_output_path(config, "split_json")
    checkpoint_dir = resolve_output_path(config, "checkpoints_dir")
    ensure_dir(checkpoint_dir)

    set_random_seed(int(config["training"]["seed"]))
    rows = assign_split(load_label_rows(labels_jsonl), split_json)
    train_limit = args.train_limit or int(config["training"]["train_limit"])
    val_limit = args.val_limit or int(config["training"]["val_limit"])
    train_loader, val_loader, train_rows, val_rows = build_dataloaders(config, rows, train_limit, val_limit)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_clip_model(config["training"]["model_name"], device=device)
    model = model.float()
    model.to(device)
    head = PromptSimilarityHead(
        num_labels=len(ALL_LABELS),
        init_scale=float(config["training"]["similarity_scale_init"]),
        max_scale=float(config["training"]["similarity_scale_max"]),
        trainable_scale=bool(config["training"]["trainable_similarity_scale"]),
        trainable_bias=bool(config["training"]["trainable_label_bias"]),
    ).to(device)
    freeze_text = bool(config["training"]["freeze_text_encoder"])
    set_trainable_flags(model, freeze_text=freeze_text, freeze_visual=bool(config["training"]["freeze_visual_encoder"]))

    pos_weight = compute_pos_weight(train_rows, list(ALL_LABELS), float(config["training"]["max_pos_weight"])).to(device)
    if bool(config["training"]["use_asymmetric_bce"]):
        loss_fn = MaskedAsymmetricLoss(
            gamma_neg=float(config["training"]["asymmetric_gamma_neg"]),
            gamma_pos=float(config["training"]["asymmetric_gamma_pos"]),
        )
    else:
        loss_fn = MaskedBCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = AdamW(
        [parameter for parameter in list(model.parameters()) + list(head.parameters()) if parameter.requires_grad],
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda" and bool(config["training"]["amp"]))
    epochs = args.epochs or int(config["training"]["epochs"])

    history = []
    for epoch_idx in range(epochs):
        train_loss = run_epoch(model, head, train_loader, loss_fn, device, optimizer, scaler, freeze_text=freeze_text)
        val_loss = run_epoch(model, head, val_loader, loss_fn, device, optimizer=None, scaler=None, freeze_text=freeze_text)
        scale_value = float(head.scale().detach().cpu().item())
        history.append({"epoch": epoch_idx + 1, "train_loss": train_loss, "val_loss": val_loss, "similarity_scale": scale_value})
        print(f"epoch={epoch_idx + 1} train_loss={train_loss:.6f} val_loss={val_loss:.6f} similarity_scale={scale_value:.4f}")

    checkpoint_path = checkpoint_dir / args.checkpoint_name
    save_checkpoint(
        checkpoint_path,
        {
            "model_state": model.state_dict(),
            "head_state": head.state_dict(),
            "history": history,
            "label_names": list(ALL_LABELS),
            "config": config,
            "train_size": len(train_rows),
            "val_size": len(val_rows),
        },
    )
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()

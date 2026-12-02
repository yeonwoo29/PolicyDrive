from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

from projects.nusc_occlusion_clip.utils.io import ensure_dir


def compute_multilabel_metrics(
    probabilities: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
    label_names: list[str],
    thresholds: list[float],
    default_threshold: float,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "per_label": {},
        "threshold_sweep": [],
    }
    valid_any = mask.astype(bool)

    for label_idx, label_name in enumerate(label_names):
        valid = valid_any[:, label_idx]
        if valid.sum() == 0:
            metrics["per_label"][label_name] = {"valid_count": 0}
            continue
        y_true = targets[valid, label_idx]
        y_prob = probabilities[valid, label_idx]
        y_pred = (y_prob >= default_threshold).astype(np.int64)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            average="binary",
            zero_division=0,
        )
        ap = float(average_precision_score(y_true, y_prob)) if np.unique(y_true).size > 1 else None
        metrics["per_label"][label_name] = {
            "valid_count": int(valid.sum()),
            "positive_count": int(y_true.sum()),
            "ap": ap,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

    best_threshold = default_threshold
    best_macro_f1 = -1.0
    for threshold in thresholds:
        threshold_metrics = compute_threshold_metrics(probabilities, targets, mask, threshold)
        threshold_metrics["threshold"] = float(threshold)
        metrics["threshold_sweep"].append(threshold_metrics)
        if threshold_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = threshold_metrics["macro_f1"]
            best_threshold = float(threshold)

    metrics["default_threshold"] = float(default_threshold)
    metrics["best_threshold"] = float(best_threshold)
    metrics["summary"] = compute_threshold_metrics(probabilities, targets, mask, best_threshold)
    metrics["summary"]["threshold"] = float(best_threshold)

    ap_values = [value["ap"] for value in metrics["per_label"].values() if value.get("ap") is not None]
    metrics["summary"]["mAP"] = float(np.mean(ap_values)) if ap_values else None
    return metrics


def compute_threshold_metrics(probabilities: np.ndarray, targets: np.ndarray, mask: np.ndarray, threshold: float) -> dict[str, float]:
    per_label_f1: list[float] = []
    tp = fp = fn = 0
    for label_idx in range(targets.shape[1]):
        valid = mask[:, label_idx].astype(bool)
        if valid.sum() == 0:
            continue
        y_true = targets[valid, label_idx].astype(np.int64)
        y_pred = (probabilities[valid, label_idx] >= threshold).astype(np.int64)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            average="binary",
            zero_division=0,
        )
        per_label_f1.append(float(f1))
        tp += int(((y_pred == 1) & (y_true == 1)).sum())
        fp += int(((y_pred == 1) & (y_true == 0)).sum())
        fn += int(((y_pred == 0) & (y_true == 1)).sum())

    precision_micro = tp / max(1, tp + fp)
    recall_micro = tp / max(1, tp + fn)
    micro_f1 = 0.0
    if precision_micro + recall_micro > 0:
        micro_f1 = 2 * precision_micro * recall_micro / (precision_micro + recall_micro)
    return {
        "macro_f1": float(np.mean(per_label_f1)) if per_label_f1 else 0.0,
        "micro_f1": float(micro_f1),
        "micro_precision": float(precision_micro),
        "micro_recall": float(recall_micro),
    }


def render_metric_plots(metrics: dict[str, Any], output_dir: Path) -> dict[str, str]:
    ensure_dir(output_dir)
    saved: dict[str, str] = {}

    thresholds = [row["threshold"] for row in metrics["threshold_sweep"]]
    macro_f1 = [row["macro_f1"] for row in metrics["threshold_sweep"]]
    micro_f1 = [row["micro_f1"] for row in metrics["threshold_sweep"]]

    plt.figure(figsize=(7, 4))
    plt.plot(thresholds, macro_f1, label="macro_f1", marker="o")
    plt.plot(thresholds, micro_f1, label="micro_f1", marker="s")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.title("Threshold Sweep")
    plt.grid(True, alpha=0.25)
    plt.legend()
    sweep_path = output_dir / "threshold_sweep.png"
    plt.tight_layout()
    plt.savefig(sweep_path)
    plt.close()
    saved["threshold_sweep"] = str(sweep_path)

    labels = list(metrics["per_label"].keys())
    ap_values = [metrics["per_label"][label].get("ap") or 0.0 for label in labels]
    plt.figure(figsize=(10, 4))
    plt.bar(labels, ap_values)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("AP")
    plt.title("Per-label AP")
    ap_path = output_dir / "per_label_ap.png"
    plt.tight_layout()
    plt.savefig(ap_path)
    plt.close()
    saved["per_label_ap"] = str(ap_path)
    return saved


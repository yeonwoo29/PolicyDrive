#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
import sys
import time
import types
from pathlib import Path
from typing import Iterable, List, Sequence

import cv2
import numpy as np
import torch
from PIL import Image


REORDER_TO_AUTOENCODER = [10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1]
DEFAULT_PROMPTS = [
    "Rooftop-Front-Left occlusion",
    "Rooftop-Front-Right occlusion",
    "Rooftop-Rear-Left occlusion",
    "Rooftop-Rear-Right occlusion",
    "Light-Front-Left occlusion",
    "Light-Front-Right occlusion",
    "Light-Rear-Left occlusion",
    "Light-Rear-Right occlusion",
    "Wheel-Front-Left occlusion",
    "Wheel-Front-Right occlusion",
    "Wheel-Rear-Left occlusion",
    "Wheel-Rear-Right occlusion",
    "No occlusion",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ann-pkl",
        type=Path,
        required=True,
        help="Perception nuScenes info pickle.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="nuScenes data root matching Perception/data/nuscenes.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Root directory for per-image .npz cache files.",
    )
    parser.add_argument(
        "--keypoint-repo",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--clip-repo",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--autoencoder-script-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--bbox-checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--keypoint-checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--autoencoder-checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument("--clip-model", type=str, default="ViT-B/32")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--gpus", type=str, default="0")
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--max-detections", type=int, default=20)
    parser.add_argument("--stage1-score-thresh", type=float, default=0.15)
    parser.add_argument("--stage2-score-thresh", type=float, default=0.10)
    parser.add_argument("--crop-margin", type=float, default=0.05)
    parser.add_argument(
        "--load-interval",
        type=int,
        default=1,
        help="Subsample dataset infos before collecting curr/adj image paths.",
    )
    parser.add_argument(
        "--adjacent-offsets",
        type=int,
        nargs="*",
        default=[1],
        help="Offsets matching Perception temporal selection on the subsampled infos.",
    )
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--limit-images", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--progress-every", type=int, default=50)
    return parser.parse_args()


def load_prompts(prompt_file: Path) -> List[str]:
    if not prompt_file.exists():
        return list(DEFAULT_PROMPTS)
    prompts = [line.strip() for line in prompt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(prompts) != 13:
        raise ValueError(f"Expected 13 prompts, got {len(prompts)} from {prompt_file}")
    return prompts


def load_infos(path: Path, load_interval: int) -> List[dict]:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    infos = payload["infos"] if isinstance(payload, dict) and "infos" in payload else payload
    infos = list(sorted(infos, key=lambda item: item["timestamp"]))
    if load_interval > 1:
        infos = infos[::load_interval]
    return infos


def collect_image_paths(
    infos: Sequence[dict],
    adjacent_offsets: Sequence[int],
    limit_samples: int | None,
    limit_images: int | None,
) -> List[str]:
    seen = set()
    ordered: List[str] = []
    sample_count = len(infos) if limit_samples is None else min(len(infos), int(limit_samples))
    for index in range(sample_count):
        info = infos[index]
        candidate_infos = [info]
        for offset in adjacent_offsets:
            select_index = max(index - int(offset), 0)
            select_info = infos[select_index]
            if select_info.get("scene_token") != info.get("scene_token"):
                select_info = info
            candidate_infos.append(select_info)
        for candidate in candidate_infos:
            for cam_info in candidate["cams"].values():
                image_path = str(cam_info["data_path"]).replace("\\", "/")
                if image_path in seen:
                    continue
                seen.add(image_path)
                ordered.append(image_path)
                if limit_images is not None and len(ordered) >= int(limit_images):
                    return ordered
    return ordered


def relative_under_data_root(data_root: Path, image_path: str) -> Path:
    normalized = image_path.replace("\\", "/")
    prefix = "data/nuscenes/"
    if normalized.startswith(prefix):
        return Path(normalized[len(prefix) :])
    candidate = Path(normalized)
    if candidate.is_absolute():
        return candidate.relative_to(data_root)
    return candidate


def output_path_for_image(output_root: Path, image_rel_to_data_root: Path) -> Path:
    try:
        relative = image_rel_to_data_root.relative_to("samples")
    except ValueError as exc:
        raise ValueError(f"Expected path under samples/, got {image_rel_to_data_root}") from exc
    return output_root / "samples" / relative.with_suffix(".npz")


def crop_bgr(image_bgr: np.ndarray, bbox_xyxy: np.ndarray) -> np.ndarray | None:
    height, width = image_bgr.shape[:2]
    x0, y0, x1, y1 = [int(round(float(v))) for v in bbox_xyxy.tolist()]
    x0 = max(0, min(x0, width - 1))
    y0 = max(0, min(y0, height - 1))
    x1 = max(x0 + 1, min(x1, width))
    y1 = max(y0 + 1, min(y1, height))
    if x1 <= x0 or y1 <= y0:
        return None
    return image_bgr[y0:y1, x0:x1].copy()


def build_empty_payload() -> dict:
    return {
        "bboxes": np.zeros((0, 4), dtype=np.float32),
        "restored_keypoints": np.zeros((0, 12, 2), dtype=np.float32),
        "clip_raw": np.zeros((0, 13), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "restoration_gate": np.zeros((0, 12), dtype=np.float32),
    }


def save_payload(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def main() -> None:
    args = parse_args()
    start_time = time.time()
    device = torch.device(args.device)

    if str(args.keypoint_repo) not in sys.path:
        sys.path.insert(0, str(args.keypoint_repo))
    from two_stage_keypoint import TwoStageCarPoseDetector

    if str(args.clip_repo) not in sys.path:
        sys.path.insert(0, str(args.clip_repo))
    import clip

    if str(args.autoencoder_script_dir) not in sys.path:
        sys.path.insert(0, str(args.autoencoder_script_dir))
    pathlib_local = types.ModuleType("pathlib._local")
    pathlib_local.WindowsPath = Path
    pathlib_local.PosixPath = Path
    sys.modules["pathlib._local"] = pathlib_local
    from train_clip_gated_vehicle_keypoint_autoencoder import load_model_from_checkpoint, normalize_pair

    infos = load_infos(args.ann_pkl, args.load_interval)
    image_paths = collect_image_paths(
        infos,
        adjacent_offsets=args.adjacent_offsets,
        limit_samples=args.limit_samples,
        limit_images=args.limit_images,
    )
    print(f"[cache] infos={len(infos)} unique_images={len(image_paths)}", flush=True)

    detector = TwoStageCarPoseDetector(
        bbox_checkpoint=args.bbox_checkpoint,
        keypoint_checkpoint=args.keypoint_checkpoint,
        topk=args.topk,
        gpus=args.gpus,
        crop_margin=args.crop_margin,
        stage1_score_thresh=args.stage1_score_thresh,
        stage2_score_thresh=args.stage2_score_thresh,
        max_detections=args.max_detections,
        final_bbox_source="stage1",
    )

    clip_model, clip_preprocess = clip.load(args.clip_model, device=device, jit=False)
    clip_model.eval()
    prompts = load_prompts(args.prompt_file)
    text_tokens = clip.tokenize(prompts, truncate=True).to(device)
    with torch.no_grad():
        text_features = clip_model.encode_text(text_tokens).float()
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    ae_model = load_model_from_checkpoint(args.autoencoder_checkpoint, device)
    ae_model.eval()

    processed = 0
    skipped_existing = 0
    empty_images = 0
    total_detections = 0
    total_restored = 0
    for image_index, image_path in enumerate(image_paths, start=1):
        rel_under_root = relative_under_data_root(args.data_root, image_path)
        image_abs = args.data_root / rel_under_root
        cache_path = output_path_for_image(args.output_root, rel_under_root)
        if args.skip_existing and cache_path.exists():
            skipped_existing += 1
            continue

        image_bgr = cv2.imread(str(image_abs))
        if image_bgr is None:
            raise FileNotFoundError(f"Could not load image: {image_abs}")

        detections = detector.run(image_bgr)
        total_detections += len(detections)

        bboxes: List[np.ndarray] = []
        restored_points: List[np.ndarray] = []
        clip_raws: List[np.ndarray] = []
        scores: List[float] = []
        gates: List[np.ndarray] = []

        with torch.no_grad():
            for det in detections:
                if det.stage2_detection is None:
                    continue
                final_det = np.asarray(det.final_detection, dtype=np.float32)
                score = float(final_det[4])
                if score < args.stage2_score_thresh:
                    continue

                bbox = final_det[:4].astype(np.float32)
                crop = crop_bgr(image_bgr, bbox)
                if crop is None or crop.size == 0:
                    continue

                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crop_pil = Image.fromarray(crop_rgb)
                clip_input = clip_preprocess(crop_pil).unsqueeze(0).to(device)
                image_features = clip_model.encode_image(clip_input).float()
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                clip_raw = (image_features @ text_features.T).squeeze(0).cpu().numpy().astype(np.float32)

                keypoints = final_det[5:].reshape(12, 2).astype(np.float32)
                if not np.isfinite(keypoints).all():
                    continue
                keypoints_auto = keypoints[REORDER_TO_AUTOENCODER]
                input_norm, _, center, scale = normalize_pair(keypoints_auto, keypoints_auto)
                input_tensor = torch.from_numpy(input_norm.reshape(1, -1)).to(device)
                clip_tensor = torch.from_numpy(clip_raw.reshape(1, -1)).to(device)
                outputs = ae_model(input_tensor, clip_tensor)
                prediction_norm = outputs["prediction"].view(12, 2).cpu().numpy()
                restored_auto = prediction_norm * scale + center[None, :]
                gate = outputs["gate"].view(12).cpu().numpy().astype(np.float32)

                bboxes.append(bbox)
                restored_points.append(restored_auto.astype(np.float32))
                clip_raws.append(clip_raw)
                scores.append(score)
                gates.append(gate)

        if not bboxes:
            empty_images += 1
            payload = build_empty_payload()
        else:
            total_restored += len(bboxes)
            payload = {
                "bboxes": np.stack(bboxes, axis=0).astype(np.float32),
                "restored_keypoints": np.stack(restored_points, axis=0).astype(np.float32),
                "clip_raw": np.stack(clip_raws, axis=0).astype(np.float32),
                "scores": np.asarray(scores, dtype=np.float32),
                "restoration_gate": np.stack(gates, axis=0).astype(np.float32),
            }
        save_payload(cache_path, payload)
        processed += 1

        if args.progress_every > 0 and (image_index % args.progress_every == 0 or image_index == len(image_paths)):
            elapsed = max(time.time() - start_time, 1e-6)
            print(
                f"[cache] done={image_index}/{len(image_paths)} saved={processed} "
                f"empty={empty_images} restored={total_restored} "
                f"img_per_min={image_index / elapsed * 60.0:.2f}",
                flush=True,
            )

    elapsed = time.time() - start_time
    print(
        f"[done] images={len(image_paths)} processed={processed} skipped_existing={skipped_existing} "
        f"empty={empty_images} total_detections={total_detections} total_restored={total_restored} "
        f"elapsed_sec={elapsed:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

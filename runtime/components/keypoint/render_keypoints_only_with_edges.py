from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


EDGE_PAIRS = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 9),
    (10, 11),
    (0, 2),
    (2, 6),
    (6, 10),
    (10, 8),
    (8, 4),
    (4, 0),
    (1, 3),
    (3, 7),
    (7, 11),
    (11, 9),
    (9, 5),
    (5, 1),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render keypoints only with custom edges from infer_crops.py predictions."
    )
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--score-thresh", type=float, default=0.0)
    parser.add_argument("--line-color", default="0,255,255", help="B,G,R")
    parser.add_argument("--point-color", default="0,255,0", help="B,G,R")
    parser.add_argument("--line-thickness", type=int, default=2)
    parser.add_argument("--point-radius", type=int, default=3)
    parser.add_argument("--skip-empty", action="store_true")
    return parser.parse_args()


def parse_color(text: str) -> tuple[int, int, int]:
    parts = [int(x.strip()) for x in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected B,G,R color triple, got: {text}")
    return tuple(parts)  # type: ignore[return-value]


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def kp_is_valid(pt: list[float] | tuple[float, float]) -> bool:
    x, y = float(pt[0]), float(pt[1])
    return not (x <= 0.0 and y <= 0.0)


def main():
    args = parse_args()
    image_root = args.image_root.expanduser().resolve()
    predictions_path = args.predictions.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_root.exists():
        raise FileNotFoundError(f"Missing image root: {image_root}")
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing predictions: {predictions_path}")

    line_color = parse_color(args.line_color)
    point_color = parse_color(args.point_color)
    records = load_records(predictions_path)

    rendered = 0
    empty = 0
    missing = 0
    for record in records:
        image_path = image_root / Path(record["relative_path"])
        image = cv2.imread(str(image_path))
        if image is None:
            missing += 1
            continue

        detections = record.get("detections", [])
        if not detections:
            empty += 1
            if args.skip_empty:
                continue
            canvas = image
        else:
            det = detections[0]
            score = float(det.get("score", 0.0))
            if score < args.score_thresh:
                empty += 1
                if args.skip_empty:
                    continue
                canvas = image
            else:
                keypoints = det["keypoints_xy"]
                canvas = image.copy()
                for a, b in EDGE_PAIRS:
                    if a >= len(keypoints) or b >= len(keypoints):
                        continue
                    if not kp_is_valid(keypoints[a]) or not kp_is_valid(keypoints[b]):
                        continue
                    pt1 = (int(round(keypoints[a][0])), int(round(keypoints[a][1])))
                    pt2 = (int(round(keypoints[b][0])), int(round(keypoints[b][1])))
                    cv2.line(canvas, pt1, pt2, line_color, args.line_thickness, cv2.LINE_AA)
                for x, y in keypoints:
                    if not kp_is_valid((x, y)):
                        continue
                    cv2.circle(
                        canvas,
                        (int(round(x)), int(round(y))),
                        args.point_radius,
                        point_color,
                        -1,
                        lineType=cv2.LINE_AA,
                    )

        out_path = output_dir / Path(record["relative_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), canvas)
        rendered += 1

    summary = {
        "image_root": str(image_root),
        "predictions": str(predictions_path),
        "output_dir": str(output_dir),
        "rendered_images": rendered,
        "empty_records": empty,
        "missing_images": missing,
        "edge_pairs": EDGE_PAIRS,
        "line_color_bgr": line_color,
        "point_color_bgr": point_color,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

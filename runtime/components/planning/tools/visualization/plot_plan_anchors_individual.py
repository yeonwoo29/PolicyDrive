from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COMMAND_NAMES = ("turn_right", "turn_left", "go_straight")


def parse_args():
    parser = ArgumentParser(
        description="Render each planning anchor as a separate origin-centered image."
    )
    parser.add_argument(
        "--input",
        default="data/kmeans/kmeans_plan_by_cmd_33.npy",
        help="Path to a (3, K, T, 2) planning anchor library.",
    )
    parser.add_argument(
        "--output-dir",
        default="vis_output/kmeans_plan_by_cmd_33_individual",
        help="Directory to store one image per path.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Saved image DPI.",
    )
    parser.add_argument(
        "--line-width",
        type=float,
        default=2.0,
        help="Trajectory line width.",
    )
    return parser.parse_args()


def load_anchors(path):
    anchors = np.load(path)
    if anchors.ndim != 4 or anchors.shape[0] != 3 or anchors.shape[-1] != 2:
        raise ValueError(
            f"Expected a (3, K, T, 2) array, but received shape {anchors.shape}."
        )
    return anchors.astype(np.float32)


def build_paths_with_origin(anchors):
    origin = np.zeros((*anchors.shape[:2], 1, 2), dtype=anchors.dtype)
    return np.concatenate([origin, anchors], axis=2)


def compute_plot_window(paths):
    x_max = float(np.abs(paths[..., 0]).max())
    y_max = float(np.maximum(paths[..., 1], 0.0).max())
    x_pad = max(0.5, x_max * 0.08)
    y_pad = max(0.5, y_max * 0.08)
    side = max(2.0 * (x_max + x_pad), y_max + y_pad)
    half_width = side / 2.0
    return half_width, side


def render_path(path, half_width, side, output_path, line_width, dpi):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(path[:, 0], path[:, 1], color="black", linewidth=line_width)
    ax.set_xlim(-half_width, half_width)
    ax.set_ylim(0.0, side)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    fig.tight_layout(pad=0)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    anchors = load_anchors(input_path)
    paths = build_paths_with_origin(anchors)
    half_width, side = compute_plot_window(paths)

    for cmd_idx, cmd_name in enumerate(COMMAND_NAMES):
        cmd_dir = output_dir / cmd_name
        cmd_dir.mkdir(parents=True, exist_ok=True)
        for anchor_idx, path in enumerate(paths[cmd_idx]):
            output_path = cmd_dir / f"{cmd_name}_anchor_{anchor_idx:03d}.png"
            render_path(
                path=path,
                half_width=half_width,
                side=side,
                output_path=output_path,
                line_width=args.line_width,
                dpi=args.dpi,
            )

    print(f"Saved {anchors.shape[0] * anchors.shape[1]} images to {output_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run Perception fast fine-tuning over shards with validation after each shard."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/perception/perception-r50-nuimage-cbgs-fast100-ft-lr2e5.py"))
    parser.add_argument("--work-dir", type=Path, default=Path("work_dirs/perception-r50-nuimage-cbgs-fast100-ft-lr2e5"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, default=Path("work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth"))
    parser.add_argument("--max-shards", type=int, default=30)
    parser.add_argument("--checkpoint-suffix", type=str, default="_ema.pth")
    parser.add_argument("--val-ann-file", type=Path, default=None)
    return parser.parse_args()


def run(command: list[str], cwd: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[run] " + " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            handle.write(line)
            handle.flush()
        returncode = proc.wait()
    if returncode != 0:
        raise RuntimeError(f"failed ({returncode}): {' '.join(command)}; log={log_path}")


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    python_exe = sys.executable
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    val_pkl = args.val_ann_file if args.val_ann_file is not None else Path(manifest["val_subset_pkl"])
    shards = manifest["shards"][: args.max_shards]
    args.work_dir.mkdir(parents=True, exist_ok=True)

    previous_checkpoint = args.initial_checkpoint
    rows = []
    for shard in shards:
        shard_index = int(shard["index"])
        shard_pkl = Path(shard["path"])
        shard_work_dir = args.work_dir / f"shard_{shard_index:03d}"
        shard_work_dir.mkdir(parents=True, exist_ok=True)

        cfg_options = [
            f"data.train.dataset.ann_file={shard_pkl.as_posix()}",
            f"data.val.ann_file={val_pkl.as_posix()}",
            f"data.test.ann_file={val_pkl.as_posix()}",
            f"load_from={previous_checkpoint.as_posix()}",
        ]
        run(
            [
                python_exe,
                "tools/train.py",
                str(args.config),
                "--work-dir",
                str(shard_work_dir),
                "--cfg-options",
                *cfg_options,
            ],
            cwd=repo_root,
            log_path=shard_work_dir / "train.log",
        )

        checkpoint = shard_work_dir / f"epoch_1{args.checkpoint_suffix}"
        if not checkpoint.exists():
            checkpoint = shard_work_dir / "epoch_1.pth"
        previous_checkpoint = checkpoint

        formatted_dir = shard_work_dir / "eval" / "formatted"
        subset_eval_dir = shard_work_dir / "eval" / "subset_eval"
        run(
            [
                python_exe,
                "tools/test.py",
                str(args.config),
                str(checkpoint),
                "--format-only",
                "--eval-options",
                f"jsonfile_prefix={formatted_dir.as_posix()}",
                "--cfg-options",
                f"data.test.ann_file={val_pkl.as_posix()}",
            ],
            cwd=repo_root,
            log_path=shard_work_dir / "eval" / "test_format.log",
        )
        result_json = formatted_dir / "pts_bbox" / "results_nusc.json"
        run(
            [
                python_exe,
                "tools/eval_nuscenes_subset.py",
                "--result-path",
                str(result_json),
                "--output-dir",
                str(subset_eval_dir),
            ],
            cwd=repo_root,
            log_path=shard_work_dir / "eval" / "subset_eval.log",
        )

        summary = json.loads((subset_eval_dir / "metrics_summary.json").read_text(encoding="utf-8"))
        row = {
            "shard": shard_index,
            "train_samples": int(shard.get("samples", -1)),
            "checkpoint": str(checkpoint),
            "mAP": summary["mean_ap"],
            "NDS": summary["nd_score"],
            "mATE": summary["tp_errors"]["trans_err"],
            "mASE": summary["tp_errors"]["scale_err"],
            "mAOE": summary["tp_errors"]["orient_err"],
            "mAVE": summary["tp_errors"]["vel_err"],
            "mAAE": summary["tp_errors"]["attr_err"],
        }
        rows.append(row)
        (args.work_dir / "shard_metrics_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(json.dumps(row, indent=2), flush=True)

    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()

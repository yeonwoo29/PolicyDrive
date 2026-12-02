Planning NuScenes V3 Package
==================================

This v3 folder is the compact runnable package for:

- original Planning baseline training / inference
- our command-free GNN policy + command prediction module training / inference
- visualization scripts needed for anchors, BEV/camera result views, and comparison videos

The package intentionally does not keep large regenerated result pickles or rendered videos.
Full eval/test commands will recreate `results.pkl` under their `work_dir`; remove those files
after use if disk space matters.

Expected Metrics
----------------

| run | command handling | log in v3 | obj_box_col | L2 | runtime |
| --- | --- | --- | ---: | ---: | ---: |
| original baseline | GT/NuScenes command | `work_dirs/planning_small_stage2/eval_20260427_023543.log` | 0.067% | 0.5674 | 201.2 ms/img |
| original baseline | random command seed0 | `work_dirs/planning_small_stage2/eval_random_seed0_metric_recheck/eval.log` | 0.872% | 0.8797 | not benchmarked |
| our command-free best | predicted command, no GT command | `work_dirs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2/eval_b1_official.log` | 0.048% | 0.4647 | 228.4 ms/img |

Runtime logs:

- baseline: `work_dirs/planning_small_stage2/baseline_benchmark_1000.log`
- our command-free best: `work_dirs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2/benchmark_1000.log`

Important Files Kept
--------------------

- original Planning code: `projects/`, `tools/`, `scripts/`, `configs/`
- planning and backbone checkpoints are supplied externally
- our training/eval checkpoints and scorers under selected `work_dirs/`
- NuScenes info files under `data/infos/`
- planning anchors under `data/kmeans/`
- policy label report assets under `nuScenes_policy_label/`
- NuScenes data symlink: `data/nuscenes -> /data_set/detection/nuScenes_data`

Setup
-----

```bash
cd /workspace/Planning
export PYTHONPATH=.
PY=python
```

Baseline Eval
-------------

GT/NuScenes command baseline:

```bash
PYTHONPATH=. $PY tools/test.py \
  projects/configs/planning_configs/planning_small_stage2.py \
  ckpts/planning_nusc_stage2.pth \
  --eval bbox \
  --cfg-options work_dir=work_dirs/planning_small_stage2/recheck_gt_command
```

Random-command seed0 baseline:

```bash
PYTHONPATH=. $PY tools/test.py \
  projects/configs/planning_configs/planning_small_stage2.py \
  ckpts/planning_nusc_stage2.pth \
  --eval bbox \
  --command-mode random \
  --command-seed 0 \
  --cfg-options work_dir=work_dirs/planning_small_stage2/recheck_random_seed0
```

Our Command-Free Best Eval
--------------------------

```bash
PYTHONPATH=. $PY tools/test.py \
  projects/configs/planning_configs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2.py \
  work_dirs/planning_small_stage2_rl_behavior_context_v121_cmdbest_l2first_predcmd_prior3_eval/iter_1200_predcmd_merged.pth \
  --eval bbox \
  --cfg-options work_dir=work_dirs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2/recheck
```

Runtime Benchmark
-----------------

```bash
PYTHONPATH=. $PY tools/benchmark.py \
  projects/configs/planning_configs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2.py \
  --checkpoint work_dirs/planning_small_stage2_rl_behavior_context_v121_cmdbest_l2first_predcmd_prior3_eval/iter_1200_predcmd_merged.pth \
  --samples 1000
```

Training
--------

Original baseline stage2 training:

```bash
PYTHONPATH=. $PY tools/train.py \
  projects/configs/planning_configs/planning_small_stage2.py
```

Our command-free selector fine-tuning:

```bash
PYTHONPATH=. $PY tools/train.py \
  projects/configs/planning_configs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_selectoronly_finetune.py
```

Visualization
-------------

Generic result visualization:

```bash
PYTHONPATH=. $PY tools/visualization/visualize.py \
  projects/configs/planning_configs/planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2.py \
  --result-path path/to/results.pkl \
  --out-dir vis_output/free_best
```

Anchor visualization:

```bash
PYTHONPATH=. $PY tools/visualization/plot_plan_anchors_individual.py \
  --input data/kmeans/kmeans_plan_6.npy \
  --output-dir vis_output/anchors/kmeans_plan_6
```

Comparison video helpers are present:

- `tools/make_random_command_ours_top10_videos.py`
- `tools/make_l2first_top10_videos.py`
- `tools/make_official_top10_videos.py`

Verification Done
-----------------

- selected baseline/free configs load with `mmcv.Config.fromfile`
- selected `ann_file`, `load_from`, `pretrained`, scorer paths exist inside v3
- visualization scripts compile and their `--help` entrypoints run
- no `results.pkl`, `*.pyc`, `__pycache__`, `.git`, or `.codex` files remain
- only expected symlink is `data/nuscenes`

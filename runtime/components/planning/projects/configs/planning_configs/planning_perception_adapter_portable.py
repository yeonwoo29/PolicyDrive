import os

_base_ = [
    "./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2_perception_adapter_train.py"
]

perception_train_result = os.environ["PERCEPTION_TRAIN_RESULT"]
perception_val_result = os.environ["PERCEPTION_VAL_RESULT"]
work_dir = os.environ.get(
    "PLANNING_WORK_DIR",
    "work_dirs/planning_perception_adapter_portable",
)

model = dict(
    head=dict(
        skip_det_loss_with_external_det=True,
        external_det_adapter=dict(
            result_paths=[perception_train_result, perception_val_result],
            missing_policy="fallback",
            fill_policy="background",
        ),
    )
)

load_from = os.environ.get("PLANNING_CKPT") or None


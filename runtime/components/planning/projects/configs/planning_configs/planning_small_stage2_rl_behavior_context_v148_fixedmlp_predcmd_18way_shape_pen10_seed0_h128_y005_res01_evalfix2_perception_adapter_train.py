_base_ = [
    "./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2_perception_adapter.py"
]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_perception_adapter_train"
)
find_unused_parameters = True

perception_train_result_path = (
    "/workspace/multiview/Perception/work_dirs/"
    "perception-r50-nuimage-cbgs-kpaux-trackmem-best-train-score010/"
    "eval/formatted/pts_bbox/results_nusc.json"
)
perception_val_result_path = (
    "/workspace/multiview/Perception/work_dirs/"
    "perception-r50-nuimage-cbgs-kpaux-trackmem-best-fullval-score010/"
    "eval/formatted/pts_bbox/results_nusc.json"
)

model = dict(
    head=dict(
        skip_det_loss_with_external_det=True,
        external_det_adapter=dict(
            result_paths=[
                perception_train_result_path,
                perception_val_result_path,
            ],
        ),
    )
)

_base_ = [
    "./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2.py"
]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_perception_adapter"
)

perception_result_paths = [
    "/workspace/multiview/Perception/work_dirs/"
    "perception-r50-nuimage-cbgs-kpaux-trackmem-best-fullval-score010/"
    "eval/formatted/pts_bbox/results_nusc.json"
]

model = dict(
    head=dict(
        external_det_adapter=dict(
            type="PerceptionDetectionAdapter",
            result_paths=perception_result_paths,
            embed_dims=256,
            max_num=900,
            score_threshold=0.1,
            missing_policy="fallback",
            fill_policy="background",
            zero_init_feature=True,
        ),
        skip_det_loss_with_external_det=False,
    )
)

optimizer = dict(
    paramwise_cfg=dict(
        custom_keys=dict(
            {
                "head.external_det_adapter": dict(lr_mult=20.0, decay_mult=1.0),
            }
        )
    )
)

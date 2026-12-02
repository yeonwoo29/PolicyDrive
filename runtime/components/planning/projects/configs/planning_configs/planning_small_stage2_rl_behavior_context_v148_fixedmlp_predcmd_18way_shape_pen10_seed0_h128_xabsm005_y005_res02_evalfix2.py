_base_ = ["./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2.py"]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_xabsm005_y005_res02_evalfix2"
)

model = dict(
    head=dict(
        motion_plan_head=dict(
            planning_decoder=dict(
                mode_score_x_abs_end_weight=-0.05,
                mode_score_y_end_weight=0.05,
                mode_shape_scorer_residual_weight=0.2,
            ),
        )
    )
)

_base_ = ["./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen25_h128_evalfix2.py"]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen25_h128_evalfix2_xabs1_y01"
)

model = dict(
    head=dict(
        motion_plan_head=dict(
            planning_decoder=dict(
                mode_score_x_abs_end_weight=-1.0,
                mode_score_y_end_weight=0.1,
            ),
        )
    )
)

_base_ = ["./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_rescorefix_eval.py"]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_xabs4_y025_floor14_rescorefix_eval"
)

model = dict(
    head=dict(
        motion_plan_head=dict(
            planning_decoder=dict(
                mode_score_min_logit=-14.0,
                mode_score_x_abs_end_weight=-4.0,
                mode_score_y_end_weight=0.25,
            ),
        )
    )
)

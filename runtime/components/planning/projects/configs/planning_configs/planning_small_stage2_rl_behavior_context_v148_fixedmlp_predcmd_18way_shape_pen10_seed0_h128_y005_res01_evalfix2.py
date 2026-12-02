_base_ = ["./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_prior3_eval.py"]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2"
)

model = dict(
    head=dict(
        motion_plan_head=dict(
            planning_decoder=dict(
                mode_score_y_end_weight=0.05,
                mode_shape_scorer_path=(
                    "work_dirs/analysis/"
                    "mode_shape_scorer_v148_command_free_18way_pen10_seed0_h128.pt"
                ),
                mode_shape_scorer_weight=1.0,
                mode_shape_scorer_residual_weight=0.1,
                mode_shape_scorer_margin_threshold=None,
                mode_shape_scorer_ignore_cls=False,
                mode_shape_scorer_flatten_commands=True,
                command_logprob_weight=1.0,
            ),
        )
    )
)

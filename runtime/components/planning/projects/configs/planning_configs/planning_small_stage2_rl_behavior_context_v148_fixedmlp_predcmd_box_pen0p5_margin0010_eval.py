_base_ = ["./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_prior3_eval.py"]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_box_pen0p5_margin0010_eval"
)
load_from = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v121_cmdbest_l2first_predcmd_prior3_eval/"
    "iter_1200_predcmd_merged.pth"
)
resume_from = None

model = dict(
    head=dict(
        motion_plan_head=dict(
            planning_decoder=dict(
                type="HierarchicalPlanningDecoder",
                ego_fut_ts=6,
                ego_fut_mode=6,
                use_rescore=True,
                require_command_prob=True,
                mode_shape_scorer_path=(
                    "work_dirs/analysis/"
                    "mode_shape_scorer_l2first_actual_shapeonly_pen0p5_seed0.pt"
                ),
                mode_shape_scorer_weight=1.0,
                mode_shape_scorer_residual_weight=0.0,
                mode_shape_scorer_margin_threshold=0.01,
                mode_shape_scorer_ignore_cls=True,
            )
        )
    )
)

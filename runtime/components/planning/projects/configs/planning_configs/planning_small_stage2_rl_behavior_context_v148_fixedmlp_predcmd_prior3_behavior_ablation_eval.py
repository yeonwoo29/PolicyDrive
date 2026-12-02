_base_ = [
    "./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_prior3_eval.py"
]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_prior3_behavior_ablation_eval"
)

model = dict(
    head=dict(
        motion_plan_head=dict(
            rl_anchor_selector=dict(
                policy_context_scale=0.0,
            ),
        )
    )
)

_base_ = [
    "./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_prior3_eval.py"
]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_prior4_fixedmix_safe_eval"
)

model = dict(
    head=dict(
        motion_plan_head=dict(
            rl_anchor_selector=dict(
                prior_eval_weight=4.0,
                obstacle_topk=24,
                obstacle_logit_weight=0.060,
                gate_mode="fixed",
                max_anchor_mix=0.65,
                safety_gate=True,
                safety_gate_margin=0.0,
                safety_gate_temperature=0.08,
                safety_gate_min_mix=0.0,
            )
        )
    )
)

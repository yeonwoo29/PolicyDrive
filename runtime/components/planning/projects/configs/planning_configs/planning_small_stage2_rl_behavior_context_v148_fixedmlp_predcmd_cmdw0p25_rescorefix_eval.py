_base_ = ["./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_rescorefix_eval.py"]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_cmdw0p25_rescorefix_eval"
)

model = dict(
    head=dict(
        motion_plan_head=dict(
            planning_decoder=dict(command_logprob_weight=0.25),
        )
    )
)

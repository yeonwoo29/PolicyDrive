_base_ = ["./planning_small_stage2_rl_behavior_context_v121_cmdbest_l2first_predcmd_prior3_eval.py"]

work_dir = "work_dirs/planning_small_stage2_rl_behavior_context_v121_cmdbest_l2first_egostatuscmd_prior3_eval"

model = dict(
    head=dict(
        motion_plan_head=dict(
            rl_policy_context_command_source="ego_status_linear",
            rl_policy_context_command_linear_path="data/command/ego_status_logreg_unbalanced_cmd.npz",
            rl_policy_context_soft_command_test=False,
            rl_policy_context_command_temperature=1.0,
        ),
    ),
)

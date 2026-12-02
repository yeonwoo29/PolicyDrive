_base_ = ["./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_prior3_eval.py"]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_rescorefix_eval"
)
load_from = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v121_cmdbest_l2first_predcmd_prior3_eval/"
    "iter_1200_predcmd_merged.pth"
)
resume_from = None

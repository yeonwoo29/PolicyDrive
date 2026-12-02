_base_ = ["./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_prior4_safe_eval.py"]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_prior4_safe_rescore_cons_eval"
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
                rescore_score_thresh=0.25,
                rescore_dim_scale=1.25,
                rescore_num_motion_mode=3,
                rescore_offset=0.7,
            )
        )
    )
)

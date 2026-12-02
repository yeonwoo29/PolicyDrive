_base_ = [
    "./planning_small_stage2_rl_behavior_context_v121_cmdbest_l2first_predcmd_prior3_eval.py"
]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_prior3_eval"
)
load_from = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v121_cmdbest_l2first_predcmd_prior3_eval/"
    "iter_1200_predcmd_merged.pth"
)
resume_from = None

behavior_trainval_ann = (
    "data/infos/"
    "nuscenes_infos_trainval_behavior_clean_v30_jsonl_final_v19_strict_follow_lane_yield.pkl"
)
behavior_val_ann = (
    "data/infos/"
    "nuscenes_infos_val_behavior_clean_v30_jsonl_final_v19_strict_follow_lane_yield.pkl"
)

eval_config = dict(ann_file=behavior_val_ann)

data = dict(
    train=dict(ann_file=behavior_trainval_ann),
    val=dict(ann_file=behavior_val_ann, eval_config=eval_config),
    test=dict(ann_file=behavior_val_ann, eval_config=eval_config),
)

model = dict(
    head=dict(
        motion_plan_head=dict(
            rl_policy_context_use_pred_cmd_train=True,
            rl_policy_context_soft_command_test=False,
            rl_policy_context_require_pred_cmd=True,
            planning_decoder=dict(
                require_command_prob=True,
            ),
            policy_cmd_fixed_mlp_calib_enable=True,
            policy_cmd_fixed_mlp_calib_path=(
                "work_dirs/policy_calibrators/"
                "v148_cmd_mlp64_32_behaviorbest_seed7.npz"
            ),
            policy_cmd_fixed_mlp_calib_replace=True,
            policy_behavior_fixed_mlp_calib_enable=True,
            policy_behavior_fixed_mlp_calib_path=(
                "work_dirs/policy_calibrators/"
                "v148_behavior_mlp64_32_behaviorbest_seed8.npz"
            ),
            policy_behavior_fixed_mlp_calib_replace=True,
        )
    )
)

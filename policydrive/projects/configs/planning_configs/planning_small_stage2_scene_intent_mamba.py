_base_ = [
    "./planning_small_stage2_command_conditioned_policy_gnn_l2first_v148_fixedmlp_evalcalib_pen500_h256_eval.py"
]

work_dir = "work_dirs/planning_small_stage2_scene_intent_mamba_from_v148"
load_from = (
    "work_dirs/"
    "planning_small_stage2_command_conditioned_policy_gnn_l2first_v148_fixedmlp_eval/"
    "iter_1200_v148_policy_merged.pth"
)
resume_from = None
find_unused_parameters = True

model = dict(
    head=dict(
        motion_plan_head=dict(
            use_scene_intent_mamba=True,
            use_occlusion_cue=False,
            diff_operation_order=(
                "traj_pooler",
                "scene_intent_mamba",
                "ffn",
                "modulation",
                "diff_refine",
            ),
            scene_intent_mamba_layer=dict(
                type="SceneIntentMambaRefiner",
                embed_dims=256,
                policy_dims=256,
                num_train_timesteps=1000,
                d_state=16,
                d_conv=4,
                expand=2,
                num_layers=1,
                ffn_ratio=2,
                dropout=0.0,
                use_occlusion_cue=False,
            ),
        )
    )
)

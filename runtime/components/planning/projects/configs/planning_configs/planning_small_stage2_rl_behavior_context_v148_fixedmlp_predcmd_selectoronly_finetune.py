_base_ = [
    "./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_prior3_eval.py"
]

work_dir = (
    "work_dirs/"
    "planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_selectoronly_finetune"
)
resume_from = None
find_unused_parameters = True

runner = dict(type="IterBasedRunner", max_iters=600)
checkpoint_config = dict(interval=300)
data = dict(samples_per_gpu=1, workers_per_gpu=0)

model = dict(
    depth_branch=dict(loss_weight=0.0),
    head=dict(
        det_head=dict(
            loss_cls=dict(loss_weight=0.0),
            loss_reg=dict(
                loss_box=dict(loss_weight=0.0),
                loss_centerness=dict(loss_weight=0.0),
                loss_yawness=dict(loss_weight=0.0),
            ),
        ),
        map_head=dict(
            loss_cls=dict(loss_weight=0.0),
            loss_reg=dict(loss_line=dict(loss_weight=0.0)),
        ),
        motion_plan_head=dict(
            detach_rl_anchor_for_diffusion=True,
            rl_anchor_train_use_selected=True,
            rl_policy_context_command_loss_weight=0.0,
            rl_policy_context_behavior_loss_weight=0.0,
            behavior_loss_weight=0.0,
            motion_loss_cls=dict(loss_weight=0.0),
            motion_loss_reg=dict(loss_weight=0.0),
            plan_loss_cls=dict(loss_weight=0.0),
            plan_loss_reg=dict(loss_weight=0.0),
            plan_loss_status=dict(loss_weight=0.0),
            rl_anchor_selector=dict(
                loss_weight=0.20,
                reward_l2_weight=4.0,
                reward_anchor_l2_weight=0.0,
                reward_collision_weight=0.0,
                all_action_collision_weight=0.0,
                train_metric_action_collision_weight=0.0,
                use_fut_boxes_reward=False,
                direct_surrogate_loss_weight=0.0,
                diffusion_cls_metric_loss_weight=0.0,
            ),
        )
    )
)

optimizer = dict(
    _delete_=True,
    type="AdamW",
    lr=2.0e-6,
    weight_decay=0.001,
    paramwise_cfg=dict(
        custom_keys={
            "head.motion_plan_head.rl_anchor_selector": dict(
                lr_mult=35.0,
                decay_mult=1.0,
            ),
            "head.motion_plan_head": dict(lr_mult=0.0, decay_mult=0.0),
            "img_backbone": dict(lr_mult=0.0, decay_mult=0.0),
            "img_neck": dict(lr_mult=0.0, decay_mult=0.0),
            "depth_branch": dict(lr_mult=0.0, decay_mult=0.0),
            "head.det_head": dict(lr_mult=0.0, decay_mult=0.0),
            "head.map_head": dict(lr_mult=0.0, decay_mult=0.0),
        }
    ),
)

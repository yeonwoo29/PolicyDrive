version = 'trainval'
length = dict(trainval=28130, mini=323)
plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'
dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = 'work_dirs/planning_small_stage2_rl_behavior_context_v121_cmdbest_l2first_predcmd_prior3_eval'
total_batch_size = 48
num_gpus = 8
batch_size = 6
num_iters_per_epoch = 586
num_epochs = 10
checkpoint_epoch_interval = 10
checkpoint_config = dict(interval=300)
log_config = dict(
    interval=51,
    hooks=[
        dict(type='TextLoggerHook', by_epoch=False),
        dict(type='TensorboardLoggerHook')
    ])
load_from = 'work_dirs/planning_small_stage2_rl_behavior_context_v121_cmdbest_safe_tune/iter_900.pth'
resume_from = None
workflow = [('train', 1)]
fp16 = dict(loss_scale=32.0)
input_shape = (704, 256)
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
map_class_names = ['ped_crossing', 'divider', 'boundary']
num_classes = 10
num_map_classes = 3
roi_size = (30, 60)
num_sample = 20
fut_ts = 12
fut_mode = 6
ego_fut_ts = 6
ego_fut_mode = 6
queue_length = 4
embed_dims = 256
num_groups = 8
num_decoder = 6
num_single_frame_decoder = 1
num_single_frame_decoder_map = 1
use_deformable_func = True
strides = [4, 8, 16, 32]
num_levels = 4
num_depth_layers = 3
drop_out = 0.1
temporal = True
temporal_map = True
decouple_attn = True
decouple_attn_map = False
decouple_attn_motion = True
with_quality_estimation = True
task_config = dict(with_det=True, with_map=True, with_motion_plan=True)
model = dict(
    type='PlanningModel',
    use_grid_mask=True,
    use_deformable_func=True,
    img_backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        frozen_stages=-1,
        norm_eval=False,
        style='pytorch',
        with_cp=True,
        out_indices=(0, 1, 2, 3),
        norm_cfg=dict(type='BN', requires_grad=True),
        pretrained='ckpts/resnet50-19c8e357.pth'),
    img_neck=dict(
        type='FPN',
        num_outs=4,
        start_level=0,
        out_channels=256,
        add_extra_convs='on_output',
        relu_before_extra_convs=True,
        in_channels=[256, 512, 1024, 2048]),
    depth_branch=dict(
        type='DenseDepthNet',
        embed_dims=256,
        num_depth_layers=3,
        loss_weight=0.2),
    head=dict(
        type='PlanningHead',
        task_config=dict(with_det=True, with_map=True, with_motion_plan=True),
        det_head=dict(
            type='Sparse4DHead',
            cls_threshold_to_reg=0.05,
            decouple_attn=True,
            instance_bank=dict(
                type='InstanceBank',
                num_anchor=900,
                embed_dims=256,
                anchor='data/kmeans/kmeans_det_900.npy',
                anchor_handler=dict(type='SparseBox3DKeyPointsGenerator'),
                num_temp_instances=600,
                confidence_decay=0.6,
                feat_grad=False),
            anchor_encoder=dict(
                type='SparseBox3DEncoder',
                vel_dims=3,
                embed_dims=[128, 32, 32, 64],
                mode='cat',
                output_fc=False,
                in_loops=1,
                out_loops=4),
            num_single_frame_decoder=1,
            operation_order=[
                'deformable', 'ffn', 'norm', 'refine', 'temp_gnn', 'gnn',
                'norm', 'deformable', 'ffn', 'norm', 'refine', 'temp_gnn',
                'gnn', 'norm', 'deformable', 'ffn', 'norm', 'refine',
                'temp_gnn', 'gnn', 'norm', 'deformable', 'ffn', 'norm',
                'refine', 'temp_gnn', 'gnn', 'norm', 'deformable', 'ffn',
                'norm', 'refine', 'temp_gnn', 'gnn', 'norm', 'deformable',
                'ffn', 'norm', 'refine'
            ],
            temp_graph_model=dict(
                type='MultiheadFlashAttention',
                embed_dims=512,
                num_heads=8,
                batch_first=True,
                dropout=0.1),
            graph_model=dict(
                type='MultiheadFlashAttention',
                embed_dims=512,
                num_heads=8,
                batch_first=True,
                dropout=0.1),
            norm_layer=dict(type='LN', normalized_shape=256),
            ffn=dict(
                type='AsymmetricFFN',
                in_channels=512,
                pre_norm=dict(type='LN'),
                embed_dims=256,
                feedforward_channels=1024,
                num_fcs=2,
                ffn_drop=0.1,
                act_cfg=dict(type='ReLU', inplace=True)),
            deformable_model=dict(
                type='DeformableFeatureAggregation',
                embed_dims=256,
                num_groups=8,
                num_levels=4,
                num_cams=6,
                attn_drop=0.15,
                use_deformable_func=True,
                use_camera_embed=True,
                residual_mode='cat',
                kps_generator=dict(
                    type='SparseBox3DKeyPointsGenerator',
                    num_learnable_pts=6,
                    fix_scale=[[0, 0, 0], [0.45, 0, 0], [-0.45, 0, 0],
                               [0, 0.45, 0], [0, -0.45, 0], [0, 0, 0.45],
                               [0, 0, -0.45]])),
            refine_layer=dict(
                type='SparseBox3DRefinementModule',
                embed_dims=256,
                num_cls=10,
                refine_yaw=True,
                with_quality_estimation=True),
            sampler=dict(
                type='SparseBox3DTarget',
                num_dn_groups=0,
                num_temp_dn_groups=0,
                dn_noise_scale=[
                    2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5
                ],
                max_dn_gt=32,
                add_neg_dn=True,
                cls_weight=2.0,
                box_weight=0.25,
                reg_weights=[2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
                cls_wise_reg_weights=dict(
                    {9: [2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]})),
            loss_cls=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=2.0),
            loss_reg=dict(
                type='SparseBox3DLoss',
                loss_box=dict(type='L1Loss', loss_weight=0.25),
                loss_centerness=dict(
                    type='CrossEntropyLoss', use_sigmoid=True),
                loss_yawness=dict(type='GaussianFocalLoss'),
                cls_allow_reverse=[5]),
            decoder=dict(type='SparseBox3DDecoder'),
            reg_weights=[2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        map_head=dict(
            type='Sparse4DHead',
            cls_threshold_to_reg=0.05,
            decouple_attn=False,
            instance_bank=dict(
                type='InstanceBank',
                num_anchor=100,
                embed_dims=256,
                anchor='data/kmeans/kmeans_map_100.npy',
                anchor_handler=dict(type='SparsePoint3DKeyPointsGenerator'),
                num_temp_instances=33,
                confidence_decay=0.6,
                feat_grad=True),
            anchor_encoder=dict(
                type='SparsePoint3DEncoder', embed_dims=256, num_sample=20),
            num_single_frame_decoder=1,
            operation_order=[
                'gnn', 'norm', 'deformable', 'ffn', 'norm', 'refine',
                'temp_gnn', 'gnn', 'norm', 'deformable', 'ffn', 'norm',
                'refine', 'temp_gnn', 'gnn', 'norm', 'deformable', 'ffn',
                'norm', 'refine', 'temp_gnn', 'gnn', 'norm', 'deformable',
                'ffn', 'norm', 'refine', 'temp_gnn', 'gnn', 'norm',
                'deformable', 'ffn', 'norm', 'refine', 'temp_gnn', 'gnn',
                'norm', 'deformable', 'ffn', 'norm', 'refine'
            ],
            temp_graph_model=dict(
                type='MultiheadFlashAttention',
                embed_dims=256,
                num_heads=8,
                batch_first=True,
                dropout=0.1),
            graph_model=dict(
                type='MultiheadFlashAttention',
                embed_dims=256,
                num_heads=8,
                batch_first=True,
                dropout=0.1),
            norm_layer=dict(type='LN', normalized_shape=256),
            ffn=dict(
                type='AsymmetricFFN',
                in_channels=512,
                pre_norm=dict(type='LN'),
                embed_dims=256,
                feedforward_channels=1024,
                num_fcs=2,
                ffn_drop=0.1,
                act_cfg=dict(type='ReLU', inplace=True)),
            deformable_model=dict(
                type='DeformableFeatureAggregation',
                embed_dims=256,
                num_groups=8,
                num_levels=4,
                num_cams=6,
                attn_drop=0.15,
                use_deformable_func=True,
                use_camera_embed=True,
                residual_mode='cat',
                kps_generator=dict(
                    type='SparsePoint3DKeyPointsGenerator',
                    embed_dims=256,
                    num_sample=20,
                    num_learnable_pts=3,
                    fix_height=(0, 0.5, -0.5, 1, -1),
                    ground_height=-1.84023)),
            refine_layer=dict(
                type='SparsePoint3DRefinementModule',
                embed_dims=256,
                num_sample=20,
                num_cls=3),
            sampler=dict(
                type='SparsePoint3DTarget',
                assigner=dict(
                    type='HungarianLinesAssigner',
                    cost=dict(
                        type='MapQueriesCost',
                        cls_cost=dict(type='FocalLossCost', weight=1.0),
                        reg_cost=dict(
                            type='LinesL1Cost',
                            weight=10.0,
                            beta=0.01,
                            permute=True))),
                num_cls=3,
                num_sample=20,
                roi_size=(30, 60)),
            loss_cls=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=1.0),
            loss_reg=dict(
                type='SparseLineLoss',
                loss_line=dict(
                    type='LinesL1Loss', loss_weight=10.0, beta=0.01),
                num_sample=20,
                roi_size=(30, 60)),
            decoder=dict(type='SparsePoint3DDecoder'),
            reg_weights=[
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0
            ],
            gt_cls_key='gt_map_labels',
            gt_reg_key='gt_map_pts',
            gt_id_key='map_instance_id',
            with_instance_id=False,
            task_prefix='map'),
        motion_plan_head=dict(
            type='V13MotionPlanningHead',
            fut_ts=12,
            fut_mode=6,
            ego_fut_ts=6,
            ego_fut_mode=6,
            if_init_timemlp=False,
            motion_anchor='data/kmeans/kmeans_motion_6.npy',
            plan_anchor='data/kmeans/kmeans_plan_6.npy',
            embed_dims=256,
            decouple_attn=True,
            instance_queue=dict(
                type='InstanceQueue',
                embed_dims=256,
                queue_length=4,
                tracking_threshold=0.2,
                feature_map_scale=(8.0, 22.0)),
            interact_operation_order=[
                'temp_gnn', 'gnn', 'norm', 'cross_gnn', 'norm', 'ffn', 'norm',
                'temp_gnn', 'gnn', 'norm', 'cross_gnn', 'norm', 'ffn', 'norm',
                'temp_gnn', 'gnn', 'norm', 'cross_gnn', 'norm', 'ffn', 'norm',
                'refine'
            ],
            diff_operation_order=[
                'traj_pooler', 'self_attn', 'norm', 'agent_cross_gnn', 'norm',
                'anchor_cross_gnn', 'norm', 'ffn', 'norm', 'modulation',
                'diff_refine', 'traj_pooler', 'self_attn', 'norm',
                'agent_cross_gnn', 'norm', 'anchor_cross_gnn', 'norm', 'ffn',
                'norm', 'modulation', 'diff_refine'
            ],
            temp_graph_model=dict(
                type='MultiheadAttention',
                embed_dims=512,
                num_heads=8,
                batch_first=True,
                dropout=0.1),
            graph_model=dict(
                type='MultiheadFlashAttention',
                embed_dims=512,
                num_heads=8,
                batch_first=True,
                dropout=0.1),
            cross_graph_model=dict(
                type='MultiheadFlashAttention',
                embed_dims=256,
                num_heads=8,
                batch_first=True,
                dropout=0.1),
            self_attn_model=dict(
                type='MultiheadFlashAttention',
                embed_dims=256,
                num_heads=8,
                batch_first=True,
                dropout=0.1),
            norm_layer=dict(type='LN', normalized_shape=256),
            ffn=dict(
                type='AsymmetricFFN',
                in_channels=256,
                pre_norm=dict(type='LN'),
                embed_dims=256,
                feedforward_channels=512,
                num_fcs=2,
                ffn_drop=0.1,
                act_cfg=dict(type='ReLU', inplace=True)),
            refine_layer=dict(
                type='V11MotionPlanningRefinementModule',
                embed_dims=256,
                fut_ts=12,
                fut_mode=6,
                ego_fut_ts=6,
                ego_fut_mode=6),
            diff_refine_layer=dict(
                type='V4DiffMotionPlanningRefinementModule',
                embed_dims=256,
                fut_ts=12,
                fut_mode=6,
                ego_fut_ts=6,
                ego_fut_mode=6,
                if_zeroinit_reg=False),
            modulation_layer=dict(
                type='V1ModulationLayer',
                embed_dims=256,
                if_global_cond=False,
                if_zeroinit_scale=False),
            traj_pooler_layer=dict(
                type='V1TrajPooler', embed_dims=256, ego_fut_ts=6),
            motion_sampler=dict(type='MotionTarget'),
            motion_loss_cls=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=0.2),
            motion_loss_reg=dict(type='L1Loss', loss_weight=0.2),
            planning_sampler=dict(
                type='V1PlanningTarget', ego_fut_ts=6, ego_fut_mode=6),
            plan_loss_cls=dict(
                type='FocalLoss',
                use_sigmoid=True,
                gamma=2.0,
                alpha=0.25,
                loss_weight=0.35),
            plan_loss_reg=dict(type='L1Loss', loss_weight=2.0),
            plan_loss_status=dict(type='L1Loss', loss_weight=1.0),
            motion_decoder=dict(type='SparseBox3DMotionDecoder'),
            planning_decoder=dict(
                type='HierarchicalPlanningDecoder',
                ego_fut_ts=6,
                ego_fut_mode=6,
                use_rescore=True),
            num_det=50,
            num_map=10,
            detach_rl_anchor_for_diffusion=True,
            rl_anchor_train_use_selected=True,
            use_plan_anchor_fulltraj_query=False,
            rl_anchor_cls_bias_weight=0.0,
            rl_anchor_cls_obstacle_bias_weight=0.0,
            rl_policy_context_enable=True,
            rl_policy_context_hidden_dims=64,
            rl_policy_context_num_behavior=7,
            rl_policy_context_command_loss_weight=0.0,
            rl_policy_context_behavior_loss_weight=0.0,
            rl_policy_context_use_pred_cmd_train=False,
            rl_policy_context_soft_command_test=False,
            rl_policy_context_command_temperature=1.0,
            behavior_policy_enable=True,
            behavior_num_classes=7,
            behavior_hidden_dims=256,
            behavior_loss_weight=0.2,
            behavior_loss_class_weight=[0.6, 2.8, 1.1, 2.0, 1.85, 2.85, 3.1],
            behavior_ignore_index=-1,
            behavior_detach_context=True,
            behavior_use_ego_status=True,
            rl_anchor_selector=dict(
                type='SequentialAnchorSelector',
                candidate_anchor='data/kmeans/kmeans_plan_by_cmd_50.npy',
                embed_dims=256,
                hidden_dims=256,
                ego_status_dim=10,
                num_select=6,
                selection_mode='q_value',
                selected_state_mode='gru',
                score_fusion='add',
                prior_weight=7.0,
                prior_eval_weight=3.0,
                prior_topk=0,
                prior_train_drop_prob=0.0,
                epsilon=0.01,
                sample_train=True,
                reward_mode='absolute',
                gamma=1.0,
                use_target_value=True,
                target_update_momentum=0.997,
                reward_l2_weight=1.75,
                reward_anchor_l2_weight=0.02,
                reward_collision_weight=180.0,
                reward_drift_weight=0.0,
                collision_margin=0.0,
                collision_temperature=0.25,
                collision_box_proxy=True,
                collision_hard_reward=True,
                use_fut_boxes_reward=True,
                metric_time_weight=True,
                direct_surrogate_loss_weight=0.0,
                obstacle_topk=16,
                obstacle_logit_weight=0.045,
                obstacle_margin=0.7,
                obstacle_temperature=1.0,
                use_candidate_obstacle_features=True,
                candidate_obstacle_feature_dim=12,
                use_candidate_map_features=False,
                use_candidate_geometry_features=False,
                use_selected_relation_features=False,
                entropy_weight=0.0005,
                value_weight=1.0,
                policy_weight=0.0,
                td_weight=0.0,
                all_action_target_mode='candidate',
                all_action_value_weight=0.12,
                all_action_collision_weight=5.0,
                metric_bc_weight=0.0,
                metric_action_topk=2,
                metric_rank_loss_weight=0.0,
                metric_rank_temperature=0.25,
                train_metric_action_prob=0.0,
                train_metric_action_prob_end=0.0,
                train_metric_action_prob_warmup_steps=0,
                train_metric_action_prob_decay_steps=1,
                train_metric_action_collision_weight=12.0,
                anchor_step_weight=0.0,
                diffusion_cls_metric_loss_weight=0.0,
                diffusion_cls_metric_temperature=0.25,
                loss_weight=0.2,
                gate_mode='none',
                max_anchor_mix=1.0,
                keep_base_modes=0,
                early_anchor_lock_steps=0,
                safety_gate=False,
                use_policy_context=True,
                policy_context_scale=0.08,
                policy_context_zero_init=True,
                command_context_dim=0,
                behavior_context_dim=7))))
dataset_type = 'NuScenes3DDataset'
data_root = 'data/nuscenes/'
anno_root = 'data/infos/'
file_client_args = dict(backend='disk')
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=dict(backend='disk')),
    dict(type='ResizeCropFlipImage'),
    dict(type='MultiScaleDepthMapGenerator', downsample=[4, 8, 16]),
    dict(type='BBoxRotation'),
    dict(type='PhotoMetricDistortionMultiViewImage'),
    dict(
        type='NormalizeMultiviewImage',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(
        type='CircleObjectRangeFilter',
        class_dist_thred=[55, 55, 55, 55, 55, 55, 55, 55, 55, 55]),
    dict(
        type='InstanceNameFilter',
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ]),
    dict(
        type='VectorizeMap',
        roi_size=(30, 60),
        simplify=False,
        normalize=False,
        sample_num=20,
        permute=True),
    dict(type='NuScenesSparse4DAdaptor'),
    dict(
        type='Collect',
        keys=[
            'img', 'timestamp', 'projection_mat', 'image_wh', 'gt_depth',
            'focal', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_map_labels',
            'gt_map_pts', 'gt_agent_fut_trajs', 'gt_agent_fut_masks',
            'gt_ego_fut_trajs', 'gt_ego_fut_masks', 'gt_ego_fut_cmd',
            'gt_ego_behavior', 'gt_ego_behavior_valid',
            'gt_ego_behavior_confidence', 'gt_ego_behavior_speed',
            'gt_ego_behavior_speed_valid', 'gt_ego_behavior_cause',
            'gt_ego_behavior_cause_valid', 'ego_status'
        ],
        meta_keys=['token', 'T_global', 'T_global_inv', 'timestamp', 'instance_id'])
]
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='ResizeCropFlipImage'),
    dict(
        type='NormalizeMultiviewImage',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(type='NuScenesSparse4DAdaptor'),
    dict(
        type='Collect',
        keys=[
            'img', 'timestamp', 'projection_mat', 'image_wh', 'ego_status',
            'gt_ego_fut_trajs', 'gt_ego_fut_masks', 'gt_ego_fut_cmd',
            'gt_ego_behavior', 'gt_ego_behavior_valid',
            'gt_ego_behavior_confidence', 'gt_ego_behavior_speed',
            'gt_ego_behavior_speed_valid', 'gt_ego_behavior_cause',
            'gt_ego_behavior_cause_valid'
        ],
        meta_keys=['token', 'T_global', 'T_global_inv', 'timestamp'])
]
eval_pipeline = [
    dict(
        type='CircleObjectRangeFilter',
        class_dist_thred=[55, 55, 55, 55, 55, 55, 55, 55, 55, 55]),
    dict(
        type='InstanceNameFilter',
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ]),
    dict(
        type='VectorizeMap', roi_size=(30, 60), simplify=True,
        normalize=False),
    dict(
        type='Collect',
        keys=[
            'vectors', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_agent_fut_trajs',
            'gt_agent_fut_masks', 'gt_ego_fut_trajs', 'gt_ego_fut_masks',
            'gt_ego_fut_cmd', 'gt_ego_behavior', 'gt_ego_behavior_valid',
            'gt_ego_behavior_confidence', 'gt_ego_behavior_speed',
            'gt_ego_behavior_speed_valid', 'gt_ego_behavior_cause',
            'gt_ego_behavior_cause_valid', 'fut_boxes'
        ],
        meta_keys=['token', 'timestamp'])
]
input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)
data_basic_config = dict(
    type='NuScenes3DDataset',
    data_root='data/nuscenes/',
    classes=[
        'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
        'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ],
    map_classes=['ped_crossing', 'divider', 'boundary'],
    modality=dict(
        use_lidar=False,
        use_camera=True,
        use_radar=False,
        use_map=False,
        use_external=False),
    version='v1.0-trainval')
eval_config = dict(
    type='NuScenes3DDataset',
    data_root='data/nuscenes/',
    classes=[
        'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
        'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ],
    map_classes=['ped_crossing', 'divider', 'boundary'],
    modality=dict(
        use_lidar=False,
        use_camera=True,
        use_radar=False,
        use_map=False,
        use_external=False),
    version='v1.0-trainval',
    ann_file=
    'data/infos/nuscenes_infos_val_behavior_clean_v30_jsonl_final_v19_strict_follow_lane_yield.pkl',
    pipeline=[
        dict(
            type='CircleObjectRangeFilter',
            class_dist_thred=[55, 55, 55, 55, 55, 55, 55, 55, 55, 55]),
        dict(
            type='InstanceNameFilter',
            classes=[
                'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                'traffic_cone'
            ]),
        dict(
            type='VectorizeMap',
            roi_size=(30, 60),
            simplify=True,
            normalize=False),
        dict(
            type='Collect',
            keys=[
                'vectors', 'gt_bboxes_3d', 'gt_labels_3d',
                'gt_agent_fut_trajs', 'gt_agent_fut_masks', 'gt_ego_fut_trajs',
                'gt_ego_fut_masks', 'gt_ego_fut_cmd', 'gt_ego_behavior',
                'gt_ego_behavior_valid', 'gt_ego_behavior_confidence',
                'gt_ego_behavior_speed', 'gt_ego_behavior_speed_valid',
                'gt_ego_behavior_cause', 'gt_ego_behavior_cause_valid',
                'fut_boxes'
            ],
            meta_keys=['token', 'timestamp'])
    ],
    test_mode=True)
data_aug_conf = dict(
    resize_lim=(0.4, 0.47),
    final_dim=(256, 704),
    bot_pct_lim=(0.0, 0.0),
    rot_lim=(-5.4, 5.4),
    H=900,
    W=1600,
    rand_flip=True,
    rot3d_range=[0, 0])
data = dict(
    samples_per_gpu=8,
    workers_per_gpu=4,
    train=dict(
        type='NuScenes3DDataset',
        data_root='data/nuscenes/',
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        map_classes=['ped_crossing', 'divider', 'boundary'],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        version='v1.0-trainval',
        ann_file=
        'data/infos/nuscenes_infos_trainval_behavior_clean_v30_jsonl_final_v19_strict_follow_lane_yield.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(
                type='LoadPointsFromFile',
                coord_type='LIDAR',
                load_dim=5,
                use_dim=5,
                file_client_args=dict(backend='disk')),
            dict(type='ResizeCropFlipImage'),
            dict(type='MultiScaleDepthMapGenerator', downsample=[4, 8, 16]),
            dict(type='BBoxRotation'),
            dict(type='PhotoMetricDistortionMultiViewImage'),
            dict(
                type='NormalizeMultiviewImage',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(
                type='CircleObjectRangeFilter',
                class_dist_thred=[55, 55, 55, 55, 55, 55, 55, 55, 55, 55]),
            dict(
                type='InstanceNameFilter',
                classes=[
                    'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                    'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                    'traffic_cone'
                ]),
            dict(
                type='VectorizeMap',
                roi_size=(30, 60),
                simplify=False,
                normalize=False,
                sample_num=20,
                permute=True),
            dict(type='NuScenesSparse4DAdaptor'),
            dict(
                type='Collect',
                keys=[
                    'img', 'timestamp', 'projection_mat', 'image_wh',
                    'gt_depth', 'focal', 'gt_bboxes_3d', 'gt_labels_3d',
                    'gt_map_labels', 'gt_map_pts', 'gt_agent_fut_trajs',
                    'gt_agent_fut_masks', 'gt_ego_fut_trajs',
                    'gt_ego_fut_masks', 'gt_ego_fut_cmd', 'gt_ego_behavior',
                    'gt_ego_behavior_valid', 'gt_ego_behavior_confidence',
                    'gt_ego_behavior_speed', 'gt_ego_behavior_speed_valid',
                    'gt_ego_behavior_cause', 'gt_ego_behavior_cause_valid',
                    'ego_status'
                ],
                meta_keys=[
                    'token', 'T_global', 'T_global_inv', 'timestamp', 'instance_id'
                ])
        ],
        test_mode=False,
        data_aug_conf=dict(
            resize_lim=(0.4, 0.47),
            final_dim=(256, 704),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(0.0, 0.0),
            H=900,
            W=1600,
            rand_flip=False,
            rot3d_range=(0.0, 0.0)),
        with_seq_flag=True,
        sequences_split_num=2,
        keep_consistent_seq_aug=True),
    val=dict(
        type='NuScenes3DDataset',
        data_root='data/nuscenes/',
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        map_classes=['ped_crossing', 'divider', 'boundary'],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        version='v1.0-trainval',
        ann_file=
        'data/infos/nuscenes_infos_val_behavior_clean_v30_jsonl_final_v19_strict_follow_lane_yield.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(type='ResizeCropFlipImage'),
            dict(
                type='NormalizeMultiviewImage',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(type='NuScenesSparse4DAdaptor'),
            dict(
                type='Collect',
                keys=[
                    'img', 'timestamp', 'projection_mat', 'image_wh',
                    'ego_status', 'gt_ego_fut_trajs', 'gt_ego_fut_masks',
                    'gt_ego_fut_cmd', 'gt_ego_behavior',
                    'gt_ego_behavior_valid', 'gt_ego_behavior_confidence',
                    'gt_ego_behavior_speed', 'gt_ego_behavior_speed_valid',
                    'gt_ego_behavior_cause', 'gt_ego_behavior_cause_valid'
                ],
                meta_keys=['token', 'T_global', 'T_global_inv', 'timestamp'])
        ],
        data_aug_conf=dict(
            resize_lim=(0.4, 0.47),
            final_dim=(256, 704),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(0.0, 0.0),
            H=900,
            W=1600,
            rand_flip=False,
            rot3d_range=(0.0, 0.0)),
        test_mode=True,
        eval_config=dict(
            type='NuScenes3DDataset',
            data_root='data/nuscenes/',
            classes=[
                'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                'traffic_cone'
            ],
            map_classes=['ped_crossing', 'divider', 'boundary'],
            modality=dict(
                use_lidar=False,
                use_camera=True,
                use_radar=False,
                use_map=False,
                use_external=False),
            version='v1.0-trainval',
            ann_file=
            'data/infos/nuscenes_infos_val_behavior_clean_v30_jsonl_final_v19_strict_follow_lane_yield.pkl',
            pipeline=[
                dict(
                    type='CircleObjectRangeFilter',
                    class_dist_thred=[55, 55, 55, 55, 55, 55, 55, 55, 55, 55]),
                dict(
                    type='InstanceNameFilter',
                    classes=[
                        'car', 'truck', 'construction_vehicle', 'bus',
                        'trailer', 'barrier', 'motorcycle', 'bicycle',
                        'pedestrian', 'traffic_cone'
                    ]),
                dict(
                    type='VectorizeMap',
                    roi_size=(30, 60),
                    simplify=True,
                    normalize=False),
                dict(
                    type='Collect',
                    keys=[
                        'vectors', 'gt_bboxes_3d', 'gt_labels_3d',
                        'gt_agent_fut_trajs', 'gt_agent_fut_masks',
                        'gt_ego_fut_trajs', 'gt_ego_fut_masks',
                        'gt_ego_fut_cmd', 'gt_ego_behavior',
                        'gt_ego_behavior_valid', 'gt_ego_behavior_confidence',
                        'gt_ego_behavior_speed', 'gt_ego_behavior_speed_valid',
                        'gt_ego_behavior_cause', 'gt_ego_behavior_cause_valid',
                        'fut_boxes'
                    ],
                    meta_keys=['token', 'timestamp'])
            ],
            test_mode=True)),
    test=dict(
        type='NuScenes3DDataset',
        data_root='data/nuscenes/',
        classes=[
            'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
            'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
        ],
        map_classes=['ped_crossing', 'divider', 'boundary'],
        modality=dict(
            use_lidar=False,
            use_camera=True,
            use_radar=False,
            use_map=False,
            use_external=False),
        version='v1.0-trainval',
        ann_file=
        'data/infos/nuscenes_infos_val_behavior_clean_v30_jsonl_final_v19_strict_follow_lane_yield.pkl',
        pipeline=[
            dict(type='LoadMultiViewImageFromFiles', to_float32=True),
            dict(type='ResizeCropFlipImage'),
            dict(
                type='NormalizeMultiviewImage',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(type='NuScenesSparse4DAdaptor'),
            dict(
                type='Collect',
                keys=[
                    'img', 'timestamp', 'projection_mat', 'image_wh',
                    'ego_status', 'gt_ego_fut_trajs', 'gt_ego_fut_masks',
                    'gt_ego_fut_cmd', 'gt_ego_behavior',
                    'gt_ego_behavior_valid', 'gt_ego_behavior_confidence',
                    'gt_ego_behavior_speed', 'gt_ego_behavior_speed_valid',
                    'gt_ego_behavior_cause', 'gt_ego_behavior_cause_valid'
                ],
                meta_keys=['token', 'T_global', 'T_global_inv', 'timestamp'])
        ],
        data_aug_conf=dict(
            resize_lim=(0.4, 0.47),
            final_dim=(256, 704),
            bot_pct_lim=(0.0, 0.0),
            rot_lim=(0.0, 0.0),
            H=900,
            W=1600,
            rand_flip=False,
            rot3d_range=(0.0, 0.0)),
        test_mode=True,
        eval_config=dict(
            type='NuScenes3DDataset',
            data_root='data/nuscenes/',
            classes=[
                'car', 'truck', 'construction_vehicle', 'bus', 'trailer',
                'barrier', 'motorcycle', 'bicycle', 'pedestrian',
                'traffic_cone'
            ],
            map_classes=['ped_crossing', 'divider', 'boundary'],
            modality=dict(
                use_lidar=False,
                use_camera=True,
                use_radar=False,
                use_map=False,
                use_external=False),
            version='v1.0-trainval',
            ann_file=
            'data/infos/nuscenes_infos_val_behavior_clean_v30_jsonl_final_v19_strict_follow_lane_yield.pkl',
            pipeline=[
                dict(
                    type='CircleObjectRangeFilter',
                    class_dist_thred=[55, 55, 55, 55, 55, 55, 55, 55, 55, 55]),
                dict(
                    type='InstanceNameFilter',
                    classes=[
                        'car', 'truck', 'construction_vehicle', 'bus',
                        'trailer', 'barrier', 'motorcycle', 'bicycle',
                        'pedestrian', 'traffic_cone'
                    ]),
                dict(
                    type='VectorizeMap',
                    roi_size=(30, 60),
                    simplify=True,
                    normalize=False),
                dict(
                    type='Collect',
                    keys=[
                        'vectors', 'gt_bboxes_3d', 'gt_labels_3d',
                        'gt_agent_fut_trajs', 'gt_agent_fut_masks',
                        'gt_ego_fut_trajs', 'gt_ego_fut_masks',
                        'gt_ego_fut_cmd', 'gt_ego_behavior',
                        'gt_ego_behavior_valid', 'gt_ego_behavior_confidence',
                        'gt_ego_behavior_speed', 'gt_ego_behavior_speed_valid',
                        'gt_ego_behavior_cause', 'gt_ego_behavior_cause_valid',
                        'fut_boxes'
                    ],
                    meta_keys=['token', 'timestamp'])
            ],
            test_mode=True)))
optimizer = dict(
    type='AdamW',
    lr=3e-06,
    weight_decay=0.001,
    paramwise_cfg=dict(
        custom_keys=dict({
            'head.motion_plan_head.rl_anchor_selector.policy_context_proj':
            dict(lr_mult=20.0, decay_mult=1.0),
            'head.motion_plan_head.rl_anchor_selector':
            dict(lr_mult=8.0, decay_mult=1.0),
            'head.motion_plan_head.behavior_context_encoder':
            dict(lr_mult=10.0, decay_mult=1.0),
            'head.motion_plan_head.policy_behavior_head':
            dict(lr_mult=8.0, decay_mult=1.0),
            'head.motion_plan_head':
            dict(lr_mult=1.0, decay_mult=1.0),
            'img_backbone':
            dict(lr_mult=0.0, decay_mult=0.0),
            'img_neck':
            dict(lr_mult=0.0, decay_mult=0.0),
            'depth_branch':
            dict(lr_mult=0.0, decay_mult=0.0),
            'head.det_head':
            dict(lr_mult=0.0, decay_mult=0.0),
            'head.map_head':
            dict(lr_mult=0.0, decay_mult=0.0)
        })))
optimizer_config = dict(grad_clip=dict(max_norm=25, norm_type=2))
lr_config = dict(
    policy='CosineAnnealing',
    warmup='linear',
    warmup_iters=150,
    warmup_ratio=0.15,
    min_lr_ratio=0.05)
runner = dict(type='IterBasedRunner', max_iters=1500)
eval_mode = dict(
    with_det=False,
    with_tracking=False,
    with_map=False,
    with_motion=False,
    with_planning=True,
    tracking_threshold=0.2,
    motion_threshhold=0.2)
evaluation = dict(
    interval=1000000,
    eval_mode=dict(
        with_det=False,
        with_tracking=False,
        with_map=False,
        with_motion=False,
        with_planning=True,
        tracking_threshold=0.2,
        motion_threshhold=0.2))
behavior_trainval_ann = 'data/infos/nuscenes_infos_trainval_behavior_clean_v30_jsonl_final_v19_strict_follow_lane_yield.pkl'
behavior_val_ann = 'data/infos/nuscenes_infos_val_behavior_clean_v30_jsonl_final_v19_strict_follow_lane_yield.pkl'
gpu_ids = range(0, 1)

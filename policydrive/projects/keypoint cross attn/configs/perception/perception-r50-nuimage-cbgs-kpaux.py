# Copyright (c) Phigent Robotics. All rights reserved.

_base_ = ['./perception-r50-nuimage-cbgs.py']

point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
data_config = {
    'cams': [
        'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
        'CAM_BACK', 'CAM_BACK_RIGHT'
    ],
    'Ncams': 6,
    'input_size': (256, 704),
    'src_size': (900, 1600),
    'resize': (-0.5, 0.25),
    'rot': (-0, 0),
    'flip': True,
    'crop_h': (0.0, 0.0),
    'resize_test': 0.00,
}
bda_aug_conf = dict(
    rot_lim=(-22.5, 22.5),
    scale_lim=(0.95, 1.05),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5,
)
file_client_args = dict(backend='disk')
aux_cache_root = 'data/nuscenes/perception_2ddet_clip_aux'

model = dict(
    type='PerceptionKeypointAux',
    img_view_transformer=dict(
        type='RCSampleKeypointAux',
        aux_token_dim=127,
        aux_embed_dim=256,
        aux_token_hidden_dim=256,
        aux_num_heads=8,
        aux_heatmap_channels=64,
        aux_max_detections=20,
        depth_residual_scale=0.05,
        fg_residual_scale=0.20,
        context_residual_scale=0.10,
        temporal_token_start=54,
        velocity_guard_min=0.25,
        velocity_guard_motion_scale=0.50,
    ),
)

train_pipeline = [
    dict(
        type='PrepareImageInputsPerceptionAux',
        is_train=True,
        data_config=data_config,
        load_point_label=True,
        sequential=True,
        aux_cache_root=aux_cache_root,
        aux_max_detections=20,
        aux_score_thresh=0.20,
        aux_heatmap_downsample=8,
    ),
    dict(
        type='LoadAnnotationsBEVDepthAux',
        bda_aug_conf=bda_aug_conf,
        classes=class_names,
    ),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(
        type='Collect3D',
        keys=['img_inputs', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_fg', 'gt_depth'],
    ),
]

test_pipeline = [
    dict(
        type='PrepareImageInputsPerceptionAux',
        data_config=data_config,
        sequential=True,
        load_point_label=False,
        aux_cache_root=aux_cache_root,
        aux_max_detections=20,
        aux_score_thresh=0.20,
        aux_heatmap_downsample=8,
    ),
    dict(
        type='LoadAnnotationsBEVDepthAux',
        bda_aug_conf=bda_aug_conf,
        classes=class_names,
        is_train=False,
    ),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=file_client_args,
    ),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='DefaultFormatBundle3D',
                class_names=class_names,
                with_label=False,
            ),
            dict(type='Collect3D', keys=['points', 'img_inputs', 'gt_bboxes_3d']),
        ],
    ),
]

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(dataset=dict(pipeline=train_pipeline)),
    val=dict(pipeline=test_pipeline),
    test=dict(pipeline=test_pipeline),
)

optimizer = dict(type='AdamW', lr=1e-4, weight_decay=0.075)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=200,
    warmup_ratio=0.0001,
    step=[3],
)
runner = dict(type='EpochBasedRunner', max_epochs=4)

load_from = 'work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth'

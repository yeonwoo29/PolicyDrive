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
    'input_size': (128, 352),
    'src_size': (1024, 1024),
    'resize': (-0.05, 0.05),
    'rot': (0, 0),
    'flip': False,
    'crop_h': (0.0, 0.0),
    'resize_test': 0.0,
}

bda_aug_conf = dict(
    rot_lim=(-5.0, 5.0),
    scale_lim=(0.98, 1.02),
    flip_dx_ratio=0.0,
    flip_dy_ratio=0.0,
)

data_root = 'data/navsim_perception/'

model = dict(
    bev_paste=False,
    bda_aug_conf=bda_aug_conf,
    img_view_transformer=dict(
        input_size=data_config['input_size'],
    ),
)

train_pipeline = [
    dict(
        type='PrepareImageInputsPerception',
        is_train=True,
        data_config=data_config,
        load_point_label=False,
        sequential=True),
    dict(type='AddEmptyPerceptionDepth', input_size=data_config['input_size']),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=bda_aug_conf,
        classes=class_names),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(
        type='Collect3D',
        keys=['img_inputs', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_fg', 'gt_depth']),
]

test_pipeline = [
    dict(
        type='PrepareImageInputsPerception',
        data_config=data_config,
        sequential=True,
        load_point_label=False),
    dict(type='AddEmptyPerceptionDepth', input_size=data_config['input_size']),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=bda_aug_conf,
        classes=class_names,
        is_train=False),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='DefaultFormatBundle3D',
                class_names=class_names,
                with_label=False),
            dict(type='Collect3D', keys=['img_inputs', 'gt_bboxes_3d']),
        ]),
]

share_data_config = dict(
    type='NuScenesDataset',
    classes=class_names,
    modality=dict(
        use_lidar=False,
        use_camera=True,
        use_radar=False,
        use_map=False,
        use_external=False),
    img_info_prototype='bevdet4d',
    multi_adj_frame_id_cfg=(1, 2, 1),
)

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=0,
    train=dict(
        type='CBGSDataset',
        dataset=dict(
            data_root=data_root,
            ann_file=data_root + 'navsim_perception_infos_train.pkl',
            pipeline=train_pipeline,
            test_mode=False,
            use_valid_flag=True,
            box_type_3d='LiDAR',
            load_interval=1,
            **share_data_config)),
    val=dict(
        data_root=data_root,
        ann_file=data_root + 'navsim_perception_infos_val.pkl',
        pipeline=test_pipeline,
        test_mode=True,
        box_type_3d='LiDAR',
        load_interval=1,
        **share_data_config),
    test=dict(
        data_root=data_root,
        ann_file=data_root + 'navsim_perception_infos_val.pkl',
        pipeline=test_pipeline,
        test_mode=True,
        box_type_3d='LiDAR',
        load_interval=1,
        **share_data_config),
)

load_from = 'work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth'

runner = dict(type='EpochBasedRunner', max_epochs=1)
optimizer = dict(type='AdamW', lr=1e-5, weight_decay=0.075)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=1,
    warmup_ratio=0.1,
    step=[],
)
checkpoint_config = dict(interval=1)
evaluation = dict(interval=999)
log_config = dict(interval=1, hooks=[dict(type='TextLoggerHook')])

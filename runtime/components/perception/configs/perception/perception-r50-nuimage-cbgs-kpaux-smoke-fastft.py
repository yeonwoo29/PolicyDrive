_base_ = ['./perception-r50-nuimage-cbgs-kpaux.py']

model = dict(
    freeze_non_aux=True,
    trainable_prefixes=('img_view_transformer.aux_',),
)

runner = dict(type='EpochBasedRunner', max_epochs=3)

optimizer = dict(type='AdamW', lr=2e-4, weight_decay=0.01)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=50,
    warmup_ratio=0.0001,
    step=[2],
)

log_config = dict(
    interval=20,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook'),
    ],
)

checkpoint_config = dict(interval=1)

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(dataset=dict(load_interval=2000)),
    val=dict(
        ann_file='data/nuscenes/perception-nuscenes_infos_val_smoke500.pkl',
        load_interval=1,
    ),
    test=dict(
        ann_file='data/nuscenes/perception-nuscenes_infos_val_smoke500.pkl',
        load_interval=1,
    ),
)

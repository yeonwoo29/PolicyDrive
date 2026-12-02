_base_ = ['./perception-r50-nuimage-cbgs.py']

load_from = 'work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth'

runner = dict(type='EpochBasedRunner', max_epochs=1)

optimizer = dict(type='AdamW', lr=2e-5, weight_decay=0.075)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=10,
    warmup_ratio=0.0001,
    step=[],
)

log_config = dict(
    interval=1,
    hooks=[
        dict(type='TextLoggerHook'),
    ],
)

checkpoint_config = dict(interval=1)
evaluation = dict(interval=1)

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    train=dict(dataset=dict(load_interval=1)),
    val=dict(load_interval=1),
    test=dict(load_interval=1),
)

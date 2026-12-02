_base_ = ['./perception-r50-nuimage-cbgs-kpaux-jsonl-fast100.py']

model = dict(
    freeze_non_aux=True,
    trainable_prefixes=('img_view_transformer.aux_',),
    img_view_transformer=dict(
        depth_residual_scale=0.05,
        fg_residual_scale=0.20,
        context_residual_scale=0.10,
    ),
)

optimizer = dict(type='AdamW', lr=5e-5, weight_decay=0.01)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=100,
    warmup_ratio=0.001,
    step=[],
)

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
    train=dict(dataset=dict(load_interval=1)),
    val=dict(load_interval=1),
    test=dict(load_interval=1),
)

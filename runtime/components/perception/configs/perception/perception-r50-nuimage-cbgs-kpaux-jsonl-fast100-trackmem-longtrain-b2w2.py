_base_ = ['./perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-trackmem-longtrain-b2.py']

optimizer = dict(type='AdamW', lr=2e-5, weight_decay=0.01)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=100,
    warmup_ratio=0.001,
    step=[],
)

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
)

_base_ = ['./perception-r50-nuimage-cbgs-kpaux.py']

runner = dict(type='EpochBasedRunner', max_epochs=1)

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

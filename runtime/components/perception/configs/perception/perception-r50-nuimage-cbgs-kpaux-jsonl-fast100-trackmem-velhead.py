_base_ = ['./perception-r50-nuimage-cbgs-kpaux-jsonl-fast100.py']

model = dict(
    freeze_non_aux=True,
    trainable_prefixes=(
        'img_view_transformer.aux_',
        'pts_bbox_head.task_heads.0.vel',
    ),
)

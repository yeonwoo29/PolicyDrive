_base_ = ['./perception-r50-nuimage-cbgs-kpaux-jsonl-fast100.py']

model = dict(
    img_view_transformer=dict(
        depth_residual_scale=0.05,
        fg_residual_scale=0.10,
        context_residual_scale=0.0,
    ),
)

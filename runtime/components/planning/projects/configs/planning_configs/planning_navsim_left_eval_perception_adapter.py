_base_ = [
    "./planning_small_stage2_rl_behavior_context_v148_fixedmlp_predcmd_18way_shape_pen10_seed0_h128_y005_res01_evalfix2_perception_adapter_train.py"
]

work_dir = "work_dirs/navsim_left_eval_best_perception_adapter"

navsim_ann = "data/infos/navsim_left_eval_128f_16perlog_planning.pkl"
navsim_det = (
    "/workspace/multiview/Perception/work_dirs/"
    "perception-r50-navsim-perf-400f-e2/"
    "navsim_left_eval_128f_16perlog_results_epoch3_ema.pkl"
)

navsim_eval_config = dict(
    ann_file=navsim_ann,
    data_root="",
    version="navsim-trainval-perception",
)

navsim_data_aug_conf = dict(
    resize_lim=(0.4, 0.47),
    final_dim=(256, 704),
    bot_pct_lim=(0.0, 0.0),
    rot_lim=(0.0, 0.0),
    H=1080,
    W=1920,
    rand_flip=False,
    rot3d_range=(0.0, 0.0),
)

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=2,
    val=dict(
        ann_file=navsim_ann,
        data_root="",
        version="navsim-trainval-perception",
        data_aug_conf=navsim_data_aug_conf,
        eval_config=navsim_eval_config,
    ),
    test=dict(
        ann_file=navsim_ann,
        data_root="",
        version="navsim-trainval-perception",
        data_aug_conf=navsim_data_aug_conf,
        eval_config=navsim_eval_config,
    ),
)

model = dict(
    head=dict(
        external_det_adapter=dict(
            result_paths=[navsim_det],
            info_paths=[navsim_ann],
            missing_policy="error",
        ),
        motion_plan_head=dict(
            rl_policy_context_require_pred_cmd=False,
        ),
    )
)

eval_mode = dict(
    with_det=False,
    with_tracking=False,
    with_map=False,
    with_motion=False,
    with_planning=True,
    tracking_threshold=0.2,
    motion_threshhold=0.2,
)
evaluation = dict(interval=1000000, eval_mode=eval_mode)

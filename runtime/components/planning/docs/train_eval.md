# Planning Training and Evaluation

## 1. Training


```bash
export WORK_DIR="/job_data/work_dirs/"
export GPUS=8
export CONFIG="./projects/configs/planning_configs/planning_small_stage2.py"
python -m torch.distributed.run \
    --nproc_per_node=${GPUS} \
    --master_port=2333 \
    tools/train.py ${CONFIG} \
    --launcher pytorch \
    --deterministic \
    --work-dir ${WORK_DIR}

```

## 2. Evaluation

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

bash ./tools/dist_test.sh \
    projects/configs/planning_configs/planning_small_stage2.py \
    ckpts/planning_nusc_stage2.pth \
    1 \
    --deterministic \
    --eval bbox 

```


## 1 

cd /workspace/NeurIPS/v2/Planning-Nusc/projects/mmdet3d_plugin/ops
rm -rf build deformable_aggregation_ext*.so
python setup.py build_ext --inplace
cd /workspace/NeurIPS/v2/Planning-Nusc
python -c "from projects.mmdet3d_plugin.ops import deformable_aggregation_ext; print('import ok')"



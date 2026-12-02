<div align="center">
<h1>Perception</h1>
<h3>[AAAI2025] Perception: Learning Geometric BEV Representation for Multi-view 3D Object Detection</h3>
</div>



<div align="center">
  <img src="resources/perception.png" width="800"/>
</div><br/>

## News

- Perception is accepted by AAAI 2025. The paper is available at [arxiv](https://arxiv.org/abs/2409.01816).

## Main Results

| Config                                                          | mAP   | NDS  | Download |
| --------------------------------------------------------------- | :----: | :----: | :---: |
| [**Perception-R50-nuImage-CBGS**](configs/perception/perception-r50-nuimage-cbgs.py)     | 0.430  | 0.546 | [model](https://drive.google.com/drive/folders/1VcWBwf_mjrCLTQazl7QdS6AGjnW6ALaA?usp=sharing) |
| [**Perception-R50-nuImage-CBGS-Longterm**](configs/perception/perception-r50-nuimage-cbgs-longterm.py)  | 0.479  | 0.575 | [model](https://drive.google.com/drive/folders/1VcWBwf_mjrCLTQazl7QdS6AGjnW6ALaA?usp=sharing) |
| [**Perception-R101-nuImage-CBGS-Longterm**](configs/perception/perception-r101-nuimage-cbgs-longterm.py)| 0.526  | 0.615 | [model](https://drive.google.com/drive/folders/1VcWBwf_mjrCLTQazl7QdS6AGjnW6ALaA?usp=sharing) |


## Get Started

For the keypoint temporal-aux version used in this workspace, see
[Perception Keypoint-Aux Server Run Notes](docs/kpaux_server_run.md).

#### 1. Please follow these steps to install Perception.

a. Create a conda virtual environment and activate it.
```shell
conda create -n perception python=3.8 -y
conda activate perception
```

b. Install PyTorch and torchvision following the [official instructions](https://pytorch.org/).
```shell
pip install torch==1.10.0+cu111 torchvision==0.11.0+cu111 torchaudio==0.10.0 -f https://download.pytorch.org/whl/torch_stable.html
```

c. Install Perception as mmdet3d.
```shell
pip install mmcv-full==1.5.3
pip install mmdet==2.27.0
pip install mmsegmentation==0.25.0
pip install -e .
```

#### 2. Prepare nuScenes dataset as the below folder structure:

```
Perception
├── data
│   ├── nuscenes
│   │   ├── lidarseg
│   │   ├── maps
│   │   ├── samples
│   │   ├── samples_instance_mask
│   │   ├── samples_point_label
│   │   ├── sweeps
│   │   ├── v1.0-test
|   |   ├── v1.0-trainval
│   │   ├── perception-nuscenes_infos_train.pkl
│   │   ├── perception-nuscenes_infos_val.pkl
```
a. Download nuScenes 3D detection data [HERE](https://www.nuscenes.org/download) and unzip all zip files.


b. The fold `samples_instance_mask`  includes the instance masks of nuScenes images, which are predicted by the [HTC model](configs/nuimages/htc_x101_64x4d_fpn_dconv_c3-c5_coco-20e_16x1_20e_nuim.py) pretrained on nuImages dataset. The prepared data can be downloaded [HERE](https://drive.google.com/drive/folders/1VcWBwf_mjrCLTQazl7QdS6AGjnW6ALaA?usp=sharing).

c. Create the pkl for Perception by running
```shell
python tools/create_data_bevdet.py
```

d. Download nuScenes-lidarseg annotations [HERE](https://www.nuscenes.org/download) and put it under `Perception/data/nuscenes/`. Create depth and semantic labels from point cloud by running:
```shell
python tools/generate_point_label.py
```

#### 3. Train Perception model on nuScenes:
Download the backbones pretrained on nuImages dataset [HERE](https://drive.google.com/drive/folders/1VcWBwf_mjrCLTQazl7QdS6AGjnW6ALaA?usp=sharing) and put them under `Perception/ckpts`. Then train the Perception model following:
```shell
bash tools/dist_train.sh configs/perception/perception-r50-nuimage-cbgs.py 8
```
#### 4. Evaluate Perception model following:
```shell
bash tools/dist_test.sh configs/perception/perception-r50-nuimage-cbgs.py work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth 8 --eval bbox
```
## Acknowledgement

This project is not possible without multiple great open-sourced code bases. We list some notable examples below.

- [BEVDet](https://github.com/HuangJunJie2017/BEVDet)
- [BEVDepth](https://github.com/Megvii-BaseDetection/BEVDepth)
- [open-mmlab](https://github.com/open-mmlab)
- [CenterPoint](https://github.com/tianweiy/CenterPoint)
- [Lift-Splat-Shoot](https://github.com/nv-tlabs/lift-splat-shoot)

## Bibtex

If Perception is helpful for your research, please consider citing the following BibTeX entry.
```
@article{zhang2024perception,
  title={Perception: Learning geometric BEV representation for multi-view 3D object detection},
  author={Zhang, Jinqing and Zhang, Yanan and Qi, Yunlong and Fu, Zehua and Liu, Qingjie and Wang, Yunhong},
  journal={arXiv preprint arXiv:2409.01816},
  year={2024}
}
```

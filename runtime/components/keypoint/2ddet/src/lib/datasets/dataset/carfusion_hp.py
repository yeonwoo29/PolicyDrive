from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import json
import os
from pathlib import Path

import numpy as np
import pycocotools.coco as coco
from pycocotools.cocoeval import COCOeval

import torch.utils.data as data


KEYPOINT_NAMES = [
  'rear_left_wheel', 'rear_right_wheel',
  'front_left_wheel', 'front_right_wheel',
  'rear_left_light', 'rear_right_light',
  'front_left_light', 'front_right_light',
  'rear_left_roof', 'rear_right_roof',
  'front_left_roof', 'front_right_roof'
]

KEYPOINT_SKELETON = [
  [1, 2], [1, 3], [2, 4], [3, 4],
  [5, 6], [5, 7], [6, 8], [7, 8],
  [9, 10], [9, 11], [10, 12], [11, 12],
  [1, 5], [2, 6], [3, 7], [4, 8],
  [5, 9], [6, 10], [7, 11], [8, 12]
]


def _default_path(windows_path, wsl_path):
  if os.name == 'nt':
    return windows_path
  return wsl_path


def _repo_root():
  return Path(__file__).resolve().parents[5]


def _resolve_ann_dir(opt):
  opt_value = getattr(opt, 'carfusion_ann_dir', '')
  if opt_value:
    return Path(opt_value).expanduser().resolve()
  env_value = os.environ.get('CARFUSION_ANN_DIR')
  if env_value:
    return Path(env_value).expanduser().resolve()
  return (_repo_root() / 'annotations').resolve()


def _resolve_existing_path(candidates):
  checked = []
  for candidate in candidates:
    if not candidate:
      continue
    path = Path(candidate).expanduser()
    checked.append(str(path))
    if path.exists():
      return path.resolve(), checked
  return None, checked


class BaseCarFusionHP(data.Dataset):
  num_classes = 1
  num_joints = 12
  default_resolution = [512, 512]
  mean = np.array([0.40789654, 0.44719302, 0.47026115],
                   dtype=np.float32).reshape(1, 1, 3)
  std = np.array([0.28863828, 0.27408164, 0.27809835],
                  dtype=np.float32).reshape(1, 1, 3)
  flip_idx = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]
  edges = [
    [0, 1], [0, 2], [1, 3], [2, 3],
    [4, 5], [4, 6], [5, 7], [6, 7],
    [8, 9], [8, 10], [9, 11], [10, 11],
    [0, 4], [1, 5], [2, 6], [3, 7],
    [4, 8], [5, 9], [6, 10], [7, 11]
  ]
  ann_prefix = None
  max_objs = 32
  image_root_opt_attr = ''
  image_root_env_keys = ()
  legacy_image_roots = ()

  def __init__(self, opt, split):
    super(BaseCarFusionHP, self).__init__()
    ann_dir = _resolve_ann_dir(opt)
    ann_name = '{}_{}.json'.format(self.ann_prefix, split)
    ann_path = ann_dir / ann_name
    if not ann_path.exists():
      raise FileNotFoundError(
        'Missing CarFusion annotation file: {}. Set --carfusion_ann_dir or '
        'CARFUSION_ANN_DIR to the directory containing {}.'.format(
          ann_path, ann_name))
    self.annot_path = str(ann_path.resolve())
    self.img_dir = str(self._resolve_image_root(opt))
    self.max_objs = self.max_objs
    self.class_name = ['car']
    self._valid_ids = [1]
    self.cat_ids = {1: 0}
    self.split = split
    self.opt = opt
    self.acc_idxs = list(range(self.num_joints))
    self._data_rng = np.random.RandomState(123)
    self._eig_val = np.array([0.2141788, 0.01817699, 0.00341571],
                             dtype=np.float32)
    self._eig_vec = np.array([
      [-0.58752847, -0.69563484, 0.41340352],
      [-0.5832747, 0.00994535, -0.81221408],
      [-0.56089297, 0.71832671, 0.41158938]
    ], dtype=np.float32)

    print('==> initializing {} {} data.'.format(self.ann_prefix, split))
    self.coco = coco.COCO(self.annot_path)
    image_ids = self.coco.getImgIds()
    if split == 'train':
      self.images = []
      for img_id in image_ids:
        if len(self.coco.getAnnIds(imgIds=[img_id])) > 0:
          self.images.append(img_id)
    else:
      self.images = image_ids
    self.num_samples = len(self.images)
    print('Loaded {} {} samples'.format(split, self.num_samples))

  def __len__(self):
    return self.num_samples

  @classmethod
  def _resolve_image_root(cls, opt):
    candidates = [getattr(opt, cls.image_root_opt_attr, '')]
    for env_key in cls.image_root_env_keys:
      candidates.append(os.environ.get(env_key, ''))
    candidates.extend(cls.legacy_image_roots)
    resolved, checked = _resolve_existing_path(candidates)
    if resolved is None:
      raise FileNotFoundError(
        'Could not find an image root for dataset {}. Checked: {}. '
        'Pass {} on the command line or set one of {}.'.format(
          cls.ann_prefix,
          checked,
          '--' + cls.image_root_opt_attr,
          ', '.join(cls.image_root_env_keys)))
    return resolved

  def _to_float(self, x):
    return float('{:.2f}'.format(x))

  def convert_eval_format(self, all_bboxes):
    detections = []
    kpt_end = 5 + self.num_joints * 2
    for image_id in all_bboxes:
      for cls_ind in all_bboxes[image_id]:
        category_id = 1
        for dets in all_bboxes[image_id][cls_ind]:
          bbox = dets[:4]
          bbox[2] -= bbox[0]
          bbox[3] -= bbox[1]
          score = dets[4]
          bbox_out = list(map(self._to_float, bbox))
          pts = np.array(dets[5:kpt_end], dtype=np.float32).reshape(-1, 2)
          keypoints = np.concatenate([
            pts, np.ones((self.num_joints, 1), dtype=np.float32)
          ], axis=1).reshape(self.num_joints * 3).tolist()
          keypoints = list(map(self._to_float, keypoints))
          detection = {
            'image_id': int(image_id),
            'category_id': int(category_id),
            'bbox': bbox_out,
            'score': float('{:.2f}'.format(score)),
            'keypoints': keypoints
          }
          detections.append(detection)
    return detections

  def save_results(self, results, save_dir):
    with open('{}/results.json'.format(save_dir), 'w') as handle:
      json.dump(self.convert_eval_format(results), handle)

  def run_eval(self, results, save_dir):
    self.save_results(results, save_dir)
    coco_dets = self.coco.loadRes('{}/results.json'.format(save_dir))
    coco_eval = COCOeval(self.coco, coco_dets, 'keypoints')
    coco_eval.params.kpt_oks_sigmas = np.full(
      (self.num_joints,), 0.05, dtype=np.float32) / 10.0
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    coco_eval = COCOeval(self.coco, coco_dets, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()


class CarFusionKpBoxCTDet(BaseCarFusionHP):
  ann_prefix = 'carfusion_kpbox_ctdet'
  max_objs = 32
  image_root_opt_attr = 'carfusion_hp_image_root'
  image_root_env_keys = ('CARFUSION_HP_IMAGE_ROOT', 'CARFUSION_IMAGE_ROOT')
  legacy_image_roots = (
    _default_path(
      r'D:\monopure_keypoint\dataset\carfusion\merged_dataset\images',
      '/workspace/monopure_keypoint/dataset/carfusion/merged_dataset/images'),
  )

  def convert_eval_format(self, all_bboxes):
    detections = []
    for image_id in all_bboxes:
      for cls_ind in all_bboxes[image_id]:
        category_id = 1
        for dets in all_bboxes[image_id][cls_ind]:
          bbox = dets[:4]
          bbox[2] -= bbox[0]
          bbox[3] -= bbox[1]
          score = dets[4]
          detection = {
            'image_id': int(image_id),
            'category_id': int(category_id),
            'bbox': list(map(self._to_float, bbox)),
            'score': float('{:.2f}'.format(score))
          }
          detections.append(detection)
    return detections

  def run_eval(self, results, save_dir):
    self.save_results(results, save_dir)
    coco_dets = self.coco.loadRes('{}/results.json'.format(save_dir))
    coco_eval = COCOeval(self.coco, coco_dets, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()


class CarFusionHP(BaseCarFusionHP):
  ann_prefix = 'carfusion_hp'
  max_objs = 32
  image_root_opt_attr = 'carfusion_hp_image_root'
  image_root_env_keys = ('CARFUSION_HP_IMAGE_ROOT', 'CARFUSION_IMAGE_ROOT')
  legacy_image_roots = (
    _default_path(
      r'D:\monopure_keypoint\dataset\carfusion\merged_dataset\images',
      '/workspace/monopure_keypoint/dataset/carfusion/merged_dataset/images'),
  )


class CarFusionCropHP(BaseCarFusionHP):
  ann_prefix = 'carfusion_crop_hp'
  max_objs = 1
  image_root_opt_attr = 'carfusion_crop_hp_image_root'
  image_root_env_keys = ('CARFUSION_CROP_HP_IMAGE_ROOT', 'CARFUSION_CROP_IMAGE_ROOT')
  legacy_image_roots = (
    _default_path(
      r'D:\monopure_keypoint\dataset\carfusion\cropped_dataset\images',
      '/workspace/monopure_keypoint/dataset/carfusion/cropped_dataset/images'),
  )


class CarFusionKpBoxCropHP(BaseCarFusionHP):
  ann_prefix = 'carfusion_kpbox_crop_hp'
  max_objs = 1
  image_root_opt_attr = 'carfusion_crop_hp_image_root'
  image_root_env_keys = ('CARFUSION_CROP_HP_IMAGE_ROOT', 'CARFUSION_CROP_IMAGE_ROOT')
  legacy_image_roots = CarFusionCropHP.legacy_image_roots

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import cv2
import numpy as np
from progress.bar import Bar
import time
import torch

try:
  from external.nms import soft_nms_39
except:
  soft_nms_39 = None
  print('NMS not imported! If you need it,'
        ' do \n cd $2ddet_ROOT/src/lib/external \n make')
from models.decode import multi_pose_decode
from models.utils import flip_tensor, flip_lr_off, flip_lr
from utils.image import get_affine_transform
from utils.post_process import multi_pose_post_process
from utils.debugger import Debugger

from .base_detector import BaseDetector

class MultiPoseDetector(BaseDetector):
  def __init__(self, opt):
    super(MultiPoseDetector, self).__init__(opt)
    self.flip_idx = opt.flip_idx
    self.num_joints = getattr(opt, 'num_joints', len(opt.flip_idx) * 2)
    self.kpt_slice = slice(5, 5 + self.num_joints * 2)
    self.det_dim = 5 + self.num_joints * 2

  def _soft_nms_generic(self, dets, Nt=0.5, threshold=0.001, method=2, sigma=0.5):
    if dets.shape[0] == 0:
      return dets
    boxes = dets.copy()
    N = boxes.shape[0]
    i = 0
    while i < N:
      maxpos = i + np.argmax(boxes[i:N, 4])
      if maxpos != i:
        boxes[[i, maxpos]] = boxes[[maxpos, i]]
      tx1, ty1, tx2, ty2 = boxes[i, 0], boxes[i, 1], boxes[i, 2], boxes[i, 3]
      pos = i + 1
      while pos < N:
        x1, y1, x2, y2 = boxes[pos, 0], boxes[pos, 1], boxes[pos, 2], boxes[pos, 3]
        iw = min(tx2, x2) - max(tx1, x1) + 1
        if iw > 0:
          ih = min(ty2, y2) - max(ty1, y1) + 1
          if ih > 0:
            area = (x2 - x1 + 1) * (y2 - y1 + 1)
            ua = (tx2 - tx1 + 1) * (ty2 - ty1 + 1) + area - iw * ih
            ov = iw * ih / ua
            if method == 1:
              weight = 1 - ov if ov > Nt else 1
            elif method == 2:
              weight = np.exp(-(ov * ov) / sigma)
            else:
              weight = 0 if ov > Nt else 1
            boxes[pos, 4] *= weight
            if boxes[pos, 4] < threshold:
              boxes[pos] = boxes[N - 1]
              N -= 1
              pos -= 1
        pos += 1
      i += 1
    return boxes[:N]

  def process(self, images, return_time=False):
    with torch.no_grad():
      self._cuda_sync()
      output = self.model(images)[-1]
      output['hm'] = output['hm'].sigmoid_()
      if self.opt.hm_hp and not self.opt.mse_loss:
        output['hm_hp'] = output['hm_hp'].sigmoid_()

      reg = output['reg'] if self.opt.reg_offset else None
      hm_hp = output['hm_hp'] if self.opt.hm_hp else None
      hp_offset = output['hp_offset'] if self.opt.reg_hp_offset else None
      self._cuda_sync()
      forward_time = time.time()
      
      if self.opt.flip_test:
        output['hm'] = (output['hm'][0:1] + flip_tensor(output['hm'][1:2])) / 2
        output['wh'] = (output['wh'][0:1] + flip_tensor(output['wh'][1:2])) / 2
        output['hps'] = (output['hps'][0:1] + 
          flip_lr_off(output['hps'][1:2], self.flip_idx)) / 2
        hm_hp = (hm_hp[0:1] + flip_lr(hm_hp[1:2], self.flip_idx)) / 2 \
                if hm_hp is not None else None
        reg = reg[0:1] if reg is not None else None
        hp_offset = hp_offset[0:1] if hp_offset is not None else None
      
      dets = multi_pose_decode(
        output['hm'], output['wh'], output['hps'],
        reg=reg, hm_hp=hm_hp, hp_offset=hp_offset, K=self.opt.K)

    if return_time:
      return output, dets, forward_time
    else:
      return output, dets

  def post_process(self, dets, meta, scale=1):
    dets = dets.detach().cpu().numpy().reshape(1, -1, dets.shape[2])
    dets = multi_pose_post_process(
      dets.copy(), [meta['c']], [meta['s']],
      meta['out_height'], meta['out_width'])
    for j in range(1, self.num_classes + 1):
      dets[0][j] = np.array(dets[0][j], dtype=np.float32).reshape(-1, self.det_dim)
      # import pdb; pdb.set_trace()
      dets[0][j][:, :4] /= scale
      dets[0][j][:, self.kpt_slice] /= scale
    return dets[0]

  def merge_outputs(self, detections):
    results = {}
    results[1] = np.concatenate(
        [detection[1] for detection in detections], axis=0).astype(np.float32)
    if self.opt.nms or len(self.opt.test_scales) > 1:
      if results[1].shape[1] == 39 and soft_nms_39 is not None:
        soft_nms_39(results[1], Nt=0.5, method=2)
      else:
        results[1] = self._soft_nms_generic(results[1], Nt=0.5, method=2)
    results[1] = results[1].tolist()
    return results

  def debug(self, debugger, images, dets, output, scale=1):
    dets = dets.detach().cpu().numpy().copy()
    dets[:, :, :4] *= self.opt.down_ratio
    dets[:, :, self.kpt_slice] *= self.opt.down_ratio
    img = images[0].detach().cpu().numpy().transpose(1, 2, 0)
    img = np.clip(((
      img * self.std + self.mean) * 255.), 0, 255).astype(np.uint8)
    pred = debugger.gen_colormap(output['hm'][0].detach().cpu().numpy())
    debugger.add_blend_img(img, pred, 'pred_hm')
    if self.opt.hm_hp:
      pred = debugger.gen_colormap_hp(
        output['hm_hp'][0].detach().cpu().numpy())
      debugger.add_blend_img(img, pred, 'pred_hmhp')
  
  def show_results(self, debugger, image, results):
    debugger.add_img(image, img_id='multi_pose')
    for bbox in results[1]:
      if bbox[4] > self.opt.vis_thresh:
        debugger.add_coco_bbox(bbox[:4], 0, bbox[4], img_id='multi_pose')
        debugger.add_coco_hp(bbox[self.kpt_slice], img_id='multi_pose')
    debugger.show_all_imgs(pause=self.pause)

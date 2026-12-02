from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from mmdet.core.bbox.builder import BBOX_CODERS

from projects.mmdet3d_plugin.core.box3d import *
from projects.mmdet3d_plugin.models.detection3d.decoder import *
from projects.mmdet3d_plugin.datasets.utils import (
    box3d_to_corners,
    box3d_to_corners_torch,
)


class _ModeShapeScorer(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.08),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class _ModeShapeScorerV2(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


@BBOX_CODERS.register_module()
class SparseBox3DMotionDecoder(SparseBox3DDecoder):
    def __init__(self):
        super(SparseBox3DMotionDecoder, self).__init__()

    def decode(
        self,
        cls_scores,
        box_preds,
        instance_id=None,
        quality=None,
        motion_output=None,
        output_idx=-1,
    ):
        squeeze_cls = instance_id is not None

        cls_scores = cls_scores[output_idx].sigmoid()

        if squeeze_cls:
            cls_scores, cls_ids = cls_scores.max(dim=-1)
            cls_scores = cls_scores.unsqueeze(dim=-1)

        box_preds = box_preds[output_idx]
        bs, num_pred, num_cls = cls_scores.shape
        cls_scores, indices = cls_scores.flatten(start_dim=1).topk(
            self.num_output, dim=1, sorted=self.sorted
        )
        if not squeeze_cls:
            cls_ids = indices % num_cls
        if self.score_threshold is not None:
            mask = cls_scores >= self.score_threshold

        if quality[output_idx] is None:
            quality = None
        if quality is not None:
            centerness = quality[output_idx][..., CNS]
            centerness = torch.gather(centerness, 1, indices // num_cls)
            cls_scores_origin = cls_scores.clone()
            cls_scores *= centerness.sigmoid()
            cls_scores, idx = torch.sort(cls_scores, dim=1, descending=True)
            if not squeeze_cls:
                cls_ids = torch.gather(cls_ids, 1, idx)
            if self.score_threshold is not None:
                mask = torch.gather(mask, 1, idx)
            indices = torch.gather(indices, 1, idx)

        output = []
        anchor_queue = motion_output["anchor_queue"]
        anchor_queue = torch.stack(anchor_queue, dim=2)
        period = motion_output["period"]

        for i in range(bs):
            category_ids = cls_ids[i]
            if squeeze_cls:
                category_ids = category_ids[indices[i]]
            scores = cls_scores[i]
            box = box_preds[i, indices[i] // num_cls]
            if self.score_threshold is not None:
                category_ids = category_ids[mask[i]]
                scores = scores[mask[i]]
                box = box[mask[i]]
            if quality is not None:
                scores_origin = cls_scores_origin[i]
                if self.score_threshold is not None:
                    scores_origin = scores_origin[mask[i]]

            box = decode_box(box)
            trajs = motion_output["prediction"][-1]
            traj_cls = motion_output["classification"][-1].sigmoid()
            traj = trajs[i, indices[i] // num_cls]
            traj_cls = traj_cls[i, indices[i] // num_cls]
            if self.score_threshold is not None:
                traj = traj[mask[i]]
                traj_cls = traj_cls[mask[i]]
            traj = traj.cumsum(dim=-2) + box[:, None, None, :2]
            output.append(
                {
                    "trajs_3d": traj.cpu(),
                    "trajs_score": traj_cls.cpu()
                }
            )

            temp_anchor = anchor_queue[i, indices[i] // num_cls]
            temp_period = period[i, indices[i] // num_cls]
            if self.score_threshold is not None:
                temp_anchor = temp_anchor[mask[i]]
                temp_period = temp_period[mask[i]]
            num_pred, queue_len = temp_anchor.shape[:2]
            temp_anchor = temp_anchor.flatten(0, 1)
            temp_anchor = decode_box(temp_anchor)
            temp_anchor = temp_anchor.reshape([num_pred, queue_len, box.shape[-1]])
            output[-1]['anchor_queue'] = temp_anchor.cpu()
            output[-1]['period'] = temp_period.cpu()
        
        return output


@BBOX_CODERS.register_module()
class HierarchicalPlanningDecoder(object):
    def __init__(
        self,
        ego_fut_ts,
        ego_fut_mode,
        use_rescore=False,
        require_command_prob=False,
        rescore_score_thresh=0.5,
        rescore_static_dis_thresh=0.5,
        rescore_dim_scale=1.1,
        rescore_num_motion_mode=1,
        rescore_offset=0.5,
        mode_score_bias=None,
        mode_score_x_end_weight=0.0,
        mode_score_x_abs_end_weight=0.0,
        mode_score_y_end_weight=0.0,
        mode_score_min_logit=None,
        mode_shape_scorer_path=None,
        mode_shape_scorer_weight=1.0,
        mode_shape_scorer_residual_weight=0.0,
        mode_shape_scorer_margin_threshold=None,
        mode_shape_scorer_ignore_cls=False,
        mode_shape_scorer_flatten_commands=False,
        command_logprob_weight=1.0,
    ):
        super(HierarchicalPlanningDecoder, self).__init__()
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.use_rescore = use_rescore
        self.require_command_prob = bool(require_command_prob)
        self.rescore_score_thresh = rescore_score_thresh
        self.rescore_static_dis_thresh = rescore_static_dis_thresh
        self.rescore_dim_scale = rescore_dim_scale
        self.rescore_num_motion_mode = rescore_num_motion_mode
        self.rescore_offset = rescore_offset
        self.mode_score_bias = mode_score_bias
        self.mode_score_x_end_weight = mode_score_x_end_weight
        self.mode_score_x_abs_end_weight = mode_score_x_abs_end_weight
        self.mode_score_y_end_weight = mode_score_y_end_weight
        self.mode_score_min_logit = mode_score_min_logit
        self.mode_shape_scorer = None
        self.mode_shape_scorer_mu = None
        self.mode_shape_scorer_sd = None
        self.mode_shape_scorer_weight = mode_shape_scorer_weight
        self.mode_shape_scorer_residual_weight = mode_shape_scorer_residual_weight
        self.mode_shape_scorer_margin_threshold = mode_shape_scorer_margin_threshold
        self.mode_shape_scorer_ignore_cls = mode_shape_scorer_ignore_cls
        self.mode_shape_scorer_flatten_commands = mode_shape_scorer_flatten_commands
        self.command_logprob_weight = float(command_logprob_weight)
        if mode_shape_scorer_path is not None:
            self.load_mode_shape_scorer(mode_shape_scorer_path)
    
    def decode(
        self, 
        det_output,
        motion_output,
        planning_output, 
        data,
    ):
        # import ipdb;ipdb.set_trace()
        classification = planning_output['classification'][-1] # bs, 1, cmd_mode*modal_mode
        prediction = planning_output['prediction'][-1] # bs,1,cmd_mode*modal_mode,ego_fut_ts,2
        bs = classification.shape[0]
        classification = classification.reshape(bs, 3, self.ego_fut_mode)
        prediction = prediction.reshape(bs, 3, self.ego_fut_mode, self.ego_fut_ts, 2).cumsum(dim=-2)
        # classification: bs, 3, modal_mode
        # final_planning: bs, ego_fut_ts, 2
        classification, final_planning = self.select(
            det_output,
            motion_output,
            classification,
            prediction,
            data,
            planning_output.get("policy_command_prob"),
        )
        anchor_queue = planning_output["anchor_queue"]
        anchor_queue = torch.stack(anchor_queue, dim=2)
        period = planning_output["period"]
        output = []
        for i, (cls, pred) in enumerate(zip(classification, prediction)):
            item = {
                "planning_score": cls.sigmoid().cpu(),
                "planning": pred.cpu(), # 3, modal_mode, ego_fut_ts, 2
                "final_planning": final_planning[i].cpu(), # ego_fut_ts, 2
                "ego_period": period[i].cpu(),
                "ego_anchor_queue": decode_box(anchor_queue[i]).cpu(),
            }
            for key in (
                "policy_command_prob",
                "raw_policy_command_prob",
                "effective_command_prob",
                "policy_behavior_prob",
            ):
                value = planning_output.get(key)
                if value is not None:
                    item[key] = value[i].detach().cpu()
            output.append(item)

        return output

    def select(
        self,
        det_output,
        motion_output,
        plan_cls,
        plan_reg,
        data,
        command_prob=None,
    ):
        det_classification = det_output["classification"][-1].sigmoid()
        det_anchors = det_output["prediction"][-1]
        det_confidence = det_classification.max(dim=-1).values
        motion_cls = motion_output["classification"][-1].sigmoid()
        motion_reg = motion_output["prediction"][-1]
        
        # cmd select
        bs = motion_cls.shape[0]
        bs_indices = torch.arange(bs, device=motion_cls.device)
        plan_cls_full = plan_cls.detach().clone()
        if command_prob is not None:
            command_prob = command_prob.to(plan_cls.device, dtype=plan_cls.dtype)
            command_prob = command_prob.clamp(min=1e-6)
            if self.use_rescore:
                flat_cls = plan_cls.reshape(bs * 3, self.ego_fut_mode)
                flat_reg = plan_reg.reshape(
                    bs * 3, self.ego_fut_mode, self.ego_fut_ts, 2
                )
                flat_motion_cls = motion_cls[:, None].expand(
                    bs, 3, *motion_cls.shape[1:]
                ).reshape(bs * 3, *motion_cls.shape[1:])
                flat_motion_reg = motion_reg[:, None].expand(
                    bs, 3, *motion_reg.shape[1:]
                ).reshape(bs * 3, *motion_reg.shape[1:])
                flat_det_anchors = det_anchors[:, None].expand(
                    bs, 3, *det_anchors.shape[1:]
                ).reshape(bs * 3, *det_anchors.shape[1:])
                flat_det_confidence = det_confidence[:, None].expand(
                    bs, 3, *det_confidence.shape[1:]
                ).reshape(bs * 3, *det_confidence.shape[1:])
                flat_cls = self.rescore(
                    flat_cls,
                    flat_reg,
                    flat_motion_cls,
                    flat_motion_reg,
                    flat_det_anchors,
                    flat_det_confidence,
                    score_thresh=self.rescore_score_thresh,
                    static_dis_thresh=self.rescore_static_dis_thresh,
                    dim_scale=self.rescore_dim_scale,
                    num_motion_mode=self.rescore_num_motion_mode,
                    offset=self.rescore_offset,
                )
                plan_cls = flat_cls.reshape(bs, 3, self.ego_fut_mode)
            plan_cls = self.apply_mode_score_bias(
                plan_cls,
                plan_reg,
                include_shape_scorer=not self.mode_shape_scorer_flatten_commands,
            )
            plan_cls_full = plan_cls.detach().clone()
            score = plan_cls + self.command_logprob_weight * command_prob.log().unsqueeze(-1)
            if self.mode_shape_scorer is not None and self.mode_shape_scorer_flatten_commands:
                flat_score = score.reshape(bs, -1)
                flat_reg = plan_reg.reshape(bs, -1, self.ego_fut_ts, 2)
                shape_input_score = (
                    self.normalize_mode_shape_score(plan_cls)
                    + self.command_logprob_weight * command_prob.log().unsqueeze(-1)
                ).reshape(bs, -1)
                shape_score = self.apply_mode_shape_scorer(shape_input_score, flat_reg)
                flat_adjusted = (
                    float(self.mode_shape_scorer_residual_weight) * flat_score
                    + float(self.mode_shape_scorer_weight) * shape_score
                )
                if self.mode_shape_scorer_margin_threshold is not None:
                    shape_top = shape_score.argmax(dim=-1, keepdim=True)
                    base_top = flat_score.argmax(dim=-1, keepdim=True)
                    margin = shape_score.gather(1, shape_top) - shape_score.gather(1, base_top)
                    use_shape = margin > float(self.mode_shape_scorer_margin_threshold)
                    flat_adjusted = torch.where(use_shape, flat_adjusted, flat_score)
                flat_idx = flat_adjusted.argmax(dim=-1)
            else:
                flat_idx = score.flatten(1).argmax(dim=-1)
            cmd = flat_idx // self.ego_fut_mode
            mode_idx = flat_idx % self.ego_fut_mode
            final_planning = plan_reg[bs_indices, cmd, mode_idx]
            return plan_cls_full, final_planning

        if self.require_command_prob:
            raise RuntimeError(
                "policy_command_prob is required for command-free planning; "
                "refusing to fall back to gt_ego_fut_cmd."
            )

        cmd = data['gt_ego_fut_cmd'].argmax(dim=-1)
        plan_cls = plan_cls[bs_indices, cmd]
        plan_reg = plan_reg[bs_indices, cmd]

        # rescore
        if self.use_rescore:
            plan_cls = self.rescore(
                plan_cls,
                plan_reg, 
                motion_cls,
                motion_reg, 
                det_anchors,
                det_confidence,
                score_thresh=self.rescore_score_thresh,
                static_dis_thresh=self.rescore_static_dis_thresh,
                dim_scale=self.rescore_dim_scale,
                num_motion_mode=self.rescore_num_motion_mode,
                offset=self.rescore_offset,
            )
        plan_cls = self.apply_mode_score_bias(plan_cls, plan_reg)
        plan_cls_full[bs_indices, cmd] = plan_cls
        mode_idx = plan_cls.argmax(dim=-1)
        final_planning = plan_reg[bs_indices, mode_idx]
        return plan_cls_full, final_planning

    def apply_mode_score_bias(self, plan_cls, plan_reg, include_shape_scorer=True):
        has_shape_scorer = include_shape_scorer and self.mode_shape_scorer is not None
        if (
            self.mode_score_bias is None
            and not self.mode_score_x_end_weight
            and not self.mode_score_x_abs_end_weight
            and not self.mode_score_y_end_weight
            and self.mode_score_min_logit is None
            and not has_shape_scorer
        ):
            return plan_cls
        if plan_cls.dim() == 3:
            bs, cmd_mode, mode = plan_cls.shape
            flat_cls = plan_cls.reshape(bs * cmd_mode, mode)
            flat_reg = plan_reg.reshape(
                bs * cmd_mode, mode, self.ego_fut_ts, 2
            )
            flat_cls = self._apply_mode_score_bias_2d(
                flat_cls, flat_reg, include_shape_scorer=include_shape_scorer
            )
            return flat_cls.reshape(bs, cmd_mode, mode)
        return self._apply_mode_score_bias_2d(
            plan_cls, plan_reg, include_shape_scorer=include_shape_scorer
        )

    def _apply_mode_score_bias_2d(self, plan_cls, plan_reg, include_shape_scorer=True):
        adjusted = plan_cls
        if self.mode_score_min_logit is not None:
            adjusted = adjusted.clamp_min(float(self.mode_score_min_logit))
        if self.mode_score_bias is not None:
            bias = adjusted.new_tensor(self.mode_score_bias)
            if bias.numel() == self.ego_fut_mode:
                adjusted = adjusted + bias.reshape(1, self.ego_fut_mode)
        if self.mode_score_x_end_weight:
            x_end = plan_reg[..., -1, 0]
            x_bias = x_end - x_end.mean(dim=-1, keepdim=True)
            adjusted = adjusted + float(self.mode_score_x_end_weight) * x_bias
        if self.mode_score_x_abs_end_weight:
            x_abs_end = plan_reg[..., -1, 0].abs()
            adjusted = adjusted + float(self.mode_score_x_abs_end_weight) * x_abs_end
        if self.mode_score_y_end_weight:
            y_end = plan_reg[..., -1, 1]
            y_bias = y_end - y_end.mean(dim=-1, keepdim=True)
            adjusted = adjusted + float(self.mode_score_y_end_weight) * y_bias
        if include_shape_scorer and self.mode_shape_scorer is not None:
            base_adjusted = adjusted
            shape_input_score = self.normalize_mode_shape_score(adjusted)
            shape_score = self.apply_mode_shape_scorer(shape_input_score, plan_reg)
            adjusted = (
                float(self.mode_shape_scorer_residual_weight) * adjusted
                + float(self.mode_shape_scorer_weight) * shape_score
            )
            if self.mode_shape_scorer_margin_threshold is not None:
                shape_top = shape_score.argmax(dim=-1, keepdim=True)
                base_top = base_adjusted.argmax(dim=-1, keepdim=True)
                margin = shape_score.gather(1, shape_top) - shape_score.gather(1, base_top)
                use_shape = margin > float(self.mode_shape_scorer_margin_threshold)
                adjusted = torch.where(use_shape, adjusted, base_adjusted)
        return adjusted

    def load_mode_shape_scorer(self, path):
        checkpoint = torch.load(path, map_location="cpu")
        feature_version = checkpoint.get("feature_version")
        if feature_version not in ("shape_scorer_split_v1", "shape_scorer_v2"):
            raise ValueError(f"Unsupported mode shape scorer: {feature_version}")
        input_dim = int(checkpoint.get("input_dim", checkpoint["mu"].numel()))
        hidden_dim = int(checkpoint.get("hidden_dim", 64))
        cpu_rng_state = torch.random.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            scorer_cls = _ModeShapeScorerV2 if feature_version == "shape_scorer_v2" else _ModeShapeScorer
            scorer = scorer_cls(input_dim=input_dim, hidden_dim=hidden_dim)
            scorer.load_state_dict(checkpoint["state_dict"])
        finally:
            torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_states is not None:
                torch.cuda.set_rng_state_all(cuda_rng_states)
        scorer.eval()
        for param in scorer.parameters():
            param.requires_grad_(False)
        self.mode_shape_scorer = scorer
        self.mode_shape_scorer_mu = checkpoint["mu"].float()
        self.mode_shape_scorer_sd = checkpoint["sd"].float().clamp_min(1e-4)

    @staticmethod
    def normalize_mode_shape_score(plan_cls):
        score = plan_cls.sigmoid().clamp(1e-6, 1 - 1e-6)
        return torch.log(score / (1 - score))

    def apply_mode_shape_scorer(self, plan_cls, plan_reg):
        scorer_cls = torch.zeros_like(plan_cls) if self.mode_shape_scorer_ignore_cls else plan_cls
        features = self.build_mode_shape_features(scorer_cls.float(), plan_reg.float())
        mu = self.mode_shape_scorer_mu.to(features.device)
        sd = self.mode_shape_scorer_sd.to(features.device)
        if features.shape[-1] != mu.numel():
            raise ValueError(
                f"Mode shape feature dim mismatch: got {features.shape[-1]}, expected {mu.numel()}"
            )
        self.mode_shape_scorer.to(features.device)
        self.mode_shape_scorer.eval()
        with torch.no_grad():
            shape_score = self.mode_shape_scorer((features - mu) / sd)
        return shape_score.to(plan_cls.dtype)

    def build_mode_shape_features(self, plan_cls, plan_reg):
        bs, mode, _, _ = plan_reg.shape
        zeros = torch.zeros_like(plan_reg[:, :, :1])
        delta = plan_reg - torch.cat([zeros, plan_reg[:, :, :-1]], dim=2)
        speed = torch.linalg.norm(delta, dim=-1)
        x = plan_reg[..., 0]
        y = plan_reg[..., 1]
        end_norm = torch.linalg.norm(plan_reg[:, :, -1], dim=-1, keepdim=True)
        path_len = speed.sum(dim=-1, keepdim=True)
        shape = torch.cat(
            [
                x[..., -1:],
                y[..., -1:],
                x.mean(dim=-1, keepdim=True),
                y.mean(dim=-1, keepdim=True),
                x.std(dim=-1, keepdim=True, unbiased=False),
                y.std(dim=-1, keepdim=True, unbiased=False),
                y[..., -1:].abs(),
                y.abs().mean(dim=-1, keepdim=True),
                y.abs().max(dim=-1, keepdim=True).values,
                end_norm,
                path_len,
                end_norm / path_len.clamp_min(1e-3),
                torch.atan2(delta[:, :, -1, 1], delta[:, :, -1, 0]).unsqueeze(-1),
                speed.mean(dim=-1, keepdim=True),
                speed.max(dim=-1, keepdim=True).values,
                speed.min(dim=-1, keepdim=True).values,
            ],
            dim=-1,
        )
        score = plan_cls.sigmoid()
        logit_center = plan_cls - plan_cls.mean(dim=-1, keepdim=True)
        score_center = score - score.mean(dim=-1, keepdim=True)
        logit_rank = plan_cls.argsort(dim=-1).argsort(dim=-1).float() / max(1, mode - 1)
        mode_scalar = (
            torch.arange(mode, device=plan_reg.device, dtype=plan_reg.dtype)
            .view(1, mode, 1)
            .expand(bs, -1, -1)
            / max(1, mode - 1)
        )
        mode_eye = torch.eye(mode, device=plan_reg.device, dtype=plan_reg.dtype)
        mode_eye = mode_eye.view(1, mode, mode).expand(bs, -1, -1)
        return torch.cat(
            [
                plan_reg.flatten(2),
                delta.flatten(2),
                speed,
                shape,
                plan_cls.unsqueeze(-1),
                score.unsqueeze(-1),
                logit_center.unsqueeze(-1),
                score_center.unsqueeze(-1),
                logit_rank.unsqueeze(-1),
                mode_scalar,
                mode_eye,
            ],
            dim=-1,
        )

    def rescore(
        self, 
        plan_cls,
        plan_reg, 
        motion_cls,
        motion_reg, 
        det_anchors,
        det_confidence,
        score_thresh=0.5,
        static_dis_thresh=0.5,
        dim_scale=1.1,
        num_motion_mode=1,
        offset=0.5,
    ):
        
        def cat_with_zero(traj):
            zeros = traj.new_zeros(traj.shape[:-2] + (1, 2))
            traj_cat = torch.cat([zeros, traj], dim=-2)
            return traj_cat
        
        def get_yaw(traj, start_yaw=np.pi/2):
            yaw = traj.new_zeros(traj.shape[:-1])
            yaw[..., 1:-1] = torch.atan2(
                traj[..., 2:, 1] - traj[..., :-2, 1],
                traj[..., 2:, 0] - traj[..., :-2, 0],
            )
            yaw[..., -1] = torch.atan2(
                traj[..., -1, 1] - traj[..., -2, 1],
                traj[..., -1, 0] - traj[..., -2, 0],
            )
            yaw[..., 0] = start_yaw
            # for static object, estimated future yaw would be unstable
            start = traj[..., 0, :]
            end = traj[..., -1, :]
            dist = torch.linalg.norm(end - start, dim=-1)
            mask = dist < static_dis_thresh
            start_yaw = yaw[..., 0].unsqueeze(-1)
            yaw = torch.where(
                mask.unsqueeze(-1),
                start_yaw,
                yaw,
            )
            return yaw.unsqueeze(-1)
        
        ## ego
        bs = plan_reg.shape[0]
        plan_reg_cat = cat_with_zero(plan_reg)
        ego_box = det_anchors.new_zeros(bs, self.ego_fut_mode, self.ego_fut_ts + 1, 7)
        ego_box[..., [X, Y]] = plan_reg_cat
        ego_box[..., [W, L, H]] = ego_box.new_tensor([4.08, 1.73, 1.56]) * dim_scale
        ego_box[..., [YAW]] = get_yaw(plan_reg_cat)

        ## motion
        motion_reg = motion_reg[..., :self.ego_fut_ts, :].cumsum(-2)
        motion_reg = cat_with_zero(motion_reg) + det_anchors[:, :, None, None, :2]
        _, motion_mode_idx = torch.topk(motion_cls, num_motion_mode, dim=-1)
        motion_mode_idx = motion_mode_idx[..., None, None].repeat(1, 1, 1, self.ego_fut_ts + 1, 2)
        motion_reg = torch.gather(motion_reg, 2, motion_mode_idx)

        motion_box = motion_reg.new_zeros(motion_reg.shape[:-1] + (7,))
        motion_box[..., [X, Y]] = motion_reg
        motion_box[..., [W, L, H]] = det_anchors[..., None, None, [W, L, H]].exp()
        box_yaw = torch.atan2(
            det_anchors[..., SIN_YAW],
            det_anchors[..., COS_YAW],
        )
        motion_box[..., [YAW]] = get_yaw(motion_reg, box_yaw.unsqueeze(-1))

        filter_mask = det_confidence < score_thresh
        motion_box[filter_mask] = 1e6

        ego_box = ego_box[..., 1:, :]
        motion_box = motion_box[..., 1:, :]

        bs, num_ego_mode, ts, _ = ego_box.shape
        bs, num_anchor, num_motion_mode, ts, _ = motion_box.shape
        ego_box = ego_box[:, None, None].repeat(1, num_anchor, num_motion_mode, 1, 1, 1).flatten(0, -2)
        motion_box = motion_box.unsqueeze(3).repeat(1, 1, 1, num_ego_mode, 1, 1).flatten(0, -2)

        ego_box[..., X] += offset * torch.cos(ego_box[..., YAW])
        ego_box[..., Y] += offset * torch.sin(ego_box[..., YAW])
        col = check_collision(ego_box, motion_box)
        col = col.reshape(bs, num_anchor, num_motion_mode, num_ego_mode, ts).permute(0, 3, 1, 2, 4)
        col = col.flatten(2, -1).any(dim=-1)
        all_col = col.all(dim=-1)
        col[all_col] = False # for case that all modes collide, no need to rescore
        score_offset = col.float() * -999
        plan_cls = plan_cls + score_offset
        return plan_cls



@BBOX_CODERS.register_module()
class V1HierarchicalPlanningDecoder(object):
    def __init__(
        self,
        ego_fut_ts,
        ego_fut_mode,
        use_rescore=False,
    ):
        super(V1HierarchicalPlanningDecoder, self).__init__()
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.use_rescore = use_rescore
    
    def decode(
        self, 
        det_output,
        motion_output,
        planning_output, 
        data,
    ):
        # import ipdb;ipdb.set_trace()
        # classification = planning_output['classification'][-1]
        prediction = planning_output['prediction'][-1]
        bs = prediction.shape[0]
        # classification = classification.reshape(bs, 3, self.ego_fut_mode)
        prediction = prediction.reshape(bs, self.ego_fut_ts, 2).cumsum(dim=-2)
        final_planning = prediction
        prediction = prediction[:,None,None,:,:].repeat(1,3,self.ego_fut_mode,1,1)
        classification = torch.zeros([bs,3,self.ego_fut_mode])
        classification[:,:,-1] = 1
        # classification, final_planning = self.select(det_output, motion_output, classification, prediction, data)
        anchor_queue = planning_output["anchor_queue"]
        anchor_queue = torch.stack(anchor_queue, dim=2)
        period = planning_output["period"]
        output = []
        for i, (cls, pred) in enumerate(zip(classification, prediction)):
            output.append(
                {
                    "planning_score": cls.sigmoid().cpu(),
                    "planning": pred.cpu(),
                    "final_planning": final_planning[i].cpu(),
                    "ego_period": period[i].cpu(),
                    "ego_anchor_queue": decode_box(anchor_queue[i]).cpu(),
                }
            )

        return output

    def select(
        self,
        det_output,
        motion_output,
        plan_cls,
        plan_reg,
        data,
    ):
        det_classification = det_output["classification"][-1].sigmoid()
        det_anchors = det_output["prediction"][-1]
        det_confidence = det_classification.max(dim=-1).values
        motion_cls = motion_output["classification"][-1].sigmoid()
        motion_reg = motion_output["prediction"][-1]
        
        # cmd select
        bs = motion_cls.shape[0]
        bs_indices = torch.arange(bs, device=motion_cls.device)
        cmd = data['gt_ego_fut_cmd'].argmax(dim=-1)
        plan_cls_full = plan_cls.detach().clone()
        plan_cls = plan_cls[bs_indices, cmd]
        plan_reg = plan_reg[bs_indices, cmd]

        # rescore
        if self.use_rescore:
            plan_cls = self.rescore(
                plan_cls,
                plan_reg, 
                motion_cls,
                motion_reg, 
                det_anchors,
                det_confidence,
            )
        plan_cls_full[bs_indices, cmd] = plan_cls
        mode_idx = plan_cls.argmax(dim=-1)
        final_planning = plan_reg[bs_indices, mode_idx]
        return plan_cls_full, final_planning
    @staticmethod
    def rescore(
        # self, 
        plan_cls,
        plan_reg, 
        motion_cls,
        motion_reg, 
        det_anchors,
        det_confidence,
        score_thresh=0.5,
        static_dis_thresh=0.5,
        dim_scale=1.1,
        num_motion_mode=1,
        offset=0.5,
        ego_fut_mode=6,
        ego_fut_ts=6,
    ):
        
        def cat_with_zero(traj):
            zeros = traj.new_zeros(traj.shape[:-2] + (1, 2))
            traj_cat = torch.cat([zeros, traj], dim=-2)
            return traj_cat
        
        def get_yaw(traj, start_yaw=np.pi/2):
            yaw = traj.new_zeros(traj.shape[:-1])
            yaw[..., 1:-1] = torch.atan2(
                traj[..., 2:, 1] - traj[..., :-2, 1],
                traj[..., 2:, 0] - traj[..., :-2, 0],
            )
            yaw[..., -1] = torch.atan2(
                traj[..., -1, 1] - traj[..., -2, 1],
                traj[..., -1, 0] - traj[..., -2, 0],
            )
            yaw[..., 0] = start_yaw
            # for static object, estimated future yaw would be unstable
            start = traj[..., 0, :]
            end = traj[..., -1, :]
            dist = torch.linalg.norm(end - start, dim=-1)
            mask = dist < static_dis_thresh
            start_yaw = yaw[..., 0].unsqueeze(-1)
            yaw = torch.where(
                mask.unsqueeze(-1),
                start_yaw,
                yaw,
            )
            return yaw.unsqueeze(-1)
        
        ## ego
        bs = plan_reg.shape[0]
        plan_reg_cat = cat_with_zero(plan_reg)
        ego_box = det_anchors.new_zeros(bs, ego_fut_mode, ego_fut_ts + 1, 7)
        ego_box[..., [X, Y]] = plan_reg_cat
        ego_box[..., [W, L, H]] = ego_box.new_tensor([4.08, 1.73, 1.56]) * dim_scale
        ego_box[..., [YAW]] = get_yaw(plan_reg_cat)

        ## motion
        motion_reg = motion_reg[..., :ego_fut_ts, :].cumsum(-2)
        motion_reg = cat_with_zero(motion_reg) + det_anchors[:, :, None, None, :2]
        _, motion_mode_idx = torch.topk(motion_cls, num_motion_mode, dim=-1)
        motion_mode_idx = motion_mode_idx[..., None, None].repeat(1, 1, 1, ego_fut_ts + 1, 2)
        motion_reg = torch.gather(motion_reg, 2, motion_mode_idx)

        motion_box = motion_reg.new_zeros(motion_reg.shape[:-1] + (7,))
        motion_box[..., [X, Y]] = motion_reg
        motion_box[..., [W, L, H]] = det_anchors[..., None, None, [W, L, H]].exp()
        box_yaw = torch.atan2(
            det_anchors[..., SIN_YAW],
            det_anchors[..., COS_YAW],
        )
        motion_box[..., [YAW]] = get_yaw(motion_reg, box_yaw.unsqueeze(-1))

        filter_mask = det_confidence < score_thresh
        motion_box[filter_mask] = 1e6

        ego_box = ego_box[..., 1:, :]
        motion_box = motion_box[..., 1:, :]

        bs, num_ego_mode, ts, _ = ego_box.shape
        bs, num_anchor, num_motion_mode, ts, _ = motion_box.shape
        ego_box = ego_box[:, None, None].repeat(1, num_anchor, num_motion_mode, 1, 1, 1).flatten(0, -2)
        motion_box = motion_box.unsqueeze(3).repeat(1, 1, 1, num_ego_mode, 1, 1).flatten(0, -2)

        ego_box[..., X] += offset * torch.cos(ego_box[..., YAW])
        ego_box[..., Y] += offset * torch.sin(ego_box[..., YAW])
        col = check_collision(ego_box, motion_box)
        col = col.reshape(bs, num_anchor, num_motion_mode, num_ego_mode, ts).permute(0, 3, 1, 2, 4)
        col = col.flatten(2, -1).any(dim=-1)
        all_col = col.all(dim=-1)
        col[all_col] = False # for case that all modes collide, no need to rescore
        score_offset = col.float() * -999
        # import ipdb;ipdb.set_trace() 
        plan_cls = plan_cls + score_offset
        return plan_cls



@BBOX_CODERS.register_module()
class V2HierarchicalPlanningDecoder(HierarchicalPlanningDecoder):

    def decode(
        self, 
        det_output,
        motion_output,
        planning_output, 
        data,
    ):
        classification = planning_output['classification'][-1] # bs, modal_mode
        prediction = planning_output['prediction'][-1] # bs,modal_mode,ego_fut_ts,2
        bs = classification.shape[0]
        classification = classification.reshape(bs,1,self.ego_fut_mode).repeat(1,3,1)
        prediction = prediction.reshape(bs,1,self.ego_fut_mode, self.ego_fut_ts, 2).cumsum(dim=-2).repeat(1,3,1,1,1)
        # classification: bs, 3, modal_mode
        # final_planning: bs, ego_fut_ts, 2
        classification, final_planning = self.select(det_output, motion_output, classification, prediction, data)
        anchor_queue = planning_output["anchor_queue"]
        anchor_queue = torch.stack(anchor_queue, dim=2)
        period = planning_output["period"]
        output = []
        for i, (cls, pred) in enumerate(zip(classification, prediction)):
            output.append(
                {
                    "planning_score": cls.sigmoid().cpu(),
                    "planning": pred.cpu(), # 3, modal_mode, ego_fut_ts, 2
                    "final_planning": final_planning[i].cpu(), # ego_fut_ts, 2
                    "ego_period": period[i].cpu(),
                    "ego_anchor_queue": decode_box(anchor_queue[i]).cpu(),
                }
            )

        return output

    def select(
        self,
        det_output,
        motion_output,
        plan_cls,
        plan_reg,
        data,
    ):
        det_classification = det_output["classification"][-1].sigmoid()
        det_anchors = det_output["prediction"][-1]
        det_confidence = det_classification.max(dim=-1).values
        motion_cls = motion_output["classification"][-1].sigmoid()
        motion_reg = motion_output["prediction"][-1]
        
        # cmd select
        bs = motion_cls.shape[0]
        bs_indices = torch.arange(bs, device=motion_cls.device)
        cmd = data['gt_ego_fut_cmd'].argmax(dim=-1)
        plan_cls_full = plan_cls.detach().clone()
        plan_cls = plan_cls[bs_indices, cmd]
        plan_reg = plan_reg[bs_indices, cmd]

        # rescore
        if self.use_rescore:
            plan_cls = self.rescore(
                plan_cls,
                plan_reg, 
                motion_cls,
                motion_reg, 
                det_anchors,
                det_confidence,
            )
        plan_cls_full[bs_indices, cmd] = plan_cls
        mode_idx = plan_cls.argmax(dim=-1)
        final_planning = plan_reg[bs_indices, mode_idx]
        return plan_cls_full, final_planning


def check_collision(boxes1, boxes2):
    '''
        A rough check for collision detection: 
            check if any corner point of boxes1 is inside boxes2 and vice versa.
        
        boxes1: tensor with shape [N, 7], [x, y, z, w, l, h, yaw]
        boxes2: tensor with shape [N, 7]
    '''
    col_1 = corners_in_box(boxes1.clone(), boxes2.clone())
    col_2 = corners_in_box(boxes2.clone(), boxes1.clone())
    collision = torch.logical_or(col_1, col_2)

    return collision

def corners_in_box(boxes1, boxes2):
    if  boxes1.shape[0] == 0 or boxes2.shape[0] == 0:
        return False

    boxes1_yaw = boxes1[:, 6].clone()
    boxes1_loc = boxes1[:, :3].clone()
    cos_yaw = torch.cos(-boxes1_yaw)
    sin_yaw = torch.sin(-boxes1_yaw)
    rot_mat_T = torch.stack(
        [
            torch.stack([cos_yaw, sin_yaw]),
            torch.stack([-sin_yaw, cos_yaw]),
        ]
    )
    # translate and rotate boxes
    boxes1[:, :3] = boxes1[:, :3] - boxes1_loc
    boxes1[:, :2] = torch.einsum('ij,jki->ik', boxes1[:, :2], rot_mat_T)
    boxes1[:, 6] = boxes1[:, 6] - boxes1_yaw

    boxes2[:, :3] = boxes2[:, :3] - boxes1_loc
    boxes2[:, :2] = torch.einsum('ij,jki->ik', boxes2[:, :2], rot_mat_T)
    boxes2[:, 6] = boxes2[:, 6] - boxes1_yaw

    corners_box2 = box3d_to_corners_torch(boxes2)[:, [0, 3, 7, 4], :2]
    H = boxes1[:, [3]]
    W = boxes1[:, [4]]

    collision = torch.logical_and(
        torch.logical_and(corners_box2[..., 0] <= H / 2, corners_box2[..., 0] >= -H / 2),
        torch.logical_and(corners_box2[..., 1] <= W / 2, corners_box2[..., 1] >= -W / 2),
    )
    collision = collision.any(dim=-1)

    return collision

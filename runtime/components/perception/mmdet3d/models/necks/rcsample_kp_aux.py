from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import force_fp32
from torch.cuda.amp.autocast_mode import autocast

from ..builder import NECKS
from .keypoint_cross_attention import KeypointCrossAttention
from .rcsample import RCSample


@NECKS.register_module()
class RCSampleKeypointAux(RCSample):
    def __init__(
        self,
        aux_token_dim: int,
        aux_embed_dim: int = 256,
        aux_token_hidden_dim: int = 256,
        aux_num_heads: int = 8,
        aux_heatmap_channels: int = 64,
        aux_max_detections: int = 20,
        depth_residual_scale: float = 0.05,
        fg_residual_scale: float = 0.20,
        context_residual_scale: float = 0.10,
        temporal_token_start: int = 54,
        velocity_guard_min: float = 0.25,
        velocity_guard_motion_scale: float = 0.50,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.aux_token_dim = int(aux_token_dim)
        self.aux_embed_dim = int(aux_embed_dim)
        self.aux_max_detections = int(aux_max_detections)
        self.depth_residual_scale = float(depth_residual_scale)
        self.fg_residual_scale = float(fg_residual_scale)
        self.context_residual_scale = float(context_residual_scale)
        self.temporal_token_start = int(temporal_token_start)
        self.velocity_guard_min = float(velocity_guard_min)
        self.velocity_guard_motion_scale = float(velocity_guard_motion_scale)

        final_img_channels = self.ins_channels[-1]
        self.aux_heatmap_proj = nn.Sequential(
            nn.Conv2d(1, aux_heatmap_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(aux_heatmap_channels, final_img_channels, kernel_size=3, padding=1),
        )
        self.aux_keypoint_cross_attention = KeypointCrossAttention(
            query_channels=final_img_channels,
            token_dim=aux_token_dim,
            embed_dim=aux_embed_dim,
            token_hidden_dim=aux_token_hidden_dim,
            num_heads=aux_num_heads,
        )
        self.aux_feature_proj = nn.Conv2d(aux_embed_dim, final_img_channels, kernel_size=1)
        self.aux_context_head = nn.Sequential(
            nn.Conv2d(aux_embed_dim, aux_embed_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(aux_embed_dim, self.out_channels, kernel_size=1),
        )
        self.aux_depth_head = nn.Sequential(
            nn.Conv2d(final_img_channels, final_img_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(final_img_channels // 2, self.D, kernel_size=1),
        )
        self.aux_fg_head = nn.Sequential(
            nn.Conv2d(final_img_channels, final_img_channels // 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(final_img_channels // 4, 1, kernel_size=1),
        )

        nn.init.constant_(self.aux_depth_head[-1].weight, 0.0)
        nn.init.constant_(self.aux_depth_head[-1].bias, 0.0)
        nn.init.constant_(self.aux_fg_head[-1].weight, 0.0)
        nn.init.constant_(self.aux_fg_head[-1].bias, 0.0)
        nn.init.constant_(self.aux_context_head[-1].weight, 0.0)
        nn.init.constant_(self.aux_context_head[-1].bias, 0.0)
        nn.init.constant_(self.aux_heatmap_proj[0].bias, 0.0)
        nn.init.constant_(self.aux_heatmap_proj[-1].weight, 0.0)
        nn.init.constant_(self.aux_heatmap_proj[-1].bias, 0.0)

    def _inverse_small(self, matrix: torch.Tensor) -> torch.Tensor:
        return torch.inverse(matrix.float().cpu()).to(device=matrix.device, dtype=matrix.dtype)

    @force_fp32()
    def get_sample_coor(self, coor, sensor2ego, ego2global, cam2imgs, post_rots, post_trans, bda, bda_paste=None):
        B, N, _, _ = sensor2ego.shape
        coor = coor.unsqueeze(-1)
        if bda_paste is not None:
            coor = self._inverse_small(bda_paste).view(B, 1, 1, 3, 3).matmul(coor)
        coor = self._inverse_small(bda).view(B, 1, 1, 3, 3).matmul(coor)
        coor = coor.unsqueeze(1).expand(-1, N, -1, -1, -1, -1)
        coor = coor - sensor2ego[:, :, :3, 3].view(B, N, 1, 1, 3, 1)
        sensor2ego_rot_inv = self._inverse_small(sensor2ego[:, :, :3, :3])
        coor = cam2imgs.matmul(sensor2ego_rot_inv).view(B, N, 1, 1, 3, 3).matmul(coor)
        coor[..., :2, :] /= coor[..., 2:3, :]
        coor = post_rots.view(B, N, 1, 1, 3, 3).matmul(coor)
        coor = coor + post_trans.view(B, N, 1, 1, 3, 1)
        coor = coor.squeeze(-1)
        coor[..., :2] /= self.downsamples[-1]
        coor[..., 2] = (coor[..., 2] - self.grid_config["depth"][0]) / self.grid_config["depth"][-1]
        coor = torch.stack([coor[..., 0], coor[..., 2]], dim=-1)
        return coor

    @autocast(False)
    def get_lidar_coors(self, sensor2ego, ego2global, cam2imgs, post_rots, post_trans, bda, bda_paste=None):
        B, N, _, _ = sensor2ego.shape
        coors = []
        post_rots_inv = self._inverse_small(post_rots)
        cam2imgs_inv = self._inverse_small(cam2imgs)
        for i in range(len(self.frustums)):
            points = self.frustums[i].to(sensor2ego) - post_trans.view(B, N, 1, 1, 1, 3)
            points = post_rots_inv.view(B, N, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1))

            points = torch.cat((points[..., :2, :] * points[..., 2:3, :], points[..., 2:3, :]), 5)
            combine = sensor2ego[:, :, :3, :3].matmul(cam2imgs_inv)
            points = combine.view(B, N, 1, 1, 1, 3, 3).matmul(points).squeeze(-1)
            points += sensor2ego[:, :, :3, 3].view(B, N, 1, 1, 1, 3)
            points = bda.view(B, 1, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1)).squeeze(-1)
            if bda_paste is not None:
                points = bda_paste[0].view(B, 1, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1)).squeeze(-1)
            coors.append(points)
        return coors

    def _compute_velocity_guard(self, aux_tokens: torch.Tensor, aux_valid_mask: torch.Tensor) -> torch.Tensor:
        batch = aux_tokens.shape[0]
        temporal_end = self.temporal_token_start + 17
        if aux_tokens.shape[-1] < temporal_end:
            return aux_tokens.new_ones((batch, 1, 1, 1))

        temporal = aux_tokens[..., self.temporal_token_start:temporal_end]
        valid = aux_valid_mask.float()
        denom = valid.sum(dim=1).clamp_min(1.0)

        has_prev = temporal[..., 0].clamp(0.0, 1.0)
        quality = temporal[..., 1].clamp(0.0, 1.0)
        center_velocity = torch.linalg.norm(temporal[..., 8:10], dim=-1)
        size_velocity = torch.linalg.norm(temporal[..., 12:14], dim=-1)
        keypoint_velocity = temporal[..., 15].abs()
        max_keypoint_jump = temporal[..., 16].abs()

        motion = center_velocity + 0.5 * size_velocity + 0.5 * keypoint_velocity + 0.25 * max_keypoint_jump
        motion_gate = torch.exp(-self.velocity_guard_motion_scale * motion)
        token_gate = has_prev * quality * motion_gate * valid
        batch_gate = token_gate.sum(dim=1) / denom
        batch_gate = self.velocity_guard_min + (1.0 - self.velocity_guard_min) * batch_gate
        return batch_gate.view(batch, 1, 1, 1).clamp(self.velocity_guard_min, 1.0)

    def _apply_aux_fusion(
        self,
        depth_feat: torch.Tensor,
        context: torch.Tensor,
        depth_logits: torch.Tensor,
        fg_logits: torch.Tensor,
        aux_heatmap: torch.Tensor | None,
        aux_tokens: torch.Tensor | None,
        aux_valid_mask: torch.Tensor | None,
    ):
        if aux_heatmap is None or aux_tokens is None or aux_valid_mask is None:
            return depth_logits, fg_logits, context

        batch, _, height, width = depth_feat.shape
        token_count = aux_tokens.shape[2]
        aux_heatmap = aux_heatmap.reshape(batch, 1, aux_heatmap.shape[-2], aux_heatmap.shape[-1]).to(depth_feat)
        aux_tokens = aux_tokens.reshape(batch, token_count, aux_tokens.shape[-1]).to(depth_feat)
        aux_valid_mask = aux_valid_mask.reshape(batch, token_count).to(dtype=torch.bool, device=depth_feat.device)
        velocity_guard = self._compute_velocity_guard(aux_tokens, aux_valid_mask)

        if aux_heatmap.shape[-2:] != (height, width):
            aux_heatmap = F.interpolate(aux_heatmap, size=(height, width), mode="bilinear", align_corners=False)

        depth_feat_enhanced = depth_feat + self.aux_heatmap_proj(aux_heatmap)
        attn_out_map, _ = self.aux_keypoint_cross_attention(
            spatial_features=depth_feat_enhanced,
            keypoint_tokens=aux_tokens,
            valid_mask=aux_valid_mask,
        )

        residual_feat = self.aux_feature_proj(attn_out_map)
        delta_depth = self.aux_depth_head(residual_feat)
        delta_fg = self.aux_fg_head(residual_feat)
        delta_context = self.aux_context_head(attn_out_map)

        depth_fg_guard = 0.5 + 0.5 * velocity_guard
        depth_logits = depth_logits + self.depth_residual_scale * depth_fg_guard * delta_depth
        fg_logits = fg_logits + self.fg_residual_scale * depth_fg_guard * delta_fg
        context = context + self.context_residual_scale * velocity_guard * delta_context
        return depth_logits, fg_logits, context

    @force_fp32()
    @autocast(False)
    def forward(self, input, frame_id):
        (
            x,
            sensor2ego,
            ego2global,
            cam2imgs,
            post_rots,
            post_trans,
            bda,
            mlp_input,
            prev_data,
            bda_paste,
            aux_heatmap,
            aux_tokens,
            aux_valid_mask,
        ) = input[:13]

        depths = []
        fgs = []
        B, N, C, H, W = x[0].shape
        depth_input = x[0].view(B * N, C, H, W).float()
        depth, context, depth_feat = self.depth_net(depth_input, mlp_input)
        depths.append(depth[:, : self.D])
        fgs.append(depth[:, self.D :])

        for i in range(1, self.scale_num):
            B, N, C, H, W = x[i].shape
            img_feat = x[i].view(B * N, C, H, W).float()
            context = F.interpolate(context, scale_factor=2, mode="bilinear")
            context += self.context_convs[i - 1](img_feat)
            depth_feat = F.interpolate(depth_feat, scale_factor=2, mode="bilinear")
            depth_feat = self.depth_upconvs[i - 1](depth_feat) + img_feat
            depth = self.depth_convs[i - 1](depth_feat)
            depths.append(depth[:, : self.D])
            fgs.append(depth[:, self.D :])

        depths[-1], fgs[-1], context = self._apply_aux_fusion(
            depth_feat,
            context,
            depths[-1],
            fgs[-1],
            aux_heatmap,
            aux_tokens,
            aux_valid_mask,
        )

        depth_weight = torch.where(
            depths[-1].softmax(1) >= 1 / self.D,
            depths[-1].sigmoid(),
            torch.zeros_like(depths[-1]),
        )
        fg_weight = fgs[-1].sigmoid()
        if self.keep_threshold is not None:
            fg_weight = fg_weight >= self.keep_threshold
        context_weight = depth_weight * fg_weight
        frustum_feat = torch.matmul(
            context_weight.permute(0, 3, 1, 2),
            context.permute(0, 3, 2, 1),
        ).permute(0, 3, 2, 1).contiguous()
        _, C, D, W = frustum_feat.shape
        h, w, _ = self.bev_coor.shape

        if prev_data is None:
            bev_coor = self.bev_coor.clone().to(frustum_feat).unsqueeze(0).expand(B, -1, -1, -1)
            bev_coor = self.get_sample_coor(bev_coor, sensor2ego, ego2global, cam2imgs, post_rots, post_trans, bda)
            norm_bev_coor = bev_coor.view(B * N, h, w, 2)
            norm_bev_coor[..., 0] = norm_bev_coor[..., 0] / W * 2 - 1
            norm_bev_coor[..., 1] = norm_bev_coor[..., 1] / D * 2 - 1
            bev_feat = F.grid_sample(frustum_feat.view(B * N, C, D, W), norm_bev_coor)
            bev_feat = bev_feat.view(B, N, self.out_channels, h, w).sum(1)
        else:
            bev_feat_list = []
            for i in range(len(prev_data)):
                bev_coor = self.bev_coor.clone().to(frustum_feat).unsqueeze(0).expand(B, -1, -1, -1)
                bev_coor = self.get_sample_coor(
                    bev_coor,
                    sensor2ego,
                    ego2global,
                    cam2imgs,
                    post_rots,
                    post_trans,
                    bda,
                    bda_paste[i],
                )
                norm_bev_coor = bev_coor.view(B * N, h, w, 2)
                norm_bev_coor[..., 0] = norm_bev_coor[..., 0] / W * 2 - 1
                norm_bev_coor[..., 1] = norm_bev_coor[..., 1] / D * 2 - 1
                bev_feat = (
                    F.grid_sample(frustum_feat.view(B * N, C, D, W), norm_bev_coor)
                    .view(B, N, self.out_channels, h, w)
                    .sum(1)
                )

                if prev_data[i]:
                    frustum_feat_prev = prev_data[i]["frustum_feats"][frame_id].cuda()
                    transform_prev = prev_data[i]["transforms"][frame_id]
                    if frustum_feat_prev is not None:
                        bev_coor = self.bev_coor.clone().to(frustum_feat).unsqueeze(0).expand(B, -1, -1, -1)
                        bev_coor_prev = self.get_sample_coor(bev_coor, *transform_prev, bda_paste[i])
                        norm_bev_coor_prev = bev_coor_prev.view(B * N, h, w, 2)
                        norm_bev_coor_prev[..., 0] = norm_bev_coor_prev[..., 0] / W * 2 - 1
                        norm_bev_coor_prev[..., 1] = norm_bev_coor_prev[..., 1] / D * 2 - 1
                        bev_feat += (
                            F.grid_sample(frustum_feat_prev.view(B * N, C, D, W), norm_bev_coor_prev)
                            .view(B, N, self.out_channels, h, w)
                            .sum(1)
                        )
                bev_feat_list.append(bev_feat)
            bev_feat = torch.cat(bev_feat_list, dim=0)
        coors = None

        if bev_feat.requires_grad:
            coors = self.get_lidar_coors(*input[1:7], bda_paste=bda_paste)

        curr_data = dict(
            depths=depths,
            fgs=fgs,
            coors=coors,
            frustum_feat=frustum_feat,
            transform=(sensor2ego, ego2global, cam2imgs, post_rots, post_trans, bda),
        )
        return bev_feat, curr_data

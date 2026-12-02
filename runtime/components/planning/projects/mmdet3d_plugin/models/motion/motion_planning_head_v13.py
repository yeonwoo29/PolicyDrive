from typing import List, Optional, Tuple, Union
import warnings
import copy
import time

import numpy as np
import cv2
import torch
import torch.nn as nn

from mmcv.utils import build_from_cfg
from mmcv.cnn import Linear, bias_init_with_prob
from mmcv.runner import BaseModule, force_fp32
from mmcv.cnn.bricks.registry import (
    ATTENTION,
    PLUGIN_LAYERS,
    POSITIONAL_ENCODING,
    FEEDFORWARD_NETWORK,
    NORM_LAYERS,
)
from mmdet.core import reduce_mean
from mmdet.models import HEADS
from mmdet.core.bbox.builder import BBOX_SAMPLERS, BBOX_CODERS
from mmdet.models import build_loss

from projects.mmdet3d_plugin.datasets.utils import box3d_to_corners
from projects.mmdet3d_plugin.core.box3d import *
from mmdet.core.bbox.builder import BBOX_SAMPLERS
from ..attention import gen_sineembed_for_position
from ..blocks import linear_relu_ln
from ..instance_bank import topk
from diffusers.schedulers import DDIMScheduler
try:
    from projects.mmdet3d_plugin.ops import deformable_aggregation_function as DAF
except:
    DAF = None
from projects.mmdet3d_plugin.models.motion.modules.conditional_unet1d import ConditionalUnet1D, SinusoidalPosEmb
from projects.mmdet3d_plugin.models.motion.command_utils import (
    get_command_mode,
    is_forced_command_mode,
    one_hot_command,
    resolve_planning_command,
)
import torch.nn.functional as F


class TrajSparsePoint3DKeyPointsGenerator(BaseModule): 
    def __init__(
        self,
        embed_dims: int = 256,
        num_sample: int = 20,
        num_learnable_pts: int = 0,
        fix_height: Tuple = (0,),
        ground_height: int = 0,
    ):
        super(TrajSparsePoint3DKeyPointsGenerator, self).__init__()
        self.embed_dims = embed_dims
        self.num_sample = num_sample
        self.num_learnable_pts = num_learnable_pts
        self.num_pts = num_sample * len(fix_height) * num_learnable_pts
        # if self.num_learnable_pts > 0:
        #     self.learnable_fc = Linear(self.embed_dims, self.num_pts * 2)

        self.fix_height = np.array(fix_height)
        self.ground_height = ground_height

    # def init_weight(self):
    #     if self.num_learnable_pts > 0:
    #         xavier_init(self.learnable_fc, distribution="uniform", bias=0.0)

    def forward(
        self,
        anchor,
        instance_feature=None,
        T_cur2temp_list=None,
        cur_timestamp=None,
        temp_timestamps=None,
    ):
        # import ipdb; ipdb.set_trace()
        # assert self.num_learnable_pts > 0, 'No learnable pts'
        bs, num_anchor, _ = anchor.shape
        key_points = anchor.view(bs, num_anchor, self.num_sample, -1)
        offset = torch.zeros([bs, num_anchor, self.num_sample, len(self.fix_height), 1, 2],device=anchor.device, dtype=anchor.dtype)
      
        key_points = offset + key_points[..., None, None, :]
        key_points = torch.cat(
            [
                key_points,
                key_points.new_full(key_points.shape[:-1]+(1,), fill_value=self.ground_height),
            ],
            dim=-1,
        )
        fix_height = key_points.new_tensor(self.fix_height)
        height_offset = key_points.new_zeros([len(fix_height), 2])
        height_offset = torch.cat([height_offset, fix_height[:,None]], dim=-1)
        key_points = key_points + height_offset[None, None, None, :, None]
        key_points = key_points.flatten(2, 4)
        if (
            cur_timestamp is None
            or temp_timestamps is None
            or T_cur2temp_list is None
            or len(temp_timestamps) == 0
        ):
            return key_points

        temp_key_points_list = []
        for i, t_time in enumerate(temp_timestamps):
            temp_key_points = key_points
            T_cur2temp = T_cur2temp_list[i].to(dtype=key_points.dtype)
            temp_key_points = (
                T_cur2temp[:, None, None, :3]
                @ torch.cat(
                    [
                        temp_key_points,
                        torch.ones_like(temp_key_points[..., :1]),
                    ],
                    dim=-1,
                ).unsqueeze(-1)
            )
            temp_key_points = temp_key_points.squeeze(-1)
            temp_key_points_list.append(temp_key_points)
        return key_points, temp_key_points_list

    # @staticmethod
    def anchor_projection(
        self,
        anchor,
        T_src2dst_list,
        src_timestamp=None,
        dst_timestamps=None,
        time_intervals=None,
    ):
        dst_anchors = []
        for i in range(len(T_src2dst_list)):
            dst_anchor = anchor.clone()
            bs, num_anchor, _ = anchor.shape
            dst_anchor = dst_anchor.reshape(bs, num_anchor, self.num_sample, -1).flatten(1, 2)
            T_src2dst = torch.unsqueeze(
                T_src2dst_list[i].to(dtype=anchor.dtype), dim=1
            )

            dst_anchor = (
                torch.matmul(
                    T_src2dst[..., :2, :2], dst_anchor[..., None]
                ).squeeze(dim=-1)
                + T_src2dst[..., :2, 3]
            )

            dst_anchor = dst_anchor.reshape(bs, num_anchor, self.num_sample, -1).flatten(2, 3)
            dst_anchors.append(dst_anchor)
        return dst_anchors

@HEADS.register_module()
class V13MotionPlanningHead(BaseModule):
    def __init__(
        self,
        fut_ts=12,
        fut_mode=6,
        ego_fut_ts=6,
        ego_fut_mode=3,
        if_init_timemlp=True,
        motion_anchor=None,
        plan_anchor=None,
        rl_anchor_selector=None,
        detach_rl_anchor_for_diffusion=False,
        rl_anchor_train_use_selected=True,
        rl_anchor_cls_bias_weight=0.0,
        rl_anchor_cls_bias_clip=2.0,
        rl_anchor_cls_obstacle_bias_weight=0.0,
        rl_anchor_select_all_commands_test=False,
        diffusion_cls_target_source="anchor",
        rl_policy_context_enable=False,
        rl_policy_context_hidden_dims=64,
        rl_policy_context_num_behavior=7,
        rl_policy_context_command_loss_weight=0.0,
        rl_policy_context_behavior_loss_weight=0.0,
        rl_policy_context_use_pred_cmd_train=False,
        rl_policy_context_soft_command_test=True,
        rl_policy_context_command_temperature=1.0,
        rl_policy_context_command_source="policy",
        rl_policy_context_command_linear_path=None,
        rl_policy_context_require_pred_cmd=False,
        behavior_policy_enable=False,
        behavior_num_classes=7,
        behavior_hidden_dims=128,
        behavior_loss_weight=0.0,
        behavior_loss_class_weight=None,
        behavior_ignore_index=-1,
        behavior_detach_context=True,
        behavior_use_ego_status=True,
        policy_cmd_fixed_mlp_calib_enable=False,
        policy_cmd_fixed_mlp_calib_path=None,
        policy_cmd_fixed_mlp_calib_replace=True,
        policy_behavior_fixed_mlp_calib_enable=False,
        policy_behavior_fixed_mlp_calib_path=None,
        policy_behavior_fixed_mlp_calib_replace=True,
        use_plan_anchor_fulltraj_query=False,
        plan_anchor_fulltraj_scale=1.0,
        plan_anchor_fulltraj_zero_init=True,
        embed_dims=256,
        decouple_attn=False,
        instance_queue=None,
        interact_operation_order=None,
        diff_operation_order=None,
        temp_graph_model=None,
        graph_model=None,
        cross_graph_model=None,
        self_attn_model=None,
        mode_cross_graph_model=None,
        norm_layer=None,
        ffn=None,
        refine_layer=None,
        diff_refine_layer=None,
        traj_pooler_layer=None,
        modulation_layer=None,
        motion_sampler=None,
        motion_loss_cls=None,
        motion_loss_reg=None,
        planning_sampler=None,
        plan_loss_cls=None,
        plan_loss_reg=None,
        plan_loss_status=None,
        motion_decoder=None,
        planning_decoder=None,
        num_det=50,
        num_map=10,
    ):
        super(V13MotionPlanningHead, self).__init__()
        self.fut_ts = fut_ts
        self.fut_mode = fut_mode
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode

        self.decouple_attn = decouple_attn
        self.interact_operation_order = interact_operation_order
        self.diff_operation_order = diff_operation_order
        self.if_init_timemlp = if_init_timemlp
        self.detach_rl_anchor_for_diffusion = detach_rl_anchor_for_diffusion
        self.rl_anchor_train_use_selected = rl_anchor_train_use_selected
        self.rl_anchor_cls_bias_weight = rl_anchor_cls_bias_weight
        self.rl_anchor_cls_bias_clip = rl_anchor_cls_bias_clip
        self.rl_anchor_cls_obstacle_bias_weight = rl_anchor_cls_obstacle_bias_weight
        self.rl_anchor_select_all_commands_test = bool(rl_anchor_select_all_commands_test)
        self.diffusion_cls_target_source = diffusion_cls_target_source
        if self.diffusion_cls_target_source not in ("anchor", "prediction"):
            raise ValueError(
                "diffusion_cls_target_source must be 'anchor' or 'prediction'"
            )
        self.rl_policy_context_enable = bool(rl_policy_context_enable)
        self.rl_policy_context_num_behavior = int(rl_policy_context_num_behavior)
        self.rl_policy_context_command_loss_weight = float(
            rl_policy_context_command_loss_weight
        )
        self.rl_policy_context_behavior_loss_weight = float(
            rl_policy_context_behavior_loss_weight
        )
        self.rl_policy_context_use_pred_cmd_train = bool(
            rl_policy_context_use_pred_cmd_train
        )
        self.rl_policy_context_soft_command_test = bool(
            rl_policy_context_soft_command_test
        )
        self.rl_policy_context_command_temperature = float(
            rl_policy_context_command_temperature
        )
        if self.rl_policy_context_command_temperature <= 0:
            raise ValueError("rl_policy_context_command_temperature must be positive")
        self.rl_policy_context_command_source = str(
            rl_policy_context_command_source
        )
        self.rl_policy_context_command_linear_path = (
            rl_policy_context_command_linear_path
        )
        self.rl_policy_context_require_pred_cmd = bool(
            rl_policy_context_require_pred_cmd
        )
        if self.rl_policy_context_command_source not in ("policy", "ego_status_linear"):
            raise ValueError(
                "rl_policy_context_command_source must be 'policy' or "
                "'ego_status_linear'"
            )
        self.behavior_policy_enable = bool(behavior_policy_enable)
        self.behavior_num_classes = int(behavior_num_classes)
        self.behavior_loss_weight = float(behavior_loss_weight)
        self.behavior_ignore_index = int(behavior_ignore_index)
        self.behavior_detach_context = bool(behavior_detach_context)
        self.behavior_use_ego_status = bool(behavior_use_ego_status)
        self.policy_cmd_fixed_mlp_calib_enable = bool(
            policy_cmd_fixed_mlp_calib_enable
        )
        self.policy_cmd_fixed_mlp_calib_replace = bool(
            policy_cmd_fixed_mlp_calib_replace
        )
        self.policy_behavior_fixed_mlp_calib_enable = bool(
            policy_behavior_fixed_mlp_calib_enable
        )
        self.policy_behavior_fixed_mlp_calib_replace = bool(
            policy_behavior_fixed_mlp_calib_replace
        )
        self._latest_policy_fixed_mlp_extras = {}
        self.use_plan_anchor_fulltraj_query = bool(use_plan_anchor_fulltraj_query)
        self.plan_anchor_fulltraj_scale = float(plan_anchor_fulltraj_scale)
        # =========== build modules ===========
        def build(cfg, registry):
            if cfg is None:
                return None
            return build_from_cfg(cfg, registry)
        
        self.instance_queue = build(instance_queue, PLUGIN_LAYERS)
        self.motion_sampler = build(motion_sampler, BBOX_SAMPLERS)
        self.planning_sampler = build(planning_sampler, BBOX_SAMPLERS)
        self.motion_decoder = build(motion_decoder, BBOX_CODERS)
        self.planning_decoder = build(planning_decoder, BBOX_CODERS)
        self.op_config_map = {
            "temp_gnn": [temp_graph_model, ATTENTION],
            "gnn": [graph_model, ATTENTION],
            "cross_gnn": [cross_graph_model, ATTENTION],
            # "mode_cross_gnn": [mode_cross_graph_model, ATTENTION],
            "norm": [norm_layer, NORM_LAYERS],
            "ffn": [ffn, FEEDFORWARD_NETWORK],
            "refine": [refine_layer, PLUGIN_LAYERS],
            "agent_cross_gnn": [graph_model, ATTENTION],
            "map_cross_gnn": [cross_graph_model, ATTENTION],
            "anchor_cross_gnn": [cross_graph_model, ATTENTION],
            "diff_refine": [diff_refine_layer, PLUGIN_LAYERS],
            "traj_pooler": [traj_pooler_layer, PLUGIN_LAYERS],
            "modulation": [modulation_layer, PLUGIN_LAYERS],
            "self_attn": [self_attn_model, ATTENTION],
        }
        self.interact_layers = nn.ModuleList(
            [
                build(*self.op_config_map.get(op, [None, None]))
                for op in self.interact_operation_order
            ]
        )
        self.diff_layers = nn.ModuleList(
            [
                build(*self.op_config_map.get(op, [None, None]))
                for op in self.diff_operation_order
            ]
        )
        self.embed_dims = embed_dims
        behavior_input_dim = self.embed_dims * 3
        if self.behavior_use_ego_status:
            behavior_input_dim += 10
        if self.behavior_policy_enable:
            self.behavior_context_encoder = nn.Sequential(
                nn.Linear(behavior_input_dim, behavior_hidden_dims),
                nn.LayerNorm(behavior_hidden_dims),
                nn.ReLU(inplace=True),
            )
            self.policy_behavior_head = nn.Sequential(
                nn.LayerNorm(behavior_hidden_dims),
                nn.Linear(behavior_hidden_dims, behavior_hidden_dims),
                nn.ReLU(inplace=True),
                nn.Dropout(0.0),
                nn.Linear(behavior_hidden_dims, self.behavior_num_classes),
            )
        else:
            self.behavior_context_encoder = None
            self.policy_behavior_head = None
        if behavior_loss_class_weight is None:
            behavior_loss_class_weight = torch.empty(0, dtype=torch.float32)
        else:
            behavior_loss_class_weight = torch.tensor(
                behavior_loss_class_weight, dtype=torch.float32
            )
        self.register_buffer(
            "behavior_loss_class_weight_tensor",
            behavior_loss_class_weight,
            persistent=False,
        )
        self._register_policy_fixed_mlp_calib(
            "policy_cmd_fixed_mlp_calib",
            policy_cmd_fixed_mlp_calib_path,
            self.policy_cmd_fixed_mlp_calib_enable,
            3,
        )
        self._register_policy_fixed_mlp_calib(
            "policy_behavior_fixed_mlp_calib",
            policy_behavior_fixed_mlp_calib_path,
            self.policy_behavior_fixed_mlp_calib_enable,
            self.behavior_num_classes,
        )

        if self.decouple_attn:
            self.fc_before = nn.Linear(
                self.embed_dims, self.embed_dims * 2, bias=False
            )
            self.fc_after = nn.Linear(
                self.embed_dims * 2, self.embed_dims, bias=False
            )
        else:
            self.fc_before = nn.Identity()
            self.fc_after = nn.Identity()

        self.motion_loss_cls = build_loss(motion_loss_cls)
        self.motion_loss_reg = build_loss(motion_loss_reg)
        self.plan_loss_cls = build_loss(plan_loss_cls)
        self.plan_loss_reg = build_loss(plan_loss_reg)
        self.plan_loss_status = build_loss(plan_loss_status)

        # motion init
        motion_anchor = np.load(motion_anchor)
        self.motion_anchor = nn.Parameter(
            torch.tensor(motion_anchor, dtype=torch.float32),
            requires_grad=False,
        )
        self.motion_anchor_encoder = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 1),
            Linear(embed_dims, embed_dims),
        )

        # plan anchor init
        plan_anchor = np.load(plan_anchor)
        self.plan_anchor = nn.Parameter(
            torch.tensor(plan_anchor, dtype=torch.float32),
            requires_grad=False,
        )
        self.plan_anchor_encoder = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 1),
            Linear(embed_dims, embed_dims),
        )
        if self.use_plan_anchor_fulltraj_query:
            self.plan_anchor_fulltraj_encoder = nn.Sequential(
                nn.Linear(ego_fut_ts * 2, embed_dims),
                nn.LayerNorm(embed_dims),
                nn.ReLU(inplace=True),
                nn.Linear(embed_dims, embed_dims),
            )
            if plan_anchor_fulltraj_zero_init:
                nn.init.zeros_(self.plan_anchor_fulltraj_encoder[-1].weight)
                nn.init.zeros_(self.plan_anchor_fulltraj_encoder[-1].bias)
        else:
            self.plan_anchor_fulltraj_encoder = None
        self.rl_anchor_selector = build(rl_anchor_selector, PLUGIN_LAYERS)
        if self.rl_policy_context_enable:
            self.rl_policy_context_norm = nn.LayerNorm(embed_dims)
            self.rl_policy_command_head = nn.Sequential(
                nn.Linear(embed_dims, rl_policy_context_hidden_dims),
                nn.ReLU(inplace=True),
                nn.Linear(rl_policy_context_hidden_dims, 3),
            )
            self.rl_policy_behavior_head = nn.Sequential(
                nn.Linear(embed_dims, rl_policy_context_hidden_dims),
                nn.ReLU(inplace=True),
                nn.Linear(
                    rl_policy_context_hidden_dims,
                    self.rl_policy_context_num_behavior,
                ),
            )
        else:
            self.rl_policy_context_norm = None
            self.rl_policy_command_head = None
            self.rl_policy_behavior_head = None

        # # plan traj anchor init
        # self.plan_traj_pos_encoder = nn.Sequential(
        #     *linear_relu_ln(embed_dims, 1, 2,ego_fut_ts*2),
        # )
        self.plan_pos_encoder = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 1,768),
            Linear(embed_dims, embed_dims),
        )
        self.num_det = num_det
        self.num_map = num_map

        self.kps_generator = TrajSparsePoint3DKeyPointsGenerator(embed_dims=embed_dims, 
                                                                num_sample=ego_fut_ts,
                                                                fix_height=(0, 0.5, -0.5, 1, -1),
                                                                ground_height=-1.84023,)
        self.diffusion_scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_schedule="scaled_linear",
            prediction_type="sample",
        )
        self.enable_benchmark_profile = False
        self.latest_benchmark_profile = None

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(embed_dims),
            nn.Linear(embed_dims, embed_dims * 4),
            nn.Mish(),
            nn.Linear(embed_dims * 4, embed_dims),
        )
        self._init_ego_status_command_linear()

    def _init_ego_status_command_linear(self):
        if self.rl_policy_context_command_source != "ego_status_linear":
            return
        if not self.rl_policy_context_command_linear_path:
            raise ValueError(
                "rl_policy_context_command_linear_path is required when "
                "rl_policy_context_command_source='ego_status_linear'"
            )
        params = np.load(self.rl_policy_context_command_linear_path)
        mean = torch.tensor(params["mean"], dtype=torch.float32)
        scale = torch.tensor(params["scale"], dtype=torch.float32)
        coef = torch.tensor(params["coef"], dtype=torch.float32)
        intercept = torch.tensor(params["intercept"], dtype=torch.float32)
        classes = params.get("classes", np.arange(3))
        if tuple(classes.tolist()) != (0, 1, 2):
            raise ValueError("ego status command linear classes must be [0, 1, 2]")
        self.register_buffer("command_status_mean", mean, persistent=False)
        self.register_buffer("command_status_scale", scale, persistent=False)
        self.register_buffer("command_status_coef", coef, persistent=False)
        self.register_buffer("command_status_intercept", intercept, persistent=False)

    def apply_plan_anchor_fulltraj_query(self, plan_mode_query, plan_anchor):
        if not self.use_plan_anchor_fulltraj_query:
            return plan_mode_query
        anchor_shape = plan_anchor.flatten(-2)
        shape_query = self.plan_anchor_fulltraj_encoder(anchor_shape.float()).to(
            plan_mode_query.dtype
        )
        shape_query = shape_query.flatten(1, 2).unsqueeze(1)
        return plan_mode_query + self.plan_anchor_fulltraj_scale * shape_query

    def _pool_behavior_feature(self, feature, fallback):
        if feature is None or feature.numel() == 0:
            return fallback.new_zeros(fallback.shape)
        if feature.dim() == 2:
            pooled = feature
        else:
            if feature.shape[1] == 0:
                return fallback.new_zeros(fallback.shape)
            pooled = feature.reshape(feature.shape[0], -1, feature.shape[-1]).mean(dim=1)
        return pooled.to(device=fallback.device, dtype=fallback.dtype)

    def _behavior_ego_status(self, metas, reference):
        bs = reference.shape[0]
        status = metas.get("ego_status", None)
        if status is None:
            return reference.new_zeros(bs, 10)
        if hasattr(status, "data"):
            status = status.data
        if not torch.is_tensor(status):
            status = torch.as_tensor(
                status, device=reference.device, dtype=reference.dtype
            )
        status = status.to(device=reference.device, dtype=reference.dtype)
        status = status.reshape(bs, -1)
        if status.shape[-1] < 10:
            pad = status.new_zeros(bs, 10 - status.shape[-1])
            status = torch.cat([status, pad], dim=-1)
        elif status.shape[-1] > 10:
            status = status[:, :10]
        return status

    def _register_policy_fixed_mlp_calib(
        self, prefix, path, enable, expected_output_dims
    ):
        keys = (
            "input_mean",
            "input_scale",
            "w0",
            "b0",
            "w1",
            "b1",
            "w2",
            "b2",
        )
        if not enable:
            for key in keys:
                self.register_buffer(f"{prefix}_{key}", None, persistent=False)
            return
        if path is None:
            raise ValueError(f"{prefix}_path is required when enabled")
        payload = np.load(path)
        tensors = {key: torch.tensor(payload[key], dtype=torch.float32) for key in keys}
        if tensors["w2"].shape[-1] != expected_output_dims:
            raise ValueError(
                f"{prefix} output dim must be {expected_output_dims}, "
                f"got {tensors['w2'].shape[-1]}"
            )
        if tensors["input_mean"].numel() != tensors["w0"].shape[0]:
            raise ValueError(f"{prefix} input_mean does not match w0")
        if tensors["input_scale"].numel() != tensors["w0"].shape[0]:
            raise ValueError(f"{prefix} input_scale does not match w0")
        tensors["input_scale"] = tensors["input_scale"].clamp_min(1.0e-6)
        for key, tensor in tensors.items():
            self.register_buffer(f"{prefix}_{key}", tensor, persistent=False)

    def _policy_fixed_mlp_forward(self, prefix, features):
        mean = getattr(self, f"{prefix}_input_mean").to(
            device=features.device, dtype=features.dtype
        ).view(1, -1)
        scale = getattr(self, f"{prefix}_input_scale").to(
            device=features.device, dtype=features.dtype
        ).view(1, -1)
        hidden = (features - mean) / scale
        hidden = F.relu(
            hidden.matmul(
                getattr(self, f"{prefix}_w0").to(
                    device=features.device, dtype=features.dtype
                )
            )
            + getattr(self, f"{prefix}_b0").to(
                device=features.device, dtype=features.dtype
            )
        )
        hidden = F.relu(
            hidden.matmul(
                getattr(self, f"{prefix}_w1").to(
                    device=features.device, dtype=features.dtype
                )
            )
            + getattr(self, f"{prefix}_b1").to(
                device=features.device, dtype=features.dtype
            )
        )
        return hidden.matmul(
            getattr(self, f"{prefix}_w2").to(
                device=features.device, dtype=features.dtype
            )
        ) + getattr(self, f"{prefix}_b2").to(
            device=features.device, dtype=features.dtype
        )

    def _policy_cmd_fixed_mlp_features(
        self,
        policy_output_logits,
        policy_decision_logits,
        behavior_logits,
        ego_status,
    ):
        policy_logprob = policy_output_logits.log_softmax(dim=-1)
        if behavior_logits is None:
            behavior_logits = policy_output_logits.new_zeros(
                policy_output_logits.shape[0], self.behavior_num_classes
            )
        parts = [
            policy_decision_logits.log_softmax(dim=-1),
            policy_decision_logits,
            policy_logprob,
            policy_logprob,
            policy_output_logits.softmax(dim=-1),
            behavior_logits.log_softmax(dim=-1),
            behavior_logits,
            self._behavior_ego_status({"ego_status": ego_status}, policy_output_logits),
        ]
        return torch.cat(parts, dim=-1)

    def _policy_behavior_fixed_mlp_features(
        self,
        behavior_logits,
        policy_output_logits,
        policy_decision_logits,
        ego_status,
    ):
        policy_logprob = policy_output_logits.log_softmax(dim=-1)
        parts = [
            behavior_logits.log_softmax(dim=-1),
            behavior_logits,
            policy_output_logits.softmax(dim=-1),
            policy_decision_logits.log_softmax(dim=-1),
            policy_decision_logits,
            policy_logprob,
            policy_logprob,
            self._behavior_ego_status({"ego_status": ego_status}, behavior_logits),
        ]
        return torch.cat(parts, dim=-1)

    def _profile_start(self):
        if not self.enable_benchmark_profile or self.latest_benchmark_profile is None:
            return None
        self._benchmark_sync()
        return time.perf_counter()

    def _profile_stop(self, key, start):
        if start is None:
            return
        self._benchmark_sync()
        self.latest_benchmark_profile[key] = (
            self.latest_benchmark_profile.get(key, 0.0)
            + time.perf_counter()
            - start
        )

    def _apply_policy_fixed_mlp_calib(self, command_logits, behavior_logits, metas):
        extras = {}
        self._latest_policy_fixed_mlp_extras = extras
        if command_logits is None:
            return command_logits, behavior_logits

        ego_status = metas.get("ego_status", None) if metas is not None else None
        decision_logits = command_logits
        behavior_logits_for_cmd = behavior_logits
        if self.policy_behavior_fixed_mlp_calib_enable and behavior_logits is not None:
            profile_start = self._profile_start()
            behavior_input = self._policy_behavior_fixed_mlp_features(
                behavior_logits,
                command_logits,
                decision_logits,
                ego_status,
            )
            fixed_behavior_logits = self._policy_fixed_mlp_forward(
                "policy_behavior_fixed_mlp_calib",
                behavior_input,
            )
            extras["policy_behavior_fixed_mlp_calib_logits"] = fixed_behavior_logits
            if self.policy_behavior_fixed_mlp_calib_replace:
                behavior_logits = fixed_behavior_logits
            else:
                behavior_logits = behavior_logits + fixed_behavior_logits
            self._profile_stop("policy_behavior_fixed_mlp_calib_time", profile_start)

        if self.policy_cmd_fixed_mlp_calib_enable:
            profile_start = self._profile_start()
            command_input = self._policy_cmd_fixed_mlp_features(
                command_logits,
                decision_logits,
                behavior_logits_for_cmd,
                ego_status,
            )
            fixed_command_logits = self._policy_fixed_mlp_forward(
                "policy_cmd_fixed_mlp_calib",
                command_input,
            )
            extras["policy_cmd_fixed_mlp_calib_logits"] = fixed_command_logits
            if self.policy_cmd_fixed_mlp_calib_replace:
                command_logits = fixed_command_logits
            else:
                command_logits = command_logits + fixed_command_logits
            extras["policy_cmd_fixed_mlp_calib_effective_logits"] = command_logits
            self._profile_stop("policy_cmd_fixed_mlp_calib_time", profile_start)

        self._latest_policy_fixed_mlp_extras = extras
        return command_logits, behavior_logits

    def _ego_status_command_logits(self, metas, reference):
        status = self._behavior_ego_status(metas, reference).float()
        mean = self.command_status_mean.to(device=status.device, dtype=status.dtype)
        scale = self.command_status_scale.to(device=status.device, dtype=status.dtype)
        coef = self.command_status_coef.to(device=status.device, dtype=status.dtype)
        intercept = self.command_status_intercept.to(
            device=status.device, dtype=status.dtype
        )
        status = (status - mean) / scale.clamp(min=1e-6)
        logits = status.matmul(coef.t()) + intercept
        return logits.to(reference.dtype)

    def predict_behavior_policy(
        self,
        ego_feature,
        instance_feature_selected,
        map_instance_feature_selected,
        metas,
    ):
        if self.policy_behavior_head is None:
            return None, None
        ego = ego_feature.squeeze(1)
        behavior_feature = torch.cat(
            [
                ego,
                self._pool_behavior_feature(instance_feature_selected, ego),
                self._pool_behavior_feature(map_instance_feature_selected, ego),
            ],
            dim=-1,
        )
        if self.behavior_use_ego_status:
            behavior_feature = torch.cat(
                [behavior_feature, self._behavior_ego_status(metas, ego)], dim=-1
            )
        if self.behavior_detach_context:
            behavior_feature = behavior_feature.detach()
        behavior_feature = behavior_feature.to(
            dtype=self.behavior_context_encoder[0].weight.dtype
        )
        behavior_feature = self.behavior_context_encoder(behavior_feature)
        logits = self.policy_behavior_head(behavior_feature)
        return logits, F.softmax(logits.float(), dim=-1).to(logits.dtype)

    def _resolve_effective_command_prob(
        self,
        metas,
        predicted_command_prob,
        reference,
        bs,
        prefer_predicted_train=False,
    ):
        if self.rl_policy_context_require_pred_cmd:
            if predicted_command_prob is None:
                raise RuntimeError(
                    "Predicted command probability is required for command-free "
                    "planning; refusing to fall back to gt_ego_fut_cmd."
                )
            command_prob = self._temper_command_prob(predicted_command_prob)
            return command_prob, command_prob.argmax(dim=-1)

        if is_forced_command_mode():
            cmd = resolve_planning_command(metas, reference.device, bs, mutate=False)
            return one_hot_command(cmd, reference), cmd

        if (
            predicted_command_prob is not None
            and (not self.training or prefer_predicted_train)
        ):
            command_prob = self._temper_command_prob(predicted_command_prob)
            return command_prob, command_prob.argmax(dim=-1)

        cmd = metas["gt_ego_fut_cmd"].argmax(dim=-1).to(reference.device)
        return one_hot_command(cmd, reference), cmd

    def _temper_command_prob(self, command_prob):
        temperature = float(self.rl_policy_context_command_temperature)
        if abs(temperature - 1.0) < 1e-6:
            return command_prob
        logits = command_prob.float().clamp(min=1e-6).log() / temperature
        return F.softmax(logits, dim=-1).to(command_prob.dtype)

    def predict_rl_policy_context(
        self,
        ego_feature,
        ego_anchor_embed,
        instance_feature_selected=None,
        map_instance_feature_selected=None,
        metas=None,
    ):
        if not self.rl_policy_context_enable:
            return None, None, None, None
        terms = []
        if ego_feature is not None:
            terms.append(ego_feature.squeeze(1))
        if ego_anchor_embed is not None:
            terms.append(ego_anchor_embed.squeeze(1))
        if instance_feature_selected is not None:
            terms.append(instance_feature_selected.mean(dim=1))
        if map_instance_feature_selected is not None:
            terms.append(map_instance_feature_selected.mean(dim=1))
        if len(terms) == 0:
            return None, None, None, None
        feature = self.rl_policy_context_norm(torch.stack(terms).mean(dim=0))
        if self.rl_policy_context_command_source == "ego_status_linear":
            command_logits = self._ego_status_command_logits(metas, feature)
        else:
            command_logits = self.rl_policy_command_head(feature)
        behavior_logits = self.rl_policy_behavior_head(feature)
        command_prob = F.softmax(command_logits.float(), dim=-1).to(feature.dtype)
        behavior_prob = F.softmax(behavior_logits.float(), dim=-1).to(feature.dtype)
        return command_logits, behavior_logits, command_prob, behavior_prob

    def _apply_selected_anchor_to_plan(self, plan_anchor, cmd, selected_anchor):
        bs_indices = torch.arange(plan_anchor.shape[0], device=plan_anchor.device)
        diffusion_anchor = selected_anchor
        if self.detach_rl_anchor_for_diffusion:
            diffusion_anchor = diffusion_anchor.detach()
        if diffusion_anchor.shape[1] != plan_anchor.shape[2]:
            num_modes = diffusion_anchor.shape[1]
            base_modes = plan_anchor.shape[2]
            mode_index = torch.arange(num_modes, device=plan_anchor.device) % base_modes
            plan_anchor = plan_anchor.index_select(2, mode_index).clone()
        plan_anchor[bs_indices, cmd] = diffusion_anchor.to(plan_anchor.dtype)
        return plan_anchor

    def select_plan_anchor(
        self,
        plan_anchor,
        metas,
        ego_feature,
        ego_anchor_embed,
        instance_feature_selected=None,
        map_instance_feature_selected=None,
        map_anchor_selected=None,
        det_anchor_selected=None,
        det_confidence_selected=None,
        command_prob=None,
        behavior_prob=None,
    ):
        if self.rl_anchor_selector is None:
            return plan_anchor, None

        if (
            not self.training
            and self.rl_anchor_select_all_commands_test
            and command_prob is not None
        ):
            plan_anchor = plan_anchor.clone()
            per_command = []
            for cmd_idx in range(plan_anchor.shape[1]):
                cmd = torch.full(
                    (plan_anchor.shape[0],),
                    cmd_idx,
                    dtype=torch.long,
                    device=plan_anchor.device,
                )
                selected_anchor, selection_info = self.rl_anchor_selector(
                    cmd=cmd,
                    base_plan_anchor=plan_anchor,
                    ego_feature=ego_feature,
                    ego_anchor_embed=ego_anchor_embed,
                    instance_feature_selected=instance_feature_selected,
                    map_instance_feature_selected=map_instance_feature_selected,
                    map_anchor_selected=map_anchor_selected,
                    ego_status=metas.get("ego_status", None),
                    det_anchor_selected=det_anchor_selected,
                    det_confidence_selected=det_confidence_selected,
                    gt_ego_fut_trajs=metas.get("gt_ego_fut_trajs", None),
                    gt_ego_fut_masks=metas.get("gt_ego_fut_masks", None),
                    fut_boxes=metas.get("fut_boxes", None),
                    command_prob=command_prob,
                    behavior_prob=behavior_prob,
                )
                plan_anchor = self._apply_selected_anchor_to_plan(
                    plan_anchor, cmd, selected_anchor
                )
                per_command.append(selection_info)
            return plan_anchor, {
                "per_command": per_command,
                "command_prob": command_prob,
                "behavior_prob": behavior_prob,
            }

        if (
            self.training
            and self.rl_policy_context_use_pred_cmd_train
            and command_prob is not None
        ):
            cmd = command_prob.argmax(dim=-1)
        elif (not self.training) and command_prob is not None:
            cmd = command_prob.argmax(dim=-1)
        else:
            cmd = metas["gt_ego_fut_cmd"].argmax(dim=-1)

        def _selector_input(value):
            return value.detach() if torch.is_tensor(value) else value

        selector_plan_anchor = plan_anchor
        selector_ego_feature = ego_feature
        selector_ego_anchor_embed = ego_anchor_embed
        selector_instance_feature = instance_feature_selected
        selector_map_feature = map_instance_feature_selected
        selector_map_anchor = map_anchor_selected
        selector_det_anchor = det_anchor_selected
        selector_det_confidence = det_confidence_selected
        selector_command_prob = command_prob
        selector_behavior_prob = behavior_prob
        if self.training:
            selector_plan_anchor = _selector_input(selector_plan_anchor)
            selector_ego_feature = _selector_input(selector_ego_feature)
            selector_ego_anchor_embed = _selector_input(selector_ego_anchor_embed)
            selector_instance_feature = _selector_input(selector_instance_feature)
            selector_map_feature = _selector_input(selector_map_feature)
            selector_map_anchor = _selector_input(selector_map_anchor)
            selector_det_anchor = _selector_input(selector_det_anchor)
            selector_det_confidence = _selector_input(selector_det_confidence)
            selector_command_prob = _selector_input(selector_command_prob)
            selector_behavior_prob = _selector_input(selector_behavior_prob)

        selected_anchor, selection_info = self.rl_anchor_selector(
            cmd=cmd,
            base_plan_anchor=selector_plan_anchor,
            ego_feature=selector_ego_feature,
            ego_anchor_embed=selector_ego_anchor_embed,
            instance_feature_selected=selector_instance_feature,
            map_instance_feature_selected=selector_map_feature,
            map_anchor_selected=selector_map_anchor,
            ego_status=metas.get("ego_status", None),
            det_anchor_selected=selector_det_anchor,
            det_confidence_selected=selector_det_confidence,
            gt_ego_fut_trajs=metas.get("gt_ego_fut_trajs", None),
            gt_ego_fut_masks=metas.get("gt_ego_fut_masks", None),
            fut_boxes=metas.get("fut_boxes", None),
            command_prob=selector_command_prob,
            behavior_prob=selector_behavior_prob,
        )
        if self.training and not self.rl_anchor_train_use_selected:
            return plan_anchor, selection_info
        plan_anchor = plan_anchor.clone()
        plan_anchor = self._apply_selected_anchor_to_plan(plan_anchor, cmd, selected_anchor)
        return plan_anchor, selection_info

    def apply_rl_anchor_cls_bias(self, cls, selection_info):
        if (
            cls is None
            or selection_info is None
            or (
                self.rl_anchor_cls_bias_weight <= 0
                and self.rl_anchor_cls_obstacle_bias_weight <= 0
            )
        ):
            return cls
        if "per_command" in selection_info:
            return cls
        bias = None
        if self.rl_anchor_cls_bias_weight > 0 and "values" in selection_info:
            bias = selection_info["values"].detach()
        if (
            self.rl_anchor_cls_obstacle_bias_weight > 0
            and selection_info.get("obstacle_risk") is not None
            and selection_info.get("actions") is not None
        ):
            risk = selection_info["obstacle_risk"].detach()
            actions = selection_info["actions"].detach()
            batch_idx = torch.arange(risk.shape[0], device=risk.device)[:, None]
            selected_risk = risk[batch_idx, actions]
            obstacle_bias = -float(self.rl_anchor_cls_obstacle_bias_weight) * selected_risk
            bias = obstacle_bias if bias is None else bias + obstacle_bias
        if bias is None:
            return cls
        if bias.shape[1] != cls.shape[-1]:
            return cls
        if self.rl_anchor_cls_bias_clip is not None and self.rl_anchor_cls_bias_clip > 0:
            bias = bias.clamp(
                min=-float(self.rl_anchor_cls_bias_clip),
                max=float(self.rl_anchor_cls_bias_clip),
            )
        return cls + bias * float(self.rl_anchor_cls_bias_weight)

    def _benchmark_sync(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def init_weights(self):
        for i, op in enumerate(self.interact_operation_order):
            if self.interact_layers[i] is None:
                continue
            elif op != "refine":
                for p in self.interact_layers[i].parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)
        # for i, op in enumerate(self.diff_operation_order):
        #     if self.diff_layers[i] is None:
        #         continue
        #     elif op != "diff_refine":
        #         for p in self.diff_layers[i].parameters():
        #             if p.dim() > 1:
        #                 nn.init.xavier_uniform_(p)
        # import ipdb;ipdb.set_trace()
        for m in self.modules():
            if hasattr(m, "init_weight"):
                m.init_weight()
        # Initialize timestep embedding MLP:
        if self.if_init_timemlp:
            nn.init.normal_(self.time_mlp[1].weight, std=0.02)
            nn.init.normal_(self.time_mlp[3].weight, std=0.02)

    def get_motion_anchor(
        self, 
        classification, 
        prediction,
    ):
        cls_ids = classification.argmax(dim=-1)
        motion_anchor = self.motion_anchor[cls_ids]
        prediction = prediction.detach()
        return self._agent2lidar(motion_anchor, prediction)

    def _agent2lidar(self, trajs, boxes):
        yaw = torch.atan2(boxes[..., SIN_YAW], boxes[..., COS_YAW])
        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)
        rot_mat_T = torch.stack(
            [
                torch.stack([cos_yaw, sin_yaw]),
                torch.stack([-sin_yaw, cos_yaw]),
            ]
        )

        trajs_lidar = torch.einsum('abcij,jkab->abcik', trajs, rot_mat_T)
        return trajs_lidar

    def graph_model(
        self,
        index,
        query,
        key=None,
        value=None,
        query_pos=None,
        key_pos=None,
        **kwargs,
    ):
        # import ipdb;ipdb.set_trace()
        if self.decouple_attn:
            query = torch.cat([query, query_pos], dim=-1)
            if key is not None:
                key = torch.cat([key, key_pos], dim=-1)
            query_pos, key_pos = None, None
        if value is not None:
            value = self.fc_before(value)
        return self.fc_after(
            self.interact_layers[index](
                query,
                key,
                value,
                query_pos=query_pos,
                key_pos=key_pos,
                **kwargs,
            )
        )
    def diff_graph_model(
        self,
        index,
        query,
        key=None,
        value=None,
        query_pos=None,
        key_pos=None,
        **kwargs,
    ):
        # import ipdb;ipdb.set_trace()
        if self.decouple_attn:
            query = torch.cat([query, query_pos], dim=-1)
            if key is not None:
                key = torch.cat([key, key_pos], dim=-1)
            query_pos, key_pos = None, None
        if value is not None:
            value = self.fc_before(value)
        return self.fc_after(
            self.diff_layers[index](
                query,
                key,
                value,
                query_pos=query_pos,
                key_pos=key_pos,
                **kwargs,
            )
        )

    def normalize_ego_fut_trajs(self, gt_ego_fut_trajs):
        # bs, ego_fut_ts, _ = gt_ego_fut_trajs.shape
        odo_info_fut_x = gt_ego_fut_trajs[..., 0:1]
        odo_info_fut_y = gt_ego_fut_trajs[..., 1:2]

        odo_info_fut_x = odo_info_fut_x / 3
        odo_info_fut_x = odo_info_fut_x.clamp(-1, 1)
        odo_info_fut_y = (odo_info_fut_y+0.5) / 8.1
        odo_info_fut_y = odo_info_fut_y.clamp(0, 1)
        odo_info_fut_y = odo_info_fut_y * 2 - 1
        odo_info_fut = torch.cat([odo_info_fut_x, odo_info_fut_y], dim=-1)
        # odo_info_fut = odo_info_fut.reshape(-1,self.ego_fut_ts, 2)
        return odo_info_fut

    def denormalize_ego_fut_trajs(self, noisy_traj_points):
        # bs, ego_fut_ts, _ = noisy_traj_points.shape
        odo_info_fut_x = noisy_traj_points[..., 0:1]
        odo_info_fut_y = noisy_traj_points[..., 1:2]

        odo_info_fut_x = odo_info_fut_x * 3
        # odo_info_fut_x = odo_info_fut_x.clamp(-1, 1)
        odo_info_fut_y = (odo_info_fut_y+1) / 2 * 8.1 - 0.5
        # odo_info_fut_y = odo_info_fut_y.clamp(-1, 1)
        odo_info_fut = torch.cat([odo_info_fut_x, odo_info_fut_y], dim=-1)
        return odo_info_fut

    def pool_feature_from_traj(self, noisy_traj_points,metas,feature_maps):
        modal_num = 1
        bs, _, _ = noisy_traj_points.shape
        plan_reg_cum = noisy_traj_points.view(bs,modal_num,self.ego_fut_ts*2)
        # bs, modal_num, self.ego_fut_ts*5, 3
        key_points = self.kps_generator(plan_reg_cum)
        one_weights = torch.ones([bs,modal_num,6*4*self.ego_fut_ts*5,8])
        one_weights = one_weights.to(device=noisy_traj_points.device, dtype=noisy_traj_points.dtype)
        weights = one_weights.softmax(dim=-2).reshape(
                bs,
                modal_num,
                6,#self.num_cams,
                4,#self.num_levels,
                self.ego_fut_ts*5,#self.num_pts,
                8,#self.num_groups,
            )
        # attn_drop = 0.15
        attn_drop = 0.
        if self.training and attn_drop > 0:
            mask = torch.rand(
                bs, modal_num, 6, 1, self.ego_fut_ts*5, 1
            )
            mask = mask.to(device=weights.device, dtype=weights.dtype)
            weights = ((mask >attn_drop) * weights) / (
                1 - attn_drop
            )
        points_2d = (
            self.project_points(
                key_points,
                metas["projection_mat"],
                metas.get("image_wh"),
            )
            .permute(0, 2, 3, 1, 4)
            .reshape(bs, modal_num, self.ego_fut_ts*5, 6, 2)
        )
        weights = (
            weights.permute(0, 1, 4, 2, 3, 5)
            .contiguous()
            .reshape(
                bs,
                modal_num,
                self.ego_fut_ts*5,
                6,
                4,
                8,
            )
        )
        # import ipdb;ipdb.set_trace()
        features = DAF(*feature_maps, points_2d, weights).reshape(
            bs,modal_num, self.embed_dims
        )
        return features

    @staticmethod
    def project_points(key_points, projection_mat, image_wh=None):
        bs, num_anchor, num_pts = key_points.shape[:3]

        pts_extend = torch.cat(
            [key_points, torch.ones_like(key_points[..., :1])], dim=-1
        )
        points_2d = torch.matmul(
            projection_mat[:, :, None, None], pts_extend[:, None, ..., None]
        ).squeeze(-1)
        points_2d = points_2d[..., :2] / torch.clamp(
            points_2d[..., 2:3], min=1e-5
        )
        if image_wh is not None:
            points_2d = points_2d / image_wh[:, :, None, None]
        return points_2d
    def forward(
        self,
        det_output,
        map_output,
        feature_maps,
        metas,
        anchor_encoder,
        mask,
        anchor_handler,
    ):
        if self.training:
            return self.forward_train(
                det_output,
                map_output,
                feature_maps,
                metas,
                anchor_encoder,
                mask,
                anchor_handler,
            )
        else:
            return self.forward_test(
                det_output,
                map_output,
                feature_maps,
                metas,
                anchor_encoder,
                mask,
                anchor_handler,
            )
    def forward_train(
        self, 
        det_output,
        map_output,
        feature_maps,
        metas,
        anchor_encoder,
        mask,
        anchor_handler,
    ):   
        # =========== det/map feature/anchor ===========
        instance_feature = det_output["instance_feature"]
        anchor_embed = det_output["anchor_embed"]
        det_classification = det_output["classification"][-1].sigmoid()
        det_anchors = det_output["prediction"][-1]
        det_confidence = det_classification.max(dim=-1).values
        _, (instance_feature_selected, anchor_embed_selected) = topk(
            det_confidence, self.num_det, instance_feature, anchor_embed
        )

        map_instance_feature = map_output["instance_feature"]
        map_anchor_embed = map_output["anchor_embed"]
        map_classification = map_output["classification"][-1].sigmoid()
        map_anchors = map_output["prediction"][-1]
        map_confidence = map_classification.max(dim=-1).values
        _, (map_instance_feature_selected, map_anchor_embed_selected) = topk(
            map_confidence, self.num_map, map_instance_feature, map_anchor_embed
        )

        # =========== get ego/temporal feature/anchor ===========
        # import ipdb;ipdb.set_trace()
        bs, num_anchor, dim = instance_feature.shape
        device = instance_feature.device
        (
            ego_feature,
            ego_anchor,
            temp_instance_feature,
            temp_anchor,
            temp_mask,
        ) = self.instance_queue.get(
            det_output,
            feature_maps,
            metas,
            bs,
            mask,
            anchor_handler,
        )
        ego_anchor_embed = anchor_encoder(ego_anchor)
        temp_anchor_embed = anchor_encoder(temp_anchor)
        temp_instance_feature = temp_instance_feature.flatten(0, 1)
        temp_anchor_embed = temp_anchor_embed.flatten(0, 1)
        temp_mask = temp_mask.flatten(0, 1)
        # import ipdb;ipdb.set_trace()
        # =========== mode anchor init ===========
        motion_anchor = self.get_motion_anchor(det_classification, det_anchors)
        plan_anchor = torch.tile(
            self.plan_anchor[None], (bs, 1, 1, 1, 1)
        )# bs, cmd_mode, modal_mode, ego_fut_ts, 2
        (
            policy_command_logits,
            policy_behavior_logits,
            policy_command_prob,
            policy_behavior_prob,
        ) = self.predict_rl_policy_context(
            ego_feature,
            ego_anchor_embed,
            instance_feature_selected=instance_feature_selected,
            map_instance_feature_selected=map_instance_feature_selected,
            metas=metas,
        )
        behavior_logits, behavior_prob = self.predict_behavior_policy(
            ego_feature,
            instance_feature_selected,
            map_instance_feature_selected,
            metas,
        )
        if behavior_prob is not None:
            policy_behavior_logits = behavior_logits
            policy_behavior_prob = behavior_prob
        raw_policy_command_prob = policy_command_prob
        policy_command_logits, policy_behavior_logits = (
            self._apply_policy_fixed_mlp_calib(
                policy_command_logits, policy_behavior_logits, metas
            )
        )
        if policy_command_logits is not None:
            policy_command_prob = F.softmax(
                policy_command_logits.float(), dim=-1
            ).to(policy_command_logits.dtype)
        if policy_behavior_logits is not None:
            policy_behavior_prob = F.softmax(
                policy_behavior_logits.float(), dim=-1
            ).to(policy_behavior_logits.dtype)
        command_reference = (
            policy_command_prob
            if policy_command_prob is not None
            else plan_anchor.new_zeros(bs, 3)
        )
        effective_command_prob, effective_cmd = self._resolve_effective_command_prob(
            metas,
            policy_command_prob,
            command_reference,
            bs,
            prefer_predicted_train=self.rl_policy_context_use_pred_cmd_train,
        )
        plan_anchor, rl_anchor_selection = self.select_plan_anchor(
            plan_anchor,
            metas,
            ego_feature,
            ego_anchor_embed,
            instance_feature_selected=instance_feature_selected,
            map_instance_feature_selected=map_instance_feature_selected,
            det_anchor_selected=det_anchors,
            det_confidence_selected=det_confidence,
            command_prob=effective_command_prob,
            behavior_prob=policy_behavior_prob,
        )

        # =========== mode query init ===========
        motion_mode_query = self.motion_anchor_encoder(gen_sineembed_for_position(motion_anchor[..., -1, :]))
        plan_pos = gen_sineembed_for_position(plan_anchor[..., -1, :])
        plan_mode_query = self.plan_anchor_encoder(plan_pos).flatten(1, 2).unsqueeze(1)
        plan_mode_query = self.apply_plan_anchor_fulltraj_query(
            plan_mode_query, plan_anchor
        )

        # # =========== plan query init ===========
        # gt_ego_fut_trajs = metas['gt_ego_fut_trajs']
        # odo_info_fut = self.normalize_ego_fut_trajs(gt_ego_fut_trajs)
        # timesteps = torch.randint(
        #     0, self.diffusion_scheduler.config.num_train_timesteps,
        #     (bs,), device=device
        # )# TODO, only bs timesteps
        # noise = torch.randn(odo_info_fut.shape, device=device)
        # noisy_traj_points = self.diffusion_scheduler.add_noise(
        #     original_samples=odo_info_fut,
        #     noise=noise,
        #     timesteps=timesteps,
        # ).float()
        # noisy_traj_points = torch.clamp(noisy_traj_points, min=-1, max=1)
        # noisy_traj_points = self.denormalize_ego_fut_trajs(noisy_traj_points) # bs, ego_fut_ts, 2
        # noisy_traj_points_cum = noisy_traj_points.cumsum(dim=-2)
        # traj_feature = self.pool_feature_from_traj(noisy_traj_points_cum,metas,feature_maps) # bs,1,2
        # import ipdb;ipdb.set_trace()
        # =========== cat instance and ego ===========
        instance_feature_selected = torch.cat([instance_feature_selected, ego_feature], dim=1)
        anchor_embed_selected = torch.cat([anchor_embed_selected, ego_anchor_embed], dim=1)

        instance_feature = torch.cat([instance_feature, ego_feature], dim=1)
        anchor_embed = torch.cat([anchor_embed, ego_anchor_embed], dim=1)
        # TODO, need to add traj anchor embed into temp_anchor_embed & temp_instance_feature


        # =================== forward the layers ====================
        motion_classification = []
        motion_prediction = []
        planning_classification = []
        planning_prediction = []
        planning_status = []
        # planning_diffusion_loss = []
        # import ipdb;ipdb.set_trace()
        for i, op in enumerate(self.interact_operation_order):
            if self.interact_layers[i] is None:
                continue
            elif op == "temp_gnn":
                instance_feature = self.graph_model(
                    i,
                    instance_feature.flatten(0, 1).unsqueeze(1),
                    temp_instance_feature,
                    temp_instance_feature,
                    query_pos=anchor_embed.flatten(0, 1).unsqueeze(1),
                    key_pos=temp_anchor_embed,
                    key_padding_mask=temp_mask,
                )
                instance_feature = instance_feature.reshape(bs, num_anchor + 1, dim)
            elif op == "gnn":
                instance_feature = self.graph_model(
                    i,
                    instance_feature,
                    instance_feature_selected,
                    instance_feature_selected,
                    query_pos=anchor_embed,
                    key_pos=anchor_embed_selected,
                )
            elif op == "norm" or op == "ffn":
                instance_feature = self.interact_layers[i](instance_feature)
            elif op == "cross_gnn":
                instance_feature = self.interact_layers[i](
                    instance_feature,
                    key=map_instance_feature_selected,
                    query_pos=anchor_embed,
                    key_pos=map_anchor_embed_selected,
                )
            elif op == "refine":
                # import ipdb;ipdb.set_trace()
                motion_query = motion_mode_query + (instance_feature + anchor_embed)[:, :num_anchor].unsqueeze(2)
                plan_query = plan_mode_query + (instance_feature + anchor_embed)[:, num_anchor:].unsqueeze(2) 
                (
                    motion_cls,
                    motion_reg,
                    plan_cls,
                    plan_reg,
                    plan_status,
                ) = self.interact_layers[i](
                    motion_query,
                    plan_query,
                    instance_feature[:, num_anchor:],
                    anchor_embed[:, num_anchor:],
                    metas,
                )
                motion_classification.append(motion_cls)
                motion_prediction.append(motion_reg)
                planning_classification.append(plan_cls)
                planning_prediction.append(plan_reg)
                planning_status.append(plan_status)
        self.instance_queue.cache_motion(instance_feature[:, :num_anchor], det_output, metas)
        self.instance_queue.cache_planning(instance_feature[:, num_anchor:], plan_status)

        motion_output = {
            "classification": motion_classification,
            "prediction": motion_prediction,
            "period": self.instance_queue.period,
            "anchor_queue": self.instance_queue.anchor_queue,
        }
        planning_output = {
            "classification": planning_classification,
            "prediction": planning_prediction,
            "status": planning_status,
            "period": self.instance_queue.ego_period,
            "anchor_queue": self.instance_queue.ego_anchor_queue,
            "rl_anchor_selection": rl_anchor_selection,
            "policy_command_logits": policy_command_logits,
            "policy_behavior_logits": policy_behavior_logits,
            "raw_policy_command_prob": raw_policy_command_prob,
            "policy_command_prob": effective_command_prob,
            "policy_behavior_prob": policy_behavior_prob,
            "effective_command_prob": effective_command_prob,
        }
        planning_output.update(self._latest_policy_fixed_mlp_extras)

        # =================== diffusion part ====================
        
        # global_cond=(instance_feature + anchor_embed)[:, :num_anchor].mean(dim=1)
        # _, (instance_feature_selected, anchor_embed_selected) = topk(
        #     det_confidence, self.num_det, instance_feature[:,:num_anchor], anchor_embed[:,:num_anchor]
        # )
        # gt_ego_fut_trajs = metas['gt_ego_fut_trajs']
        # odo_info_fut = self.normalize_ego_fut_trajs(gt_ego_fut_trajs)
        # place_holder_num = self.ego_fut_mode - 1
        # odo_info_fut_placeholder = torch.randn(bs,place_holder_num,self.ego_fut_ts,2,device=device)/3
        # import ipdb;ipdb.set_trace()
        bs_indices = torch.arange(bs, device=plan_query.device)
        cmd = effective_cmd
        # cmd_plan_nav_query = plan_nav_query[bs_indices, cmd]

        cmd_plan_anchor = plan_anchor[bs_indices, cmd]
        zeros_cat = torch.zeros(bs, 6, 1, 2, device=device)
        cmd_plan_anchor = torch.cat([zeros_cat,cmd_plan_anchor], dim=2)
        tgt_cmd_plan_anchor = cmd_plan_anchor[:,:,1:,:] - cmd_plan_anchor[:,:,:-1,:]
        odo_info_fut = self.normalize_ego_fut_trajs(tgt_cmd_plan_anchor)
        # import ipdb;ipdb.set_trace()
        # odo_info_fut = torch.cat([odo_info_fut.view(bs,1,self.ego_fut_ts,2), odo_info_fut_placeholder], dim=1)
        odo_info_fut = odo_info_fut.view(bs*self.ego_fut_mode,self.ego_fut_ts,2)
        # odo_info_fut = odo_info_fut * self.noise_scale
        # TODO: multi mode, need to concat noise for other modes



        # import ipdb;ipdb.set_trace()
        # magic number 40 means that we add little noise for each anchor
        timesteps = torch.randint(
            0, 40,
            (bs,), device=device
        )# TODO, only bs timesteps

        repeat_timesteps = timesteps.repeat_interleave(self.ego_fut_mode)
        noise = torch.randn(odo_info_fut.shape, device=device)
        noisy_traj_points = self.diffusion_scheduler.add_noise(
            original_samples=odo_info_fut,
            noise=noise,
            timesteps=repeat_timesteps,
        ).float()
        noisy_traj_points = torch.clamp(noisy_traj_points, min=-1, max=1)
        noisy_traj_points = self.denormalize_ego_fut_trajs(noisy_traj_points) # bs, ego_fut_ts, 2
        # noisy_traj_points_cum = noisy_traj_points.cumsum(dim=-2)
        # traj_feature = self.pool_feature_from_traj(noisy_traj_points_cum,metas,feature_maps) # bs,1,2
        # import ipdb;ipdb.set_trace()
        diff_plan_reg = noisy_traj_points
        traj_pos_embed = gen_sineembed_for_position(diff_plan_reg,hidden_dim=128)
        traj_pos_embed = traj_pos_embed.flatten(-2)
        traj_feature = self.plan_pos_encoder(traj_pos_embed)
        traj_feature = traj_feature.view(bs,self.ego_fut_mode,-1)
        # traj_feature = traj_pos_feature
        # import ipdb;ipdb.set_trace()


        plan_nav_query = plan_query.squeeze(1)
        plan_nav_query = plan_nav_query.view(bs,3,6,-1)
        # bs_indices = torch.arange(bs, device=plan_query.device)
        # cmd = metas['gt_ego_fut_cmd'].argmax(dim=-1)
        cmd_plan_nav_query = plan_nav_query[bs_indices, cmd]

        time_embed = self.time_mlp(repeat_timesteps)
        time_embed = time_embed.view(bs,self.ego_fut_mode,-1)

        diff_planning_prediction = []
        diff_planning_classification = []
        repeat_ego_anchor_embed = ego_anchor_embed.repeat(1,self.ego_fut_mode,1)
        # import ipdb;ipdb.set_trace()
        for i, op in enumerate(self.diff_operation_order):
            if self.diff_layers[i] is None:
                continue
            elif op == "traj_pooler":
                if len(diff_plan_reg.shape) != 3:
                    # import ipdb;ipdb.set_trace()
                    diff_plan_reg = diff_plan_reg[:,:,-self.ego_fut_mode:,].flatten(0,2)
                traj_feature = self.diff_layers[i](traj_feature,diff_plan_reg,metas,feature_maps,modal_num=self.ego_fut_mode)
            elif op == "self_attn":
                traj_feature = self.diff_layers[i](
                    traj_feature,
                    traj_feature,
                    traj_feature,
                )
            elif op == "modulation":
                # import ipdb;ipdb.set_trace()
                traj_feature = self.diff_layers[i](
                    traj_feature,
                    time_embed,
                    global_cond=global_cond if self.diff_layers[i].if_global_cond else None,
                    # global_cond=
                )
            elif op == "agent_cross_gnn":
                # import ipdb;ipdb.set_trace()
                traj_feature = self.diff_graph_model(
                    i,
                    traj_feature,
                    instance_feature_selected,
                    instance_feature_selected,
                    query_pos=repeat_ego_anchor_embed,
                    key_pos=anchor_embed_selected,
                )
            elif op == "map_cross_gnn":
                traj_feature = self.diff_layers[i](
                    traj_feature,
                    map_instance_feature_selected,
                    map_instance_feature_selected,
                    query_pos=repeat_ego_anchor_embed,
                    key_pos=map_anchor_embed_selected,
                )
            elif op == "anchor_cross_gnn":
                traj_feature = self.diff_layers[i](
                    traj_feature,
                    key=cmd_plan_nav_query,
                    value=cmd_plan_nav_query,
                )
            elif op == "norm" or op == "ffn":
                traj_feature = self.diff_layers[i](traj_feature)
            elif op == "diff_refine":
                # import ipdb;ipdb.set_trace()
                diff_plan_reg, diff_plan_cls = self.diff_layers[i](
                    traj_feature,
                )
                diff_planning_prediction.append(diff_plan_reg)
                diff_planning_classification.append(diff_plan_cls)
        planning_output["diffusion_prediction"] = diff_planning_prediction
        planning_output["diffusion_classification"] = diff_planning_classification
        planning_output["tgt_cmd_plan_anchor"] = tgt_cmd_plan_anchor
        return motion_output, planning_output

    def forward_test(
        self, 
        det_output,
        map_output,
        feature_maps,
        metas,
        anchor_encoder,
        mask,
        anchor_handler,
    ):   
        self.latest_benchmark_profile = None
        if self.enable_benchmark_profile:
            self.latest_benchmark_profile = {
                "interact_time": 0.0,
                "diffusion_time": 0.0,
            }
            self._benchmark_sync()
            interact_start = time.perf_counter()

        # =========== det/map feature/anchor ===========
        instance_feature = det_output["instance_feature"]
        anchor_embed = det_output["anchor_embed"]
        det_classification = det_output["classification"][-1].sigmoid()
        det_anchors = det_output["prediction"][-1]
        det_confidence = det_classification.max(dim=-1).values
        _, (instance_feature_selected, anchor_embed_selected) = topk(
            det_confidence, self.num_det, instance_feature, anchor_embed
        )

        map_instance_feature = map_output["instance_feature"]
        map_anchor_embed = map_output["anchor_embed"]
        map_classification = map_output["classification"][-1].sigmoid()
        map_anchors = map_output["prediction"][-1]
        map_confidence = map_classification.max(dim=-1).values
        _, (map_instance_feature_selected, map_anchor_embed_selected) = topk(
            map_confidence, self.num_map, map_instance_feature, map_anchor_embed
        )

        # =========== get ego/temporal feature/anchor ===========
        # import ipdb;ipdb.set_trace()
        bs, num_anchor, dim = instance_feature.shape
        device = instance_feature.device
        (
            ego_feature,
            ego_anchor,
            temp_instance_feature,
            temp_anchor,
            temp_mask,
        ) = self.instance_queue.get(
            det_output,
            feature_maps,
            metas,
            bs,
            mask,
            anchor_handler,
        )
        ego_anchor_embed = anchor_encoder(ego_anchor)
        temp_anchor_embed = anchor_encoder(temp_anchor)
        temp_instance_feature = temp_instance_feature.flatten(0, 1)
        temp_anchor_embed = temp_anchor_embed.flatten(0, 1)
        temp_mask = temp_mask.flatten(0, 1)
        # import ipdb;ipdb.set_trace()
        # =========== mode anchor init ===========
        motion_anchor = self.get_motion_anchor(det_classification, det_anchors)
        plan_anchor = torch.tile(
            self.plan_anchor[None], (bs, 1, 1, 1, 1)
        )# bs, cmd_mode, modal_mode, ego_fut_ts, 2
        (
            policy_command_logits,
            policy_behavior_logits,
            policy_command_prob,
            policy_behavior_prob,
        ) = self.predict_rl_policy_context(
            ego_feature,
            ego_anchor_embed,
            instance_feature_selected=instance_feature_selected,
            map_instance_feature_selected=map_instance_feature_selected,
            metas=metas,
        )
        behavior_logits, behavior_prob = self.predict_behavior_policy(
            ego_feature,
            instance_feature_selected,
            map_instance_feature_selected,
            metas,
        )
        if behavior_prob is not None:
            policy_behavior_logits = behavior_logits
            policy_behavior_prob = behavior_prob
        raw_policy_command_prob = policy_command_prob
        policy_command_logits, policy_behavior_logits = (
            self._apply_policy_fixed_mlp_calib(
                policy_command_logits, policy_behavior_logits, metas
            )
        )
        if policy_command_logits is not None:
            policy_command_prob = F.softmax(
                policy_command_logits.float(), dim=-1
            ).to(policy_command_logits.dtype)
        if policy_behavior_logits is not None:
            policy_behavior_prob = F.softmax(
                policy_behavior_logits.float(), dim=-1
            ).to(policy_behavior_logits.dtype)
        command_reference = (
            policy_command_prob
            if policy_command_prob is not None
            else plan_anchor.new_zeros(bs, 3)
        )
        effective_command_prob, effective_cmd = self._resolve_effective_command_prob(
            metas,
            policy_command_prob,
            command_reference,
            bs,
        )
        plan_anchor, rl_anchor_selection = self.select_plan_anchor(
            plan_anchor,
            metas,
            ego_feature,
            ego_anchor_embed,
            instance_feature_selected=instance_feature_selected,
            map_instance_feature_selected=map_instance_feature_selected,
            det_anchor_selected=det_anchors,
            det_confidence_selected=det_confidence,
            command_prob=effective_command_prob,
            behavior_prob=policy_behavior_prob,
        )

        # =========== mode query init ===========
        motion_mode_query = self.motion_anchor_encoder(gen_sineembed_for_position(motion_anchor[..., -1, :]))
        plan_pos = gen_sineembed_for_position(plan_anchor[..., -1, :])
        plan_mode_query = self.plan_anchor_encoder(plan_pos).flatten(1, 2).unsqueeze(1)
        plan_mode_query = self.apply_plan_anchor_fulltraj_query(
            plan_mode_query, plan_anchor
        )

        # # =========== plan query init ===========
        # gt_ego_fut_trajs = metas['gt_ego_fut_trajs']
        # odo_info_fut = self.normalize_ego_fut_trajs(gt_ego_fut_trajs)
        # timesteps = torch.randint(
        #     0, self.diffusion_scheduler.config.num_train_timesteps,
        #     (bs,), device=device
        # )# TODO, only bs timesteps
        # noise = torch.randn(odo_info_fut.shape, device=device)
        # noisy_traj_points = self.diffusion_scheduler.add_noise(
        #     original_samples=odo_info_fut,
        #     noise=noise,
        #     timesteps=timesteps,
        # ).float()
        # noisy_traj_points = torch.clamp(noisy_traj_points, min=-1, max=1)
        # noisy_traj_points = self.denormalize_ego_fut_trajs(noisy_traj_points) # bs, ego_fut_ts, 2
        # noisy_traj_points_cum = noisy_traj_points.cumsum(dim=-2)
        # traj_feature = self.pool_feature_from_traj(noisy_traj_points_cum,metas,feature_maps) # bs,1,2
        # import ipdb;ipdb.set_trace()
        # =========== cat instance and ego ===========
        instance_feature_selected = torch.cat([instance_feature_selected, ego_feature], dim=1)
        anchor_embed_selected = torch.cat([anchor_embed_selected, ego_anchor_embed], dim=1)

        instance_feature = torch.cat([instance_feature, ego_feature], dim=1)
        anchor_embed = torch.cat([anchor_embed, ego_anchor_embed], dim=1)
        # TODO, need to add traj anchor embed into temp_anchor_embed & temp_instance_feature


        # =================== forward the layers ====================
        motion_classification = []
        motion_prediction = []
        planning_classification = []
        planning_prediction = []
        planning_status = []
        # planning_diffusion_loss = []
        # import ipdb;ipdb.set_trace()
        for i, op in enumerate(self.interact_operation_order):
            if self.interact_layers[i] is None:
                continue
            elif op == "temp_gnn":
                instance_feature = self.graph_model(
                    i,
                    instance_feature.flatten(0, 1).unsqueeze(1),
                    temp_instance_feature,
                    temp_instance_feature,
                    query_pos=anchor_embed.flatten(0, 1).unsqueeze(1),
                    key_pos=temp_anchor_embed,
                    key_padding_mask=temp_mask,
                )
                instance_feature = instance_feature.reshape(bs, num_anchor + 1, dim)
            elif op == "gnn":
                instance_feature = self.graph_model(
                    i,
                    instance_feature,
                    instance_feature_selected,
                    instance_feature_selected,
                    query_pos=anchor_embed,
                    key_pos=anchor_embed_selected,
                )
            elif op == "norm" or op == "ffn":
                instance_feature = self.interact_layers[i](instance_feature)
            elif op == "cross_gnn":
                instance_feature = self.interact_layers[i](
                    instance_feature,
                    key=map_instance_feature_selected,
                    query_pos=anchor_embed,
                    key_pos=map_anchor_embed_selected,
                )
            elif op == "refine":
                # import ipdb;ipdb.set_trace()
                motion_query = motion_mode_query + (instance_feature + anchor_embed)[:, :num_anchor].unsqueeze(2)
                plan_query = plan_mode_query + (instance_feature + anchor_embed)[:, num_anchor:].unsqueeze(2) 
                (
                    motion_cls,
                    motion_reg,
                    plan_cls,
                    plan_reg,
                    plan_status,
                ) = self.interact_layers[i](
                    motion_query,
                    plan_query,
                    instance_feature[:, num_anchor:],
                    anchor_embed[:, num_anchor:],
                    metas,
                )
                motion_classification.append(motion_cls)
                motion_prediction.append(motion_reg)
                planning_classification.append(plan_cls)
                planning_prediction.append(plan_reg)
                planning_status.append(plan_status)
        self.instance_queue.cache_motion(instance_feature[:, :num_anchor], det_output, metas)
        self.instance_queue.cache_planning(instance_feature[:, num_anchor:], plan_status)

        motion_output = {
            "classification": motion_classification,
            "prediction": motion_prediction,
            "period": self.instance_queue.period,
            "anchor_queue": self.instance_queue.anchor_queue,
        }
        planning_output = {
            "classification": planning_classification,
            "prediction": planning_prediction,
            "status": planning_status,
            "period": self.instance_queue.ego_period,
            "anchor_queue": self.instance_queue.ego_anchor_queue,
            "rl_anchor_selection": rl_anchor_selection,
            "policy_command_logits": policy_command_logits,
            "policy_behavior_logits": policy_behavior_logits,
            "raw_policy_command_prob": raw_policy_command_prob,
            "policy_command_prob": effective_command_prob,
            "policy_behavior_prob": policy_behavior_prob,
            "effective_command_prob": effective_command_prob,
        }
        planning_output.update(self._latest_policy_fixed_mlp_extras)

        if self.enable_benchmark_profile:
            self._benchmark_sync()
            self.latest_benchmark_profile["interact_time"] = (
                time.perf_counter() - interact_start
            )
            self._benchmark_sync()
            diffusion_start = time.perf_counter()

        # =================== diffusion part ====================
        step_num = 2
        # global_cond=(instance_feature + anchor_embed)[:, :num_anchor].mean(dim=1)
        # _, (instance_feature_selected, anchor_embed_selected) = topk(
        #     det_confidence, self.num_det, instance_feature[:,:num_anchor], anchor_embed[:,:num_anchor]
        # )
        device = instance_feature.device
        # img = torch.randn(bs*self.ego_fut_mode, self.ego_fut_ts, 2).to(device)
        # import ipdb;ipdb.set_trace()
        self.diffusion_scheduler.set_timesteps(1000, device)
        step_ratio = 40 / step_num
        roll_timesteps = (np.arange(0, step_num) * step_ratio).round()[::-1].copy().astype(np.int64)
        roll_timesteps = torch.from_numpy(roll_timesteps).to(device)
        # truncate the timesteps to 40

        plan_nav_query = plan_query.squeeze(1)
        plan_nav_query = plan_nav_query.view(bs,3,self.ego_fut_mode,-1)
        bs_indices = torch.arange(bs, device=plan_query.device)
        use_soft_command = (
            self.rl_policy_context_soft_command_test
            and policy_command_prob is not None
            and effective_command_prob is not None
            and not is_forced_command_mode()
        )
        if use_soft_command:
            command_weight = effective_command_prob.to(plan_nav_query.dtype)
            cmd_plan_nav_query = (
                plan_nav_query * command_weight[:, :, None, None]
            ).sum(dim=1)
            cmd_plan_anchor = (
                plan_anchor * command_weight[:, :, None, None, None]
            ).sum(dim=1)
        else:
            if is_forced_command_mode():
                if self.rl_policy_context_require_pred_cmd:
                    mode = get_command_mode()
                    raise RuntimeError(
                        "Forced command mode is disabled when "
                        "rl_policy_context_require_pred_cmd=True; "
                        f"got PLANNING_COMMAND_MODE={mode!r}."
                    )
                cmd = resolve_planning_command(
                    metas, plan_query.device, bs, mutate=True
                )
            elif effective_command_prob is not None:
                cmd = effective_cmd
            else:
                cmd = metas['gt_ego_fut_cmd'].argmax(dim=-1)
            cmd_plan_nav_query = plan_nav_query[bs_indices, cmd]
            cmd_plan_anchor = plan_anchor[bs_indices, cmd]
        # import ipdb;ipdb.set_trace()

        zeros_cat = torch.zeros(bs, self.ego_fut_mode, 1, 2, device=device)
        cmd_plan_anchor = torch.cat([zeros_cat,cmd_plan_anchor], dim=2)
        tgt_cmd_plan_anchor = cmd_plan_anchor[:,:,1:,:] - cmd_plan_anchor[:,:,:-1,:]

        diff_planning_prediction = []
        diff_planning_classification = []
        repeat_ego_anchor_embed = ego_anchor_embed.repeat(1,self.ego_fut_mode,1)

        img = self.normalize_ego_fut_trajs(tgt_cmd_plan_anchor)
        noise = torch.randn(img.shape, device=device)
        trunc_timesteps = torch.ones((bs,), device=device, dtype=torch.long) * 8
        img = self.diffusion_scheduler.add_noise(original_samples=img, noise=noise, timesteps=trunc_timesteps)
        img = img.view(bs*self.ego_fut_mode, self.ego_fut_ts, 2)

        # import ipdb;ipdb.set_trace()
        for k in roll_timesteps[:]:
            x_boxes = torch.clamp(img, min=-1, max=1)
            noisy_traj_points = self.denormalize_ego_fut_trajs(x_boxes)
            traj_pos_embed = gen_sineembed_for_position(noisy_traj_points,hidden_dim=128)
            traj_pos_embed = traj_pos_embed.flatten(-2)
            traj_feature = self.plan_pos_encoder(traj_pos_embed)
            traj_feature = traj_feature.view(bs,self.ego_fut_mode,-1)
            # noisy_traj_points_cum = noisy_traj_points.cumsum(dim=-2)
            # traj_feature = self.pool_feature_from_traj(noisy_traj_points_cum,metas,feature_maps)
            timesteps = k
            if not torch.is_tensor(timesteps):
                # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
                timesteps = torch.tensor([timesteps], dtype=torch.long, device=img.device)
            elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
                timesteps = timesteps[None].to(img.device)
            # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
            timesteps = timesteps.expand(img.shape[0])
            time_embed = self.time_mlp(timesteps)
            # import ipdb;ipdb.set_trace()
            diff_plan_reg = noisy_traj_points
            for i, op in enumerate(self.diff_operation_order):
                if self.diff_layers[i] is None:
                    continue
                elif op == "traj_pooler":
                    # import ipdb;ipdb.set_trace()
                    if len(diff_plan_reg.shape) != 3:
                        # import ipdb;ipdb.set_trace()
                        diff_plan_reg = diff_plan_reg[:,:,-self.ego_fut_mode:,].flatten(0,2)
                    traj_feature = self.diff_layers[i](traj_feature,diff_plan_reg,metas,feature_maps,modal_num=self.ego_fut_mode)
                    # import ipdb;ipdb.set_trace()
                elif op == "self_attn":
                    traj_feature = self.diff_layers[i](
                        traj_feature,
                        traj_feature,
                        traj_feature,
                    )
                elif op == "modulation":
                    
                    traj_feature = self.diff_layers[i](
                        traj_feature,
                        time_embed.view(bs,self.ego_fut_mode,-1),
                        global_cond=global_cond if self.diff_layers[i].if_global_cond else None,
                    )
                elif op == "agent_cross_gnn":
                    traj_feature = self.diff_graph_model(
                        i,
                        traj_feature,
                        instance_feature_selected,
                        instance_feature_selected,
                        query_pos=repeat_ego_anchor_embed,
                        key_pos=anchor_embed_selected,
                    )
                elif op == "map_cross_gnn":
                    traj_feature = self.diff_layers[i](
                        traj_feature,
                        map_instance_feature_selected,
                        map_instance_feature_selected,
                        query_pos=repeat_ego_anchor_embed,
                        key_pos=map_anchor_embed_selected,
                    )
                elif op == "anchor_cross_gnn":
                    traj_feature = self.diff_layers[i](
                        traj_feature,
                        key=cmd_plan_nav_query,
                        value=cmd_plan_nav_query,
                    )
                elif op == "norm" or op == "ffn":
                    traj_feature = self.diff_layers[i](traj_feature)
                elif op == "diff_refine":
                    # import ipdb;ipdb.set_trace()
                    diff_plan_reg, diff_plan_cls = self.diff_layers[i](
                        traj_feature,
                    )
            # import ipdb;ipdb.set_trace()
            if len(diff_plan_reg.shape) != 3:
                # import ipdb;ipdb.set_trace()
                diff_plan_reg = diff_plan_reg[:,:,-self.ego_fut_mode:,].flatten(0,2)
            x_start = diff_plan_reg
            x_start = self.normalize_ego_fut_trajs(x_start)
            # inverse diffusion step (remove noise)
            img = self.diffusion_scheduler.step(
                model_output=x_start,
                timestep=k,
                sample=img
            ).prev_sample
        # diffusion_output_x = img[:, :, 0:1]
        # diffusion_output_x = diffusion_output_x * 3

        # diffusion_output_y = img[:, :, 1:2]
        # diffusion_output_y = (diffusion_output_y + 1) / 2 * 8.1 - 0.5
        # plan_reg = torch.cat([diffusion_output_x, diffusion_output_y], dim=2)
        diff_planning_prediction.append(diff_plan_reg.reshape(bs, 1, self.ego_fut_mode, self.ego_fut_ts, 2)\
                                        .repeat(1,3,1,1,1).view(bs,1,3*self.ego_fut_mode,self.ego_fut_ts,2))
        diff_planning_classification.append(diff_plan_cls)
        planning_output["prediction"] = diff_planning_prediction
        planning_output["classification"] = diff_planning_classification

        if self.enable_benchmark_profile:
            self._benchmark_sync()
            self.latest_benchmark_profile["diffusion_time"] = (
                time.perf_counter() - diffusion_start
            )

        return motion_output, planning_output

    def loss(self,
        motion_model_outs, 
        planning_model_outs,
        data, 
        motion_loss_cache
    ):
        loss = {}
        motion_loss = self.loss_motion(motion_model_outs, data, motion_loss_cache)
        loss.update(motion_loss)
        planning_loss = self.loss_planning(planning_model_outs, data)
        loss.update(planning_loss)
        return loss

    @force_fp32(apply_to=("model_outs"))
    def loss_motion(self, model_outs, data, motion_loss_cache):
        cls_scores = model_outs["classification"]
        reg_preds = model_outs["prediction"]
        output = {}
        for decoder_idx, (cls, reg) in enumerate(
            zip(cls_scores, reg_preds)
        ):
            (
                cls_target, 
                cls_weight, 
                reg_pred, 
                reg_target, 
                reg_weight, 
                num_pos
            ) = self.motion_sampler.sample(
                reg,
                data["gt_agent_fut_trajs"],
                data["gt_agent_fut_masks"],
                motion_loss_cache,
            )
            num_pos = max(reduce_mean(num_pos), 1.0)

            cls = cls.flatten(end_dim=1)
            cls_target = cls_target.flatten(end_dim=1)
            cls_weight = cls_weight.flatten(end_dim=1)
            cls_loss = self.motion_loss_cls(cls, cls_target, weight=cls_weight, avg_factor=num_pos)

            reg_weight = reg_weight.flatten(end_dim=1)
            reg_pred = reg_pred.flatten(end_dim=1)
            reg_target = reg_target.flatten(end_dim=1)
            reg_weight = reg_weight.unsqueeze(-1)
            reg_pred = reg_pred.cumsum(dim=-2)
            reg_target = reg_target.cumsum(dim=-2)
            reg_loss = self.motion_loss_reg(
                reg_pred, reg_target, weight=reg_weight, avg_factor=num_pos
            )

            output.update(
                {
                    f"motion_loss_cls_{decoder_idx}": cls_loss,
                    f"motion_loss_reg_{decoder_idx}": reg_loss,
                }
            )

        return output

    @force_fp32(apply_to=("model_outs"))
    def loss_planning(self, model_outs, data):
        # import ipdb;ipdb.set_trace()
        cls_scores = model_outs["classification"]
        reg_preds = model_outs["prediction"]
        status_preds = model_outs["status"]
        # diffusion_losses = model_outs["diffusion_loss"]
        diffusion_predictions = model_outs["diffusion_prediction"]
        diffusion_classification = model_outs["diffusion_classification"]
        tgt_cmd_plan_anchor = model_outs["tgt_cmd_plan_anchor"]
        output = {}
        behavior_logits = model_outs.get("policy_behavior_logits")
        if (
            behavior_logits is not None
            and self.behavior_loss_weight > 0
            and (
                "gt_ego_behavior" in data
                or "gt_policy_behavior" in data
                or "policy_behavior" in data
            )
        ):
            behavior_target = data.get(
                "gt_ego_behavior",
                data.get("gt_policy_behavior", data.get("policy_behavior")),
            )
            behavior_target = behavior_target.to(
                device=behavior_logits.device
            ).long().reshape(-1)
            valid = behavior_target != self.behavior_ignore_index
            behavior_valid = data.get("gt_ego_behavior_valid", None)
            if behavior_valid is not None:
                behavior_valid = behavior_valid.to(
                    device=behavior_logits.device
                ).reshape(-1)
                valid = valid & (behavior_valid > 0.5)
            if valid.any():
                class_weight = None
                if self.behavior_loss_class_weight_tensor.numel() > 0:
                    class_weight = self.behavior_loss_class_weight_tensor.to(
                        device=behavior_logits.device,
                        dtype=behavior_logits.float().dtype,
                    )
                behavior_loss = F.cross_entropy(
                    behavior_logits.float()[valid],
                    behavior_target[valid],
                    weight=class_weight,
                )
                behavior_acc = (
                    behavior_logits.float()[valid].argmax(dim=-1)
                    == behavior_target[valid]
                ).float().mean()
            else:
                behavior_loss = behavior_logits.sum() * 0.0
                behavior_acc = behavior_logits.new_zeros(())
            output["planning_loss_policy_behavior"] = (
                behavior_loss * self.behavior_loss_weight
            )
            output["planning_policy_behavior_acc"] = behavior_acc.detach()
        # import ipdb;ipdb.set_trace()
        for decoder_idx, (cls, reg, status) in enumerate(
            zip(cls_scores, reg_preds, status_preds)
        ):
            if cls is None and reg is None:
                status_loss = self.plan_loss_status(status.squeeze(1), data['ego_status'])
                output.update(
                    {
                        # f"planning_loss_cls_{decoder_idx}": cls_loss,
                        # f"planning_loss_reg_{decoder_idx}": reg_loss,
                        f"planning_loss_status_{decoder_idx}": status_loss,
                        # f"planning_loss_reg_diffusion_{decoder_idx}": diff_reg_loss,
                    }
                )
            else:
                (
                    cls,
                    cls_target, 
                    cls_weight, 
                    reg_pred, 
                    reg_target, 
                    reg_weight, 
                ) = self.planning_sampler.sample(
                    cls,
                    reg,
                    data['gt_ego_fut_trajs'],
                    data['gt_ego_fut_masks'],
                    data,
                )
                cls = cls.flatten(end_dim=1)
                cls_target = cls_target.flatten(end_dim=1)
                cls_weight = cls_weight.flatten(end_dim=1)
                cls_loss = self.plan_loss_cls(cls, cls_target, weight=cls_weight)

                reg_weight = reg_weight.flatten(end_dim=1)
                reg_pred = reg_pred.flatten(end_dim=1)
                reg_target = reg_target.flatten(end_dim=1)
                reg_weight = reg_weight.unsqueeze(-1)

                reg_loss = self.plan_loss_reg(
                    reg_pred, reg_target, weight=reg_weight
                )
                status_loss = self.plan_loss_status(status.squeeze(1), data['ego_status'])


                output.update(
                    {
                        f"planning_loss_cls_{decoder_idx}": cls_loss,
                        f"planning_loss_reg_{decoder_idx}": reg_loss,
                        f"planning_loss_status_{decoder_idx}": status_loss,
                        # f"planning_loss_reg_diffusion_{decoder_idx}": diff_reg_loss,
                    }
                )
        # import ipdb;ipdb.set_trace()
        for decoder_idx, (diffusion_prediction, diffusion_classification) in enumerate(
            zip(diffusion_predictions, diffusion_classification)
        ):

            (
                cls,
                cls_target, 
                cls_weight, 
                reg_pred, 
                reg_target, 
                reg_weight, 
            ) = self.planning_sampler.sample(
                diffusion_classification,
                diffusion_prediction,
                tgt_cmd_plan_anchor,
                data['gt_ego_fut_trajs'],
                data['gt_ego_fut_masks'],
                data,
            )
            cls = cls.flatten(end_dim=1)
            cls_target = cls_target.flatten(end_dim=1)
            cls_weight = cls_weight.flatten(end_dim=1)
            cls_loss = self.plan_loss_cls(cls, cls_target, weight=cls_weight)

            reg_weight = reg_weight.flatten(end_dim=1)
            reg_pred = reg_pred.flatten(end_dim=1)
            reg_target = reg_target.flatten(end_dim=1)
            reg_weight = reg_weight.unsqueeze(-1)

            reg_loss = self.plan_loss_reg(
                reg_pred, reg_target, weight=reg_weight
            )

            output.update(
                {
                    f"planning_loss_reg_diffusion_{decoder_idx}": reg_loss,
                    f"planning_loss_cls_diffusion_{decoder_idx}": cls_loss,
                }
            )
        policy_command_logits = model_outs.get("policy_command_logits")
        if (
            policy_command_logits is not None
            and self.rl_policy_context_command_loss_weight > 0
        ):
            command_target = data["gt_ego_fut_cmd"].argmax(dim=-1).long()
            command_loss = F.cross_entropy(
                policy_command_logits.float(), command_target
            )
            output["policy_command_loss"] = (
                command_loss * self.rl_policy_context_command_loss_weight
            )

        policy_behavior_logits = model_outs.get("policy_behavior_logits")
        if (
            policy_behavior_logits is not None
            and self.rl_policy_context_behavior_loss_weight > 0
            and "gt_ego_behavior" in data
        ):
            behavior_target = data["gt_ego_behavior"].long().reshape(-1)
            behavior_valid = data.get("gt_ego_behavior_valid")
            if behavior_valid is None:
                behavior_valid = behavior_target >= 0
            else:
                behavior_valid = behavior_valid.reshape(-1).float() > 0
            behavior_valid = behavior_valid & (behavior_target >= 0)
            if behavior_valid.any():
                behavior_loss = F.cross_entropy(
                    policy_behavior_logits.float()[behavior_valid],
                    behavior_target[behavior_valid],
                )
                output["policy_behavior_loss"] = (
                    behavior_loss * self.rl_policy_context_behavior_loss_weight
                )

        rl_anchor_selection = model_outs.get("rl_anchor_selection")
        if (
            self.rl_anchor_selector is not None
            and rl_anchor_selection is not None
            and "per_command" not in rl_anchor_selection
        ):
            diffusion_prediction = (
                diffusion_predictions[-1] if len(diffusion_predictions) > 0 else None
            )
            diffusion_cls = (
                model_outs["diffusion_classification"][-1]
                if len(model_outs["diffusion_classification"]) > 0
                else None
            )
            selector_command_prob = model_outs.get("effective_command_prob")
            if (
                selector_command_prob is None
                and self.rl_policy_context_require_pred_cmd
            ):
                raise RuntimeError(
                    "rl_anchor_selector loss requires predicted command_prob "
                    "when rl_policy_context_require_pred_cmd=True."
                )
            output.update(
                self.rl_anchor_selector.loss(
                    rl_anchor_selection,
                    diffusion_prediction,
                    data,
                    diffusion_cls,
                    command_prob=selector_command_prob,
                )
            )
        return output

    @force_fp32(apply_to=("model_outs"))
    def post_process(
        self, 
        det_output,
        motion_output,
        planning_output,
        data,
    ):
        motion_result = self.motion_decoder.decode(
            det_output["classification"],
            det_output["prediction"],
            det_output.get("instance_id"),
            det_output.get("quality"),
            motion_output,
        )
        planning_result = self.planning_decoder.decode(
            det_output,
            motion_output,
            planning_output, 
            data,
        )

        return motion_result, planning_result

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.runner import BaseModule
from mmcv.cnn.bricks.registry import PLUGIN_LAYERS

X, Y, Z, W, L, H, SIN_YAW, COS_YAW, VX, VY, VZ = list(range(11))


def _mean_pool(x):
    if x is None:
        return None
    return x.mean(dim=1)


@PLUGIN_LAYERS.register_module()
class SequentialAnchorSelector(BaseModule):
    """Sequential policy for choosing ego planning anchors.

    The selector mirrors MVSelect's idea: maintain the already selected set as
    state, score the remaining candidates, and choose one action per step.  The
    candidate bank is command-aware, with shape ``[num_cmd, num_candidates,
    ego_fut_ts, 2]``.
    """

    def __init__(
        self,
        candidate_anchor,
        embed_dims=256,
        ego_status_dim=10,
        num_select=6,
        hidden_dims=256,
        prior_weight=4.0,
        prior_topk=0,
        epsilon=0.05,
        sample_train=True,
        gamma=0.99,
        reward_l2_weight=1.0,
        reward_anchor_l2_weight=0.25,
        reward_collision_weight=1.0,
        reward_drift_weight=0.0,
        collision_margin=2.0,
        collision_temperature=0.5,
        collision_late_weight=1.0,
        collision_box_proxy=False,
        collision_hard_reward=False,
        use_fut_boxes_reward=False,
        metric_time_weight=False,
        reward_box_topk=0,
        reward_box_max_dist=0.0,
        agent_yaw_mode="static",
        direct_surrogate_loss_weight=0.0,
        direct_surrogate_l2_weight=0.0,
        direct_surrogate_collision_weight=1.0,
        ego_length=4.084,
        ego_width=1.85,
        obstacle_context_dim=9,
        obstacle_topk=16,
        obstacle_rank_mode="confidence",
        obstacle_logit_weight=0.0,
        force_obstacle_risk=False,
        use_candidate_obstacle_features=False,
        candidate_obstacle_feature_dim=8,
        candidate_obstacle_feature_scale=1.0,
        candidate_obstacle_zero_init=False,
        use_candidate_map_features=False,
        candidate_map_feature_dim=8,
        candidate_map_feature_scale=1.0,
        candidate_map_zero_init=False,
        candidate_map_feature_mode="distance",
        use_candidate_geometry_features=False,
        candidate_geometry_feature_dim=14,
        candidate_geometry_feature_scale=1.0,
        candidate_geometry_zero_init=False,
        use_selected_relation_features=False,
        selected_relation_feature_dim=8,
        selected_relation_feature_scale=1.0,
        selected_relation_zero_init=False,
        use_policy_context=False,
        policy_context_scale=1.0,
        policy_context_zero_init=True,
        command_context_dim=3,
        behavior_context_dim=7,
        selected_diversity_logit_weight=0.0,
        selected_diversity_min_dist=2.0,
        selected_diversity_temperature=0.75,
        candidate_context_warmup_steps=0,
        use_slot_query_context=False,
        slot_query_context_scale=1.0,
        slot_query_zero_init=False,
        use_slot_prototype_context=False,
        slot_prototype_context_scale=1.0,
        prototype_prior_weight=0.0,
        prototype_prior_topk=0,
        prior_eval_weight=None,
        prior_train_drop_prob=0.0,
        obstacle_margin=0.5,
        obstacle_temperature=1.0,
        safety_gate=False,
        safety_gate_margin=0.0,
        safety_gate_temperature=0.05,
        safety_gate_min_mix=0.0,
        entropy_weight=0.01,
        value_weight=0.5,
        policy_weight=1.0,
        td_weight=0.0,
        all_action_value_weight=0.0,
        all_action_collision_weight=0.0,
        all_action_target_mode="coverage",
        selected_mode_value_weight=0.0,
        metric_bc_weight=0.0,
        metric_action_topk=1,
        metric_rank_loss_weight=0.0,
        metric_rank_temperature=0.25,
        metric_pairwise_rank_loss_weight=0.0,
        metric_pairwise_margin=0.0,
        metric_pairwise_min_gap=0.0,
        train_metric_action_prob=0.0,
        train_metric_action_prob_end=None,
        train_metric_action_prob_decay_steps=0,
        train_metric_action_prob_warmup_steps=0,
        train_metric_action_collision_weight=None,
        anchor_step_weight=0.0,
        diffusion_cls_metric_loss_weight=0.0,
        diffusion_cls_metric_temperature=0.25,
        reward_mode="absolute",
        use_target_value=False,
        target_update_momentum=0.995,
        selection_mode="actor",
        selected_state_mode="mean",
        score_fusion="add",
        eval_beam_size=1,
        policy_zero_init_after_load=False,
        sort_selected_anchors="none",
        loss_weight=1.0,
        gate_mode="learned",
        max_anchor_mix=1.0,
        keep_base_modes=0,
        early_anchor_lock_steps=0,
        gate_init_bias=0.0,
        pretrained=None,
        init_cfg=None,
    ):
        super(SequentialAnchorSelector, self).__init__(init_cfg)
        anchors = np.load(candidate_anchor).astype(np.float32)
        if anchors.ndim != 4:
            raise ValueError(
                "candidate_anchor must have shape [cmd, candidates, ts, 2], "
                f"got {anchors.shape}"
            )
        if anchors.shape[-1] != 2:
            raise ValueError("candidate_anchor last dimension must be xy=2")
        if num_select > anchors.shape[1]:
            raise ValueError("num_select cannot exceed candidate count")

        self.num_cmd, self.num_candidates, self.ego_fut_ts, _ = anchors.shape
        self.num_select = num_select
        self.embed_dims = embed_dims
        self.hidden_dims = hidden_dims
        self.prior_weight = prior_weight
        self.prior_topk = prior_topk
        self.epsilon = epsilon
        self.sample_train = sample_train
        self.gamma = gamma
        self.reward_l2_weight = reward_l2_weight
        self.reward_anchor_l2_weight = reward_anchor_l2_weight
        self.reward_collision_weight = reward_collision_weight
        self.reward_drift_weight = reward_drift_weight
        self.collision_margin = collision_margin
        self.collision_temperature = collision_temperature
        self.collision_late_weight = collision_late_weight
        self.collision_box_proxy = collision_box_proxy
        self.collision_hard_reward = collision_hard_reward
        self.use_fut_boxes_reward = use_fut_boxes_reward
        self.metric_time_weight = metric_time_weight
        self.reward_box_topk = reward_box_topk
        self.reward_box_max_dist = reward_box_max_dist
        self.agent_yaw_mode = agent_yaw_mode
        self.direct_surrogate_loss_weight = direct_surrogate_loss_weight
        self.direct_surrogate_l2_weight = direct_surrogate_l2_weight
        self.direct_surrogate_collision_weight = direct_surrogate_collision_weight
        self.ego_length = ego_length
        self.ego_width = ego_width
        self.obstacle_context_dim = obstacle_context_dim
        self.obstacle_topk = obstacle_topk
        self.obstacle_rank_mode = obstacle_rank_mode
        self.obstacle_logit_weight = obstacle_logit_weight
        self.force_obstacle_risk = force_obstacle_risk
        self.use_candidate_obstacle_features = use_candidate_obstacle_features
        self.candidate_obstacle_feature_dim = candidate_obstacle_feature_dim
        self.candidate_obstacle_feature_scale = candidate_obstacle_feature_scale
        self.candidate_obstacle_zero_init = candidate_obstacle_zero_init
        self.use_candidate_map_features = use_candidate_map_features
        self.candidate_map_feature_dim = candidate_map_feature_dim
        self.candidate_map_feature_scale = candidate_map_feature_scale
        self.candidate_map_zero_init = candidate_map_zero_init
        self.candidate_map_feature_mode = candidate_map_feature_mode
        self.use_candidate_geometry_features = use_candidate_geometry_features
        self.candidate_geometry_feature_dim = candidate_geometry_feature_dim
        self.candidate_geometry_feature_scale = candidate_geometry_feature_scale
        self.candidate_geometry_zero_init = candidate_geometry_zero_init
        self.use_selected_relation_features = use_selected_relation_features
        self.selected_relation_feature_dim = selected_relation_feature_dim
        self.selected_relation_feature_scale = selected_relation_feature_scale
        self.selected_relation_zero_init = selected_relation_zero_init
        self.use_policy_context = bool(use_policy_context)
        self.policy_context_scale = float(policy_context_scale)
        self.policy_context_zero_init = bool(policy_context_zero_init)
        self.command_context_dim = int(command_context_dim)
        self.behavior_context_dim = int(behavior_context_dim)
        self.selected_diversity_logit_weight = selected_diversity_logit_weight
        self.selected_diversity_min_dist = selected_diversity_min_dist
        self.selected_diversity_temperature = selected_diversity_temperature
        self.candidate_context_warmup_steps = candidate_context_warmup_steps
        self.use_slot_query_context = use_slot_query_context
        self.slot_query_context_scale = slot_query_context_scale
        self.slot_query_zero_init = slot_query_zero_init
        self.use_slot_prototype_context = use_slot_prototype_context
        self.slot_prototype_context_scale = slot_prototype_context_scale
        self.prototype_prior_weight = prototype_prior_weight
        self.prototype_prior_topk = prototype_prior_topk
        self.prior_eval_weight = prior_weight if prior_eval_weight is None else prior_eval_weight
        self.prior_train_drop_prob = prior_train_drop_prob
        self.obstacle_margin = obstacle_margin
        self.obstacle_temperature = obstacle_temperature
        self.safety_gate = safety_gate
        self.safety_gate_margin = safety_gate_margin
        self.safety_gate_temperature = safety_gate_temperature
        self.safety_gate_min_mix = safety_gate_min_mix
        self.entropy_weight = entropy_weight
        self.value_weight = value_weight
        self.policy_weight = policy_weight
        self.td_weight = td_weight
        self.all_action_value_weight = all_action_value_weight
        self.all_action_collision_weight = all_action_collision_weight
        self.all_action_target_mode = all_action_target_mode
        self.selected_mode_value_weight = selected_mode_value_weight
        self.metric_bc_weight = metric_bc_weight
        self.metric_action_topk = metric_action_topk
        self.metric_rank_loss_weight = metric_rank_loss_weight
        self.metric_rank_temperature = metric_rank_temperature
        self.metric_pairwise_rank_loss_weight = metric_pairwise_rank_loss_weight
        self.metric_pairwise_margin = metric_pairwise_margin
        self.metric_pairwise_min_gap = metric_pairwise_min_gap
        self.train_metric_action_prob = train_metric_action_prob
        self.train_metric_action_prob_end = (
            train_metric_action_prob
            if train_metric_action_prob_end is None
            else train_metric_action_prob_end
        )
        self.train_metric_action_prob_decay_steps = train_metric_action_prob_decay_steps
        self.train_metric_action_prob_warmup_steps = (
            train_metric_action_prob_warmup_steps
        )
        self.train_metric_action_collision_weight = (
            all_action_collision_weight
            if train_metric_action_collision_weight is None
            else train_metric_action_collision_weight
        )
        self.anchor_step_weight = anchor_step_weight
        self.diffusion_cls_metric_loss_weight = float(
            diffusion_cls_metric_loss_weight
        )
        self.diffusion_cls_metric_temperature = float(
            diffusion_cls_metric_temperature
        )
        self.reward_mode = reward_mode
        self.use_target_value = use_target_value
        self.target_update_momentum = target_update_momentum
        self.selection_mode = selection_mode
        self.selected_state_mode = selected_state_mode
        self.score_fusion = score_fusion
        self.eval_beam_size = eval_beam_size
        self.policy_zero_init_after_load = policy_zero_init_after_load
        self.sort_selected_anchors = sort_selected_anchors
        self.loss_weight = loss_weight
        self.gate_mode = gate_mode
        self.max_anchor_mix = max_anchor_mix
        self.keep_base_modes = keep_base_modes
        self.early_anchor_lock_steps = early_anchor_lock_steps
        self.gate_init_bias = gate_init_bias
        self.pretrained = pretrained
        if self.selection_mode not in ("actor", "q_value"):
            raise ValueError("selection_mode must be 'actor' or 'q_value'")
        if self.selected_state_mode not in ("mean", "gru"):
            raise ValueError("selected_state_mode must be 'mean' or 'gru'")
        if self.score_fusion not in ("add", "concat"):
            raise ValueError("score_fusion must be 'add' or 'concat'")
        if self.eval_beam_size < 1:
            raise ValueError("eval_beam_size must be >= 1")
        if self.sort_selected_anchors not in ("none", "endpoint_yx", "endpoint_xy"):
            raise ValueError(
                "sort_selected_anchors must be 'none', 'endpoint_yx', or 'endpoint_xy'"
            )
        if self.sort_selected_anchors != "none" and self.gate_mode != "none":
            raise ValueError("sort_selected_anchors is only supported with gate_mode='none'")
        if self.gate_mode not in ("learned", "none", "fixed"):
            raise ValueError("gate_mode must be 'learned', 'none', or 'fixed'")
        if self.reward_mode not in ("absolute", "improvement"):
            raise ValueError("reward_mode must be 'absolute' or 'improvement'")
        if self.all_action_target_mode not in ("coverage", "candidate"):
            raise ValueError(
                "all_action_target_mode must be 'coverage' or 'candidate'"
            )
        if self.agent_yaw_mode not in ("static", "future_direction"):
            raise ValueError("agent_yaw_mode must be 'static' or 'future_direction'")
        if self.obstacle_rank_mode not in ("confidence", "conf_distance"):
            raise ValueError(
                "obstacle_rank_mode must be 'confidence' or 'conf_distance'"
            )
        if self.candidate_map_feature_mode not in ("distance", "distance_heading"):
            raise ValueError(
                "candidate_map_feature_mode must be 'distance' or 'distance_heading'"
            )
        if not 0.0 <= self.prior_train_drop_prob <= 1.0:
            raise ValueError("prior_train_drop_prob must be in [0, 1]")
        if not 0.0 <= self.train_metric_action_prob <= 1.0:
            raise ValueError("train_metric_action_prob must be in [0, 1]")
        if not 0.0 <= self.train_metric_action_prob_end <= 1.0:
            raise ValueError("train_metric_action_prob_end must be in [0, 1]")
        if self.train_metric_action_prob_decay_steps < 0:
            raise ValueError("train_metric_action_prob_decay_steps must be non-negative")
        if self.train_metric_action_prob_warmup_steps < 0:
            raise ValueError("train_metric_action_prob_warmup_steps must be non-negative")
        if self.candidate_context_warmup_steps < 0:
            raise ValueError("candidate_context_warmup_steps must be non-negative")
        if self.metric_rank_temperature <= 0:
            raise ValueError("metric_rank_temperature must be positive")
        if self.metric_action_topk < 1:
            raise ValueError("metric_action_topk must be >= 1")
        if self.metric_pairwise_min_gap < 0:
            raise ValueError("metric_pairwise_min_gap must be non-negative")
        if self.diffusion_cls_metric_temperature <= 0:
            raise ValueError("diffusion_cls_metric_temperature must be positive")

        self.register_buffer("candidate_anchor", torch.from_numpy(anchors))
        self.register_buffer(
            "slot_prototype_anchor",
            torch.from_numpy(self._build_slot_prototype_anchor(anchors, num_select)),
        )
        self.register_buffer(
            "_metric_action_schedule_step",
            torch.zeros((), dtype=torch.long),
            persistent=False,
        )

        flat_anchor_dim = self.ego_fut_ts * 2
        self.anchor_encoder = nn.Sequential(
            nn.Linear(flat_anchor_dim, hidden_dims),
            nn.LayerNorm(hidden_dims),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims, embed_dims),
        )
        self.ego_proj = nn.Linear(embed_dims, embed_dims)
        self.det_proj = nn.Linear(embed_dims, embed_dims)
        self.map_proj = nn.Linear(embed_dims, embed_dims)
        self.obstacle_proj = nn.Sequential(
            nn.Linear(obstacle_context_dim, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        self.candidate_obstacle_proj = nn.Sequential(
            nn.Linear(candidate_obstacle_feature_dim, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        self.candidate_map_proj = nn.Sequential(
            nn.Linear(candidate_map_feature_dim, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        self.candidate_geometry_proj = nn.Sequential(
            nn.Linear(candidate_geometry_feature_dim, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        self.selected_relation_proj = nn.Sequential(
            nn.Linear(selected_relation_feature_dim, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        self.policy_context_proj = nn.Sequential(
            nn.Linear(
                self.command_context_dim + self.behavior_context_dim, embed_dims
            ),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        self.status_proj = nn.Sequential(
            nn.Linear(ego_status_dim, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, embed_dims),
        )
        self.cmd_emb = nn.Embedding(self.num_cmd, embed_dims)
        self.step_emb = nn.Embedding(num_select, embed_dims)
        self.slot_query = nn.Embedding(num_select, embed_dims)
        self.slot_context_proj = nn.Linear(embed_dims, embed_dims)
        self.selected_proj = nn.Linear(embed_dims, embed_dims)
        self.selected_gru = nn.GRUCell(embed_dims, embed_dims)
        self.policy_head = nn.Sequential(
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims, 1),
        )
        self.value_head = nn.Sequential(
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims, 1),
        )
        self.target_value_head = copy.deepcopy(self.value_head)
        for param in self.target_value_head.parameters():
            param.requires_grad_(False)
        self._target_value_ready = False
        self.gate_head = nn.Sequential(
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims, 1),
        )
        concat_score_dim = embed_dims * 3
        self.concat_policy_head = nn.Sequential(
            nn.LayerNorm(concat_score_dim),
            nn.Linear(concat_score_dim, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims, 1),
        )
        self.concat_value_head = nn.Sequential(
            nn.LayerNorm(concat_score_dim),
            nn.Linear(concat_score_dim, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims, 1),
        )
        self.concat_target_value_head = copy.deepcopy(self.concat_value_head)
        for param in self.concat_target_value_head.parameters():
            param.requires_grad_(False)
        self.concat_gate_head = nn.Sequential(
            nn.LayerNorm(concat_score_dim),
            nn.Linear(concat_score_dim, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dims, 1),
        )
        if self.selection_mode == "q_value":
            for param in self.policy_head.parameters():
                param.requires_grad_(False)
            for param in self.concat_policy_head.parameters():
                param.requires_grad_(False)
        if self.selected_state_mode != "gru":
            for param in self.selected_gru.parameters():
                param.requires_grad_(False)
        if self.gate_mode in ("none", "fixed"):
            for param in self.gate_head.parameters():
                param.requires_grad_(False)
            for param in self.concat_gate_head.parameters():
                param.requires_grad_(False)
        if self.score_fusion == "add":
            for module in (
                self.concat_policy_head,
                self.concat_value_head,
                self.concat_target_value_head,
                self.concat_gate_head,
            ):
                for param in module.parameters():
                    param.requires_grad_(False)
        else:
            for module in (
                self.policy_head,
                self.value_head,
                self.target_value_head,
                self.gate_head,
            ):
                for param in module.parameters():
                    param.requires_grad_(False)
        if (self.obstacle_topk <= 0 or self.obstacle_logit_weight <= 0) and not self.safety_gate:
            for param in self.obstacle_proj.parameters():
                param.requires_grad_(False)
        if not self.use_candidate_obstacle_features:
            for param in self.candidate_obstacle_proj.parameters():
                param.requires_grad_(False)
        if not self.use_candidate_map_features:
            for param in self.candidate_map_proj.parameters():
                param.requires_grad_(False)
        if not self.use_candidate_geometry_features:
            for param in self.candidate_geometry_proj.parameters():
                param.requires_grad_(False)
        if not self.use_selected_relation_features:
            for param in self.selected_relation_proj.parameters():
                param.requires_grad_(False)
        if not self.use_policy_context:
            for param in self.policy_context_proj.parameters():
                param.requires_grad_(False)
        if not self.use_slot_query_context:
            self.slot_query.weight.requires_grad_(False)
            for param in self.slot_context_proj.parameters():
                param.requires_grad_(False)
        self.context_norm = nn.LayerNorm(embed_dims)
        self.init_weights()

    @staticmethod
    def _build_slot_prototype_anchor(anchors, num_select):
        prototypes = []
        for cmd_anchors in anchors:
            flat = cmd_anchors.reshape(cmd_anchors.shape[0], -1)
            scale = flat.std(axis=0, keepdims=True)
            scale = np.where(scale < 1e-3, 1.0, scale)
            norm_flat = (flat - flat.mean(axis=0, keepdims=True)) / scale

            mean_dist = np.linalg.norm(
                norm_flat - norm_flat.mean(axis=0, keepdims=True), axis=1
            )
            selected = [int(mean_dist.argmin())]
            min_dist = np.linalg.norm(
                norm_flat - norm_flat[selected[-1]][None], axis=1
            )
            while len(selected) < num_select:
                index = int(min_dist.argmax())
                selected.append(index)
                dist = np.linalg.norm(norm_flat - norm_flat[index][None], axis=1)
                min_dist = np.minimum(min_dist, dist)

            proto = cmd_anchors[selected]
            final_xy = proto[:, -1]
            order = np.lexsort((final_xy[:, 0], final_xy[:, 1]))
            prototypes.append(proto[order])
        return np.stack(prototypes).astype(np.float32)

    def _sync_target_value_head(self):
        if self.score_fusion == "concat":
            self.concat_target_value_head.load_state_dict(
                self.concat_value_head.state_dict()
            )
        else:
            self.target_value_head.load_state_dict(self.value_head.state_dict())
        self._target_value_ready = True

    @torch.no_grad()
    def _ema_update_target_value_head(self):
        momentum = self.target_update_momentum
        target_head = (
            self.concat_target_value_head
            if self.score_fusion == "concat"
            else self.target_value_head
        )
        value_head = (
            self.concat_value_head
            if self.score_fusion == "concat"
            else self.value_head
        )
        for target_param, online_param in zip(
            target_head.parameters(), value_head.parameters()
        ):
            target_param.data.mul_(momentum).add_(
                online_param.data, alpha=1.0 - momentum
            )

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.slot_query.weight)
        if self.slot_query_zero_init:
            nn.init.zeros_(self.slot_query.weight)
        # Start from the geometric prior so an untrained selector behaves like
        # the original six-anchor policy instead of random exploration.
        self._zero_policy_output()
        last_gate = self.gate_head[-1]
        nn.init.zeros_(last_gate.weight)
        nn.init.constant_(last_gate.bias, self.gate_init_bias)
        if self.candidate_obstacle_zero_init:
            last_candidate_obstacle = self.candidate_obstacle_proj[-1]
            nn.init.zeros_(last_candidate_obstacle.weight)
            nn.init.zeros_(last_candidate_obstacle.bias)
        if self.candidate_map_zero_init:
            self._zero_candidate_map_projection()
        if self.candidate_geometry_zero_init:
            self._zero_candidate_geometry_projection()
        if self.selected_relation_zero_init:
            self._zero_selected_relation_projection()
        if self.policy_context_zero_init:
            self._zero_policy_context_projection()
        self._sync_target_value_head()
        if self.pretrained:
            checkpoint = torch.load(self.pretrained, map_location="cpu")
            state_dict = checkpoint.get("state_dict", checkpoint)
            prefix = "head.motion_plan_head.rl_anchor_selector."
            if any(key.startswith(prefix) for key in state_dict):
                state_dict = {
                    key[len(prefix):]: value
                    for key, value in state_dict.items()
                    if key.startswith(prefix)
                }
            missing, unexpected = self.load_state_dict(state_dict, strict=False)
            if unexpected:
                raise RuntimeError(
                    f"Unexpected keys in selector checkpoint: {unexpected}"
                )
            if any(key.startswith("target_value_head.") for key in missing):
                self._sync_target_value_head()

    def _zero_candidate_map_projection(self):
        last_candidate_map = self.candidate_map_proj[-1]
        nn.init.zeros_(last_candidate_map.weight)
        nn.init.zeros_(last_candidate_map.bias)

    def _zero_policy_output(self):
        last_policy = self.policy_head[-1]
        nn.init.zeros_(last_policy.weight)
        nn.init.zeros_(last_policy.bias)
        last_concat_policy = self.concat_policy_head[-1]
        nn.init.zeros_(last_concat_policy.weight)
        nn.init.zeros_(last_concat_policy.bias)

    def _zero_candidate_geometry_projection(self):
        last_candidate_geometry = self.candidate_geometry_proj[-1]
        nn.init.zeros_(last_candidate_geometry.weight)
        nn.init.zeros_(last_candidate_geometry.bias)

    def _zero_selected_relation_projection(self):
        last_selected_relation = self.selected_relation_proj[-1]
        nn.init.zeros_(last_selected_relation.weight)
        nn.init.zeros_(last_selected_relation.bias)

    def _zero_policy_context_projection(self):
        last_policy_context = self.policy_context_proj[-1]
        nn.init.zeros_(last_policy_context.weight)
        nn.init.zeros_(last_policy_context.bias)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        local_state = {}
        local_state.update(dict(self.named_parameters()))
        local_state.update(dict(self.named_buffers()))
        for name, tensor in local_state.items():
            key = prefix + name
            if key not in state_dict:
                continue
            if tuple(state_dict[key].shape) != tuple(tensor.shape):
                state_dict.pop(key)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._target_value_ready = False
        if self.candidate_map_zero_init:
            self._zero_candidate_map_projection()
        if self.candidate_geometry_zero_init:
            self._zero_candidate_geometry_projection()
        if self.policy_context_zero_init:
            self._zero_policy_context_projection()
        if self.policy_zero_init_after_load:
            self._zero_policy_output()
        if self.slot_query_zero_init:
            nn.init.zeros_(self.slot_query.weight)

    def _build_context(
        self,
        cmd,
        ego_feature,
        ego_anchor_embed,
        instance_feature_selected=None,
        map_instance_feature_selected=None,
        ego_status=None,
        obstacle_context=None,
        command_prob=None,
        behavior_prob=None,
    ):
        context = self.cmd_emb(cmd)

        ego_terms = []
        if ego_feature is not None:
            ego_terms.append(ego_feature.squeeze(1))
        if ego_anchor_embed is not None:
            ego_terms.append(ego_anchor_embed.squeeze(1))
        if ego_terms:
            context = context + self.ego_proj(torch.stack(ego_terms).mean(dim=0))

        det_ctx = _mean_pool(instance_feature_selected)
        if det_ctx is not None:
            context = context + self.det_proj(det_ctx)

        map_ctx = _mean_pool(map_instance_feature_selected)
        if map_ctx is not None:
            context = context + self.map_proj(map_ctx)

        if ego_status is not None:
            context = context + self.status_proj(ego_status.float())

        if obstacle_context is not None:
            context = context + self.obstacle_proj(obstacle_context.float())

        if self.use_policy_context:
            policy_terms = []
            if self.command_context_dim > 0:
                if command_prob is None:
                    command_prob = context.new_zeros(
                        context.shape[0], self.command_context_dim
                    )
                command_prob = command_prob.to(device=context.device).float()
                if command_prob.shape[-1] < self.command_context_dim:
                    pad = command_prob.new_zeros(
                        command_prob.shape[0],
                        self.command_context_dim - command_prob.shape[-1],
                    )
                    command_prob = torch.cat([command_prob, pad], dim=-1)
                policy_terms.append(command_prob[:, : self.command_context_dim])
            if self.behavior_context_dim > 0:
                if behavior_prob is None:
                    behavior_prob = context.new_zeros(
                        context.shape[0], self.behavior_context_dim
                    )
                behavior_prob = behavior_prob.to(device=context.device).float()
                if behavior_prob.shape[-1] < self.behavior_context_dim:
                    pad = behavior_prob.new_zeros(
                        behavior_prob.shape[0],
                        self.behavior_context_dim - behavior_prob.shape[-1],
                    )
                    behavior_prob = torch.cat([behavior_prob, pad], dim=-1)
                policy_terms.append(behavior_prob[:, : self.behavior_context_dim])
            if policy_terms:
                policy_context = torch.cat(policy_terms, dim=-1)
            else:
                policy_context = context.new_zeros(context.shape[0], 0)
            context = context + self.policy_context_scale * self.policy_context_proj(
                policy_context
            ).to(context.dtype)

        return self.context_norm(context)

    @staticmethod
    def _anchor_delta(anchor):
        zeros = anchor.new_zeros(anchor.shape[:-2] + (1, anchor.shape[-1]))
        anchor_with_origin = torch.cat([zeros, anchor], dim=-2)
        return anchor_with_origin[..., 1:, :] - anchor_with_origin[..., :-1, :]

    def _normalize_command_prob(self, command_prob, bs, device):
        if command_prob is None:
            return None
        if command_prob.shape[-1] != self.num_cmd:
            return None
        prob = command_prob.detach().to(device=device, dtype=torch.float32)
        prob = torch.nan_to_num(prob, nan=0.0, posinf=0.0, neginf=0.0)
        prob = prob.clamp(min=0.0)
        denom = prob.sum(dim=-1, keepdim=True)
        fallback = F.one_hot(prob.argmax(dim=-1), self.num_cmd).float()
        prob = torch.where(denom > 1e-6, prob / denom.clamp(min=1e-6), fallback)
        if prob.shape[0] != bs:
            return None
        return prob

    def _candidate_counts_from_prob(self, command_prob, total):
        raw = command_prob * float(total)
        counts = torch.floor(raw).long()
        remainder = total - counts.sum(dim=-1)
        fractions = raw - counts.float()
        order = fractions.argsort(dim=-1, descending=True)
        for batch_idx in range(command_prob.shape[0]):
            num_extra = int(remainder[batch_idx].item())
            if num_extra > 0:
                counts[batch_idx, order[batch_idx, :num_extra]] += 1
        return counts

    def _command_weighted_candidates(self, command_prob, dtype, device, bs):
        prob = self._normalize_command_prob(command_prob, bs, device)
        if prob is None:
            return None
        bank = self.candidate_anchor.to(device=device, dtype=dtype)
        counts = self._candidate_counts_from_prob(prob, self.num_candidates)
        rows = []
        top_cmd = prob.argmax(dim=-1)
        for batch_idx in range(bs):
            pieces = []
            for cmd_idx in range(self.num_cmd):
                count = int(counts[batch_idx, cmd_idx].item())
                if count > 0:
                    pieces.append(bank[cmd_idx, :count])
            if pieces:
                row = torch.cat(pieces, dim=0)
            else:
                row = bank[top_cmd[batch_idx], :0]
            if row.shape[0] < self.num_candidates:
                pad_count = self.num_candidates - row.shape[0]
                row = torch.cat(
                    [row, bank[top_cmd[batch_idx], :pad_count]],
                    dim=0,
                )
            elif row.shape[0] > self.num_candidates:
                row = row[: self.num_candidates]
            rows.append(row)
        return torch.stack(rows, dim=0)

    def _command_weighted_base_anchor(self, base_plan_anchor, cmd, command_prob, bs):
        prob = self._normalize_command_prob(command_prob, bs, base_plan_anchor.device)
        if (
            prob is not None
            and base_plan_anchor.dim() == 5
            and base_plan_anchor.shape[1] == self.num_cmd
        ):
            weight = prob.to(base_plan_anchor.dtype)[:, :, None, None, None]
            return (base_plan_anchor * weight).sum(dim=1)
        batch_idx = torch.arange(bs, device=cmd.device)
        return base_plan_anchor[batch_idx, cmd]

    def _current_metric_action_prob(self):
        if not self.training or self.train_metric_action_prob_decay_steps <= 0:
            return self.train_metric_action_prob
        step = int(self._metric_action_schedule_step.item())
        step = max(0, step - int(self.train_metric_action_prob_warmup_steps))
        frac = min(
            step / float(max(1, self.train_metric_action_prob_decay_steps)),
            1.0,
        )
        start = float(self.train_metric_action_prob)
        end = float(self.train_metric_action_prob_end)
        return start + (end - start) * frac

    def _candidate_context_scale_factor(self):
        if not self.training or self.candidate_context_warmup_steps <= 0:
            return 1.0
        step = int(self._metric_action_schedule_step.item())
        return min(step / float(max(1, self.candidate_context_warmup_steps)), 1.0)

    def _step_prior(self, candidates, base_anchor, step):
        # One geometric prior per original mode keeps the untrained selector
        # close to the baseline ordering: step i chooses a candidate near base i.
        target = base_anchor[:, step].unsqueeze(1)
        dist = torch.linalg.norm(candidates - target, dim=-1).mean(dim=-1)
        scale = dist.detach().mean(dim=1, keepdim=True).clamp(min=1.0)
        return -dist / scale

    def _step_candidate_mask(self, candidates, base_anchor, step):
        if base_anchor is None:
            return None
        if self.prior_topk <= 0 or self.prior_topk >= candidates.shape[1]:
            return None
        target = base_anchor[:, step].unsqueeze(1)
        dist = torch.linalg.norm(candidates - target, dim=-1).mean(dim=-1)
        topk = min(self.prior_topk, candidates.shape[1])
        indices = dist.topk(topk, dim=1, largest=False).indices
        mask = torch.zeros_like(dist, dtype=torch.bool)
        mask.scatter_(1, indices, True)
        return mask

    def _prototype_step_prior(self, candidates, cmd, step):
        target = self.slot_prototype_anchor.to(
            device=candidates.device, dtype=candidates.dtype
        )[cmd, step].unsqueeze(1)
        dist = torch.linalg.norm(candidates - target, dim=-1).mean(dim=-1)
        scale = dist.detach().mean(dim=1, keepdim=True).clamp(min=1.0)
        return -dist / scale

    def _prototype_step_candidate_mask(self, candidates, cmd, step):
        if self.prototype_prior_topk <= 0:
            return None
        if self.prototype_prior_topk >= candidates.shape[1]:
            return None
        target = self.slot_prototype_anchor.to(
            device=candidates.device, dtype=candidates.dtype
        )[cmd, step].unsqueeze(1)
        dist = torch.linalg.norm(candidates - target, dim=-1).mean(dim=-1)
        topk = min(self.prototype_prior_topk, candidates.shape[1])
        indices = dist.topk(topk, dim=1, largest=False).indices
        mask = torch.zeros_like(dist, dtype=torch.bool)
        mask.scatter_(1, indices, True)
        return mask

    def _prepare_obstacles(
        self, det_anchor_selected, det_confidence_selected, with_yaw=False
    ):
        if det_anchor_selected is None:
            return None
        if det_anchor_selected.shape[-1] <= VY:
            return None

        det_anchor_selected = det_anchor_selected.detach()
        if det_confidence_selected is None:
            det_confidence_selected = det_anchor_selected.new_ones(
                det_anchor_selected.shape[:2]
            )
        else:
            det_confidence_selected = det_confidence_selected.detach()
            if det_confidence_selected.dim() == 3:
                det_confidence_selected = det_confidence_selected.squeeze(-1)

        keep = min(self.obstacle_topk, det_anchor_selected.shape[1])
        if keep <= 0:
            return None
        if keep < det_anchor_selected.shape[1]:
            rank_score = det_confidence_selected
            if self.obstacle_rank_mode == "conf_distance":
                centers_for_rank = det_anchor_selected[..., [X, Y]]
                dist_for_rank = torch.linalg.norm(centers_for_rank, dim=-1)
                rank_score = rank_score / (dist_for_rank + 1.0)
            _, indices = torch.topk(rank_score, keep, dim=1)
            batch_idx = torch.arange(
                det_anchor_selected.shape[0], device=det_anchor_selected.device
            )
            det_anchor_selected = det_anchor_selected[batch_idx[:, None], indices]
            det_confidence_selected = det_confidence_selected[
                batch_idx[:, None], indices
            ]

        centers = det_anchor_selected[..., [X, Y]]
        sizes = det_anchor_selected[..., [W, L]].exp().clamp(min=0.1, max=12.0)
        velocity = det_anchor_selected[..., [VX, VY]].clamp(min=-20.0, max=20.0)
        confidence = det_confidence_selected.clamp(min=0.0, max=1.0)
        if not with_yaw:
            return centers, sizes, velocity, confidence

        if det_anchor_selected.shape[-1] > COS_YAW:
            yaw = torch.atan2(
                det_anchor_selected[..., SIN_YAW],
                det_anchor_selected[..., COS_YAW],
            )
        else:
            yaw = centers.new_zeros(centers.shape[:-1])
        return centers, sizes, velocity, confidence, yaw

    def _obstacle_context(self, det_anchor_selected, det_confidence_selected):
        if self.obstacle_logit_weight <= 0 and not self.safety_gate:
            return None
        obstacles = self._prepare_obstacles(
            det_anchor_selected, det_confidence_selected
        )
        if obstacles is None:
            return None

        centers, sizes, velocity, confidence = obstacles
        dist = torch.linalg.norm(centers, dim=-1).clamp(min=1e-3)
        weights = confidence / (dist + 1.0)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-3)

        mean_center = (centers * weights[..., None]).sum(dim=1) / 30.0
        mean_size = (sizes * weights[..., None]).sum(dim=1) / 8.0
        mean_velocity = (velocity * weights[..., None]).sum(dim=1) / 10.0
        min_dist = dist.min(dim=1).values.unsqueeze(-1) / 50.0
        max_conf = confidence.max(dim=1).values.unsqueeze(-1)
        density = (confidence > 0.05).float().mean(dim=1, keepdim=True)
        return torch.cat(
            [
                mean_center,
                mean_size,
                mean_velocity,
                min_dist,
                max_conf,
                density,
            ],
            dim=-1,
        )

    def _candidate_obstacle_risk(
        self, candidates, det_anchor_selected, det_confidence_selected
    ):
        if self.obstacle_logit_weight <= 0 and not self.force_obstacle_risk:
            return None
        obstacles = self._prepare_obstacles(
            det_anchor_selected, det_confidence_selected
        )
        if obstacles is None:
            return None

        centers, sizes, velocity, confidence = obstacles
        time = torch.arange(
            1,
            candidates.shape[-2] + 1,
            device=candidates.device,
            dtype=candidates.dtype,
        ) * 0.5
        obstacle_pos = centers[:, None, :, None, :] + (
            velocity[:, None, :, None, :] * time[None, None, None, :, None]
        )
        ego_pos = candidates[:, :, None]
        dist = torch.linalg.norm(ego_pos - obstacle_pos, dim=-1)

        obstacle_radius = 0.5 * torch.linalg.norm(sizes, dim=-1)
        ego_radius = candidates.new_tensor(
            0.5 * (self.ego_length**2 + self.ego_width**2) ** 0.5
        )
        overlap = (
            ego_radius
            + obstacle_radius[:, None, :, None]
            + self.obstacle_margin
            - dist
        )
        risk = torch.sigmoid(
            overlap / max(self.obstacle_temperature, 1e-6)
        ) * confidence[:, None, :, None]
        risk = risk.amax(dim=2)
        weights = self._time_weights(
            risk.shape[-1], device=risk.device, dtype=risk.dtype
        )
        return (risk * weights).sum(dim=-1) / weights.sum().clamp(min=1e-6)

    def _candidate_box_obstacle_features(
        self, candidates, centers, sizes, velocity, confidence, yaw
    ):
        bs, num_candidates, num_steps, _ = candidates.shape
        time = torch.arange(
            1,
            num_steps + 1,
            device=candidates.device,
            dtype=candidates.dtype,
        ) * 0.5
        obstacle_pos = centers[:, None, :, None, :] + (
            velocity[:, None, :, None, :] * time[None, None, None, :, None]
        )

        flat_candidates = candidates.reshape(bs * num_candidates, num_steps, 2)
        ego_yaw = self._trajectory_yaw(flat_candidates).reshape(
            bs, num_candidates, num_steps
        )
        ego_cos = torch.cos(ego_yaw)
        ego_sin = torch.sin(ego_yaw)
        ego_center = candidates.clone()
        ego_center[..., 0] = ego_center[..., 0] + 0.5 * ego_cos
        ego_center[..., 1] = ego_center[..., 1] + 0.5 * ego_sin
        ego_center = ego_center[:, :, None]

        ego_x = torch.stack([ego_cos, ego_sin], dim=-1)[:, :, None]
        ego_y = torch.stack([-ego_sin, ego_cos], dim=-1)[:, :, None]

        agent_cos = torch.cos(yaw).to(dtype=candidates.dtype)
        agent_sin = torch.sin(yaw).to(dtype=candidates.dtype)
        agent_x = torch.stack([agent_cos, agent_sin], dim=-1)[:, None, :, None]
        agent_y = torch.stack([-agent_sin, agent_cos], dim=-1)[:, None, :, None]

        delta = obstacle_pos - ego_center
        ego_half = candidates.new_tensor([self.ego_length * 0.5, self.ego_width * 0.5])
        agent_half = sizes[:, None, :, None, :].to(dtype=candidates.dtype) * 0.5

        overlaps = []
        for axis in (ego_x, ego_y, agent_x, agent_y):
            center_dist = (delta * axis).sum(dim=-1).abs()
            ego_extent = (
                ego_half[0] * (ego_x * axis).sum(dim=-1).abs()
                + ego_half[1] * (ego_y * axis).sum(dim=-1).abs()
            )
            agent_extent = (
                agent_half[..., 0] * (agent_x * axis).sum(dim=-1).abs()
                + agent_half[..., 1] * (agent_y * axis).sum(dim=-1).abs()
            )
            overlaps.append(ego_extent + agent_extent - center_dist)

        min_overlap = torch.stack(overlaps, dim=-1).amin(dim=-1)
        box_risk = torch.sigmoid(
            (min_overlap + self.obstacle_margin)
            / max(self.obstacle_temperature, 1e-6)
        )
        box_risk = box_risk * confidence[:, None, :, None].to(dtype=box_risk.dtype)
        risk_by_time = box_risk.amax(dim=2)
        time_weights = self._time_weights(
            num_steps, device=candidates.device, dtype=candidates.dtype
        )
        weighted_risk = (
            risk_by_time * time_weights
        ).sum(dim=-1) / time_weights.sum().clamp(min=1e-6)
        max_risk = risk_by_time.amax(dim=-1)
        horizon_risks = []
        for horizon_idx in (1, 3, 5):
            horizon_idx = min(horizon_idx, num_steps - 1)
            horizon_risks.append(risk_by_time[..., : horizon_idx + 1].mean(dim=-1))
        max_overlap = min_overlap.amax(dim=2).amax(dim=-1).clamp(
            min=-10.0, max=10.0
        ) / 10.0
        return torch.stack(
            [weighted_risk, max_risk, *horizon_risks, max_overlap], dim=-1
        )

    def _candidate_obstacle_features(
        self, candidates, det_anchor_selected, det_confidence_selected
    ):
        if not self.use_candidate_obstacle_features:
            return None
        want_box_features = self.candidate_obstacle_feature_dim > 12
        obstacles = self._prepare_obstacles(
            det_anchor_selected,
            det_confidence_selected,
            with_yaw=want_box_features,
        )
        if obstacles is None:
            return None

        if want_box_features:
            centers, sizes, velocity, confidence, yaw = obstacles
        else:
            centers, sizes, velocity, confidence = obstacles
            yaw = None
        time = torch.arange(
            1,
            candidates.shape[-2] + 1,
            device=candidates.device,
            dtype=candidates.dtype,
        ) * 0.5
        obstacle_pos = centers[:, None, :, None, :] + (
            velocity[:, None, :, None, :] * time[None, None, None, :, None]
        )
        ego_pos = candidates[:, :, None]
        delta = obstacle_pos - ego_pos
        dist = torch.linalg.norm(delta, dim=-1).clamp(min=1e-3)

        obstacle_radius = 0.5 * torch.linalg.norm(sizes, dim=-1)
        ego_radius = candidates.new_tensor(
            0.5 * (self.ego_length**2 + self.ego_width**2) ** 0.5
        )
        clearance = dist - (
            ego_radius + obstacle_radius[:, None, :, None] + self.obstacle_margin
        )
        risk = torch.sigmoid(
            -clearance / max(self.obstacle_temperature, 1e-6)
        ) * confidence[:, None, :, None]
        risk_by_time = risk.amax(dim=2)
        time_weights = self._time_weights(
            risk_by_time.shape[-1],
            device=risk_by_time.device,
            dtype=risk_by_time.dtype,
        )

        weighted_risk = (
            risk_by_time * time_weights
        ).sum(dim=-1) / time_weights.sum().clamp(min=1e-6)
        max_risk = risk_by_time.amax(dim=-1)
        split = max(1, risk_by_time.shape[-1] // 2)
        third = max(1, risk_by_time.shape[-1] // 3)
        early_risk = risk_by_time[..., :third].mean(dim=-1)
        mid_risk = risk_by_time[..., third : 2 * third].mean(dim=-1)
        late_risk = risk_by_time[..., split:].mean(dim=-1)
        danger_time = risk_by_time.argmax(dim=-1).to(risk_by_time.dtype)
        danger_time = danger_time / max(risk_by_time.shape[-1] - 1, 1)
        min_clearance = clearance.amin(dim=(2, 3)).clamp(min=-10.0, max=20.0) / 10.0

        norm = risk.sum(dim=(2, 3), keepdim=True).clamp(min=1e-3)
        risk_weight = risk / norm
        rel_pos = (delta * risk_weight[..., None]).sum(dim=(2, 3)) / 20.0
        rel_vel = (
            velocity[:, None, :, None, :] * risk_weight[..., None]
        ).sum(dim=(2, 3)) / 10.0
        ego_velocity = self._anchor_delta(candidates) / 0.5
        rel_velocity = velocity[:, None, :, None, :] - ego_velocity[:, :, None]
        closing_speed = -(
            delta * rel_velocity
        ).sum(dim=-1) / dist
        closing_speed = (
            closing_speed.clamp(min=-20.0, max=20.0) * risk_weight
        ).sum(dim=(2, 3)) / 10.0

        features = torch.cat(
            [
                weighted_risk.unsqueeze(-1),
                max_risk.unsqueeze(-1),
                late_risk.unsqueeze(-1),
                min_clearance.unsqueeze(-1),
                rel_pos,
                rel_vel,
                early_risk.unsqueeze(-1),
                mid_risk.unsqueeze(-1),
                danger_time.unsqueeze(-1),
                closing_speed.unsqueeze(-1),
            ],
            dim=-1,
        )
        if want_box_features:
            features = torch.cat(
                [
                    features,
                    self._candidate_box_obstacle_features(
                        candidates, centers, sizes, velocity, confidence, yaw
                    ),
                ],
                dim=-1,
            )
        return features[..., : self.candidate_obstacle_feature_dim].detach()

    def _candidate_map_features(self, candidates, map_anchor_selected):
        if not self.use_candidate_map_features or map_anchor_selected is None:
            return None
        map_anchor_selected = map_anchor_selected.detach()
        if map_anchor_selected.numel() == 0:
            return None

        bs = candidates.shape[0]
        map_pts = map_anchor_selected.to(
            device=candidates.device, dtype=candidates.dtype
        )
        if map_pts.dim() == 3:
            if map_pts.shape[-1] % 2 != 0:
                return None
            map_pts = map_pts.reshape(bs, map_pts.shape[1], -1, 2)
        elif map_pts.dim() == 4 and map_pts.shape[-1] == 2:
            pass
        else:
            return None

        delta = candidates[:, :, :, None, None, :] - map_pts[:, None, None]
        dist = torch.linalg.norm(delta, dim=-1)
        min_dist = dist.amin(dim=(-1, -2)).clamp(max=40.0)

        num_steps = min_dist.shape[-1]
        split = max(1, num_steps // 2)
        third = max(1, num_steps // 3)
        mean_dist = min_dist.mean(dim=-1) / 20.0
        final_dist = min_dist[..., -1] / 20.0
        max_dist = min_dist.amax(dim=-1) / 20.0
        early_dist = min_dist[..., :third].mean(dim=-1) / 20.0
        mid_dist = min_dist[..., third : 2 * third].mean(dim=-1) / 20.0
        late_dist = min_dist[..., split:].mean(dim=-1) / 20.0
        near_ratio = (min_dist < 2.0).float().mean(dim=-1)
        very_near_ratio = (min_dist < 1.0).float().mean(dim=-1)

        if self.candidate_map_feature_mode == "distance_heading":
            flat_dist = dist.reshape(bs, candidates.shape[1], candidates.shape[2], -1)
            nearest_idx = flat_dist.argmin(dim=-1)
            map_delta = map_pts.new_zeros(map_pts.shape)
            if map_pts.shape[-2] > 1:
                map_delta[..., :-1, :] = map_pts[..., 1:, :] - map_pts[..., :-1, :]
                map_delta[..., -1, :] = map_delta[..., -2, :]
            else:
                map_delta[..., 0, 0] = 1.0
            map_yaw = torch.atan2(map_delta[..., 1], map_delta[..., 0])
            map_yaw = map_yaw.reshape(bs, -1)
            nearest_yaw = torch.gather(
                map_yaw[:, None, None].expand_as(flat_dist),
                -1,
                nearest_idx.unsqueeze(-1),
            ).squeeze(-1)
            candidate_delta = self._anchor_delta(candidates)
            candidate_yaw = torch.atan2(candidate_delta[..., 1], candidate_delta[..., 0])
            heading_error = 0.5 * (1.0 - torch.cos(candidate_yaw - nearest_yaw))
            heading_error = heading_error.clamp(min=0.0, max=1.0)
            mean_heading_error = heading_error.mean(dim=-1)
            final_heading_error = heading_error[..., -1]
            features = torch.stack(
                [
                    mean_dist,
                    final_dist,
                    early_dist,
                    mid_dist,
                    late_dist,
                    near_ratio,
                    mean_heading_error,
                    final_heading_error,
                ],
                dim=-1,
            )
        else:
            features = torch.stack(
                [
                    mean_dist,
                    final_dist,
                    max_dist,
                    early_dist,
                    mid_dist,
                    late_dist,
                    near_ratio,
                    very_near_ratio,
                ],
                dim=-1,
            )
        if features.shape[-1] < self.candidate_map_feature_dim:
            features = F.pad(
                features,
                (0, self.candidate_map_feature_dim - features.shape[-1]),
            )
        return features[..., : self.candidate_map_feature_dim].detach()

    def _candidate_geometry_features(self, candidates):
        if not self.use_candidate_geometry_features:
            return None

        delta = self._anchor_delta(candidates)
        step_dist = torch.linalg.norm(delta, dim=-1).clamp(min=1e-4)
        path_length = step_dist.sum(dim=-1)
        final_xy = candidates[..., -1, :]
        final_dist = torch.linalg.norm(final_xy, dim=-1)
        straightness = final_dist / path_length.clamp(min=1e-3)
        final_delta = delta[..., -1, :]
        final_yaw = torch.atan2(final_delta[..., 1], final_delta[..., 0])

        yaw = torch.atan2(delta[..., 1], delta[..., 0])
        if yaw.shape[-1] > 1:
            yaw_diff = yaw[..., 1:] - yaw[..., :-1]
            yaw_diff = torch.atan2(torch.sin(yaw_diff), torch.cos(yaw_diff))
            mean_abs_curvature = yaw_diff.abs().mean(dim=-1)
            signed_curvature = yaw_diff.mean(dim=-1)
        else:
            mean_abs_curvature = yaw.new_zeros(yaw.shape[:-1])
            signed_curvature = yaw.new_zeros(yaw.shape[:-1])

        features = torch.stack(
            [
                final_xy[..., 0] / 30.0,
                final_xy[..., 1] / 15.0,
                final_dist / 30.0,
                path_length / 30.0,
                straightness,
                step_dist.mean(dim=-1) / 5.0,
                step_dist.max(dim=-1).values / 5.0,
                step_dist[..., -1] / 5.0,
                candidates[..., 1].abs().max(dim=-1).values / 8.0,
                candidates[..., 1].abs().mean(dim=-1) / 8.0,
                torch.sin(final_yaw),
                torch.cos(final_yaw),
                mean_abs_curvature / np.pi,
                signed_curvature / np.pi,
            ],
            dim=-1,
        )
        if features.shape[-1] < self.candidate_geometry_feature_dim:
            pad = features.new_zeros(
                *features.shape[:-1],
                self.candidate_geometry_feature_dim - features.shape[-1],
            )
            features = torch.cat([features, pad], dim=-1)
        return features[..., : self.candidate_geometry_feature_dim].detach()

    def _slot_context(self, candidate_feat):
        if not self.use_slot_query_context:
            return None
        bs = candidate_feat.shape[0]
        query = self.slot_query.weight.to(
            device=candidate_feat.device, dtype=candidate_feat.dtype
        )
        query = query.unsqueeze(0).expand(bs, -1, -1)
        scale = float(candidate_feat.shape[-1]) ** -0.5
        attn_logits = torch.einsum("bse,bne->bsn", query, candidate_feat) * scale
        attn = attn_logits.softmax(dim=-1)
        slot_context = torch.einsum("bsn,bne->bse", attn, candidate_feat)
        return self.slot_context_proj(slot_context.float()).to(candidate_feat.dtype)

    def _slot_prototype_context(self, cmd, dtype):
        if not self.use_slot_prototype_context:
            return None
        prototypes = self.slot_prototype_anchor.to(
            device=cmd.device, dtype=dtype
        )[cmd]
        return self.anchor_encoder(prototypes.flatten(2))

    def _selected_relation_features(self, candidates, selected_anchor_history):
        if not self.use_selected_relation_features:
            return None
        bs, num_candidates = candidates.shape[:2]
        if len(selected_anchor_history) == 0:
            return candidates.new_zeros(
                bs, num_candidates, self.selected_relation_feature_dim
            )

        selected = torch.stack(selected_anchor_history, dim=1)
        traj_dist = torch.linalg.norm(
            candidates[:, :, None] - selected[:, None], dim=-1
        ).mean(dim=-1)
        final_dist = torch.linalg.norm(
            candidates[:, :, None, -1] - selected[:, None, :, -1], dim=-1
        )
        last = selected[:, -1]
        last_traj_dist = torch.linalg.norm(candidates - last[:, None], dim=-1).mean(
            dim=-1
        )
        last_final_dist = torch.linalg.norm(
            candidates[:, :, -1] - last[:, None, -1], dim=-1
        )
        min_traj_dist = traj_dist.amin(dim=-1)
        mean_traj_dist = traj_dist.mean(dim=-1)
        min_final_dist = final_dist.amin(dim=-1)
        mean_final_dist = final_dist.mean(dim=-1)
        count = candidates.new_full(
            (bs, num_candidates),
            float(len(selected_anchor_history)) / float(max(self.num_select, 1)),
        )
        duplicate_risk = torch.sigmoid((2.0 - min_traj_dist) / 0.5)
        features = torch.stack(
            [
                min_traj_dist / 10.0,
                mean_traj_dist / 10.0,
                min_final_dist / 15.0,
                mean_final_dist / 15.0,
                last_traj_dist / 10.0,
                last_final_dist / 15.0,
                count,
                duplicate_risk,
            ],
            dim=-1,
        )
        if features.shape[-1] < self.selected_relation_feature_dim:
            pad = features.new_zeros(
                *features.shape[:-1],
                self.selected_relation_feature_dim - features.shape[-1],
            )
            features = torch.cat([features, pad], dim=-1)
        return features[..., : self.selected_relation_feature_dim].detach()

    def _selected_diversity_penalty(self, candidates, selected_anchor_history):
        if self.selected_diversity_logit_weight <= 0:
            return None
        if len(selected_anchor_history) == 0:
            return None

        selected = torch.stack(selected_anchor_history, dim=1)
        traj_dist = torch.linalg.norm(
            candidates[:, :, None] - selected[:, None], dim=-1
        ).mean(dim=-1)
        min_traj_dist = traj_dist.amin(dim=-1)
        temperature = max(float(self.selected_diversity_temperature), 1e-6)
        penalty = torch.sigmoid(
            (float(self.selected_diversity_min_dist) - min_traj_dist)
            / temperature
        )
        return penalty.detach()

    def _sort_selected_anchor_set(self, anchors):
        if self.sort_selected_anchors == "none":
            return anchors
        endpoint = anchors[..., -1, :]
        if self.sort_selected_anchors == "endpoint_yx":
            key = endpoint[..., 1] * 1000.0 + endpoint[..., 0]
        else:
            key = endpoint[..., 0] * 1000.0 + endpoint[..., 1]
        order = key.argsort(dim=1)
        batch_idx = torch.arange(anchors.shape[0], device=anchors.device)
        return anchors[batch_idx[:, None], order]

    def _eval_beam_select(
        self,
        candidates,
        candidate_feat,
        context,
        slot_context,
        slot_prototype_context,
        obstacle_risk,
    ):
        bs, num_candidates = candidates.shape[:2]
        device = candidates.device
        dtype = candidate_feat.dtype
        beam_size = min(int(self.eval_beam_size), num_candidates)
        batch_idx = torch.arange(bs, device=device)

        beam_scores = candidate_feat.new_zeros(bs, 1)
        selected_mask = torch.zeros(bs, 1, num_candidates, device=device, dtype=torch.bool)
        selected_sum = candidate_feat.new_zeros(bs, 1, self.embed_dims)
        selected_gru_state = candidate_feat.new_zeros(bs, 1, self.embed_dims)
        beam_actions = torch.empty(bs, 1, 0, device=device, dtype=torch.long)
        beam_values = candidate_feat.new_zeros(bs, 1, 0)
        beam_history = candidates.new_empty(
            bs, 1, 0, self.ego_fut_ts, candidates.shape[-1]
        )

        for step in range(self.num_select):
            cur_beam = beam_scores.shape[1]
            flat_bs = bs * cur_beam
            if self.selected_state_mode == "gru":
                selected_state = selected_gru_state
            else:
                selected_state = selected_sum / max(step, 1)
            step_state = (
                context[:, None]
                + self.selected_proj(selected_state.reshape(flat_bs, -1)).reshape(
                    bs, cur_beam, -1
                )
                + self.step_emb.weight[step].to(dtype).view(1, 1, -1)
            )
            if slot_context is not None:
                step_state = step_state + (
                    self.slot_query_context_scale * slot_context[:, None, step]
                )
            if slot_prototype_context is not None:
                step_state = step_state + (
                    self.slot_prototype_context_scale
                    * slot_prototype_context[:, None, step]
                )

            step_candidate_feat = candidate_feat[:, None].expand(
                bs, cur_beam, num_candidates, self.embed_dims
            )
            if self.use_selected_relation_features:
                flat_candidates = candidates[:, None].expand(
                    bs, cur_beam, *candidates.shape[1:]
                ).reshape(flat_bs, *candidates.shape[1:])
                flat_history = beam_history.reshape(
                    flat_bs, step, self.ego_fut_ts, candidates.shape[-1]
                )
                relation_history = [flat_history[:, i] for i in range(step)]
                selected_relation_feat = self._selected_relation_features(
                    flat_candidates, relation_history
                )
                if selected_relation_feat is not None:
                    selected_relation_feat = selected_relation_feat.reshape(
                        bs, cur_beam, num_candidates, -1
                    )
                    step_candidate_feat = step_candidate_feat + (
                        self.selected_relation_proj(
                            selected_relation_feat.float()
                        ).to(dtype)
                        * self.selected_relation_feature_scale
                    )

            if self.score_fusion == "concat":
                expanded_step_state = step_state[:, :, None].expand_as(
                    step_candidate_feat
                )
                joint = torch.cat(
                    [
                        step_candidate_feat,
                        expanded_step_state,
                        step_candidate_feat * expanded_step_state,
                    ],
                    dim=-1,
                )
                value_logits = self.concat_value_head(
                    joint.reshape(flat_bs, num_candidates, -1)
                ).squeeze(-1)
            else:
                joint = torch.tanh(step_candidate_feat + step_state[:, :, None])
                value_logits = self.value_head(
                    joint.reshape(flat_bs, num_candidates, -1)
                ).squeeze(-1)
            value_logits = value_logits.reshape(bs, cur_beam, num_candidates)
            logits = value_logits
            if obstacle_risk is not None:
                logits = logits - self.obstacle_logit_weight * obstacle_risk[:, None]
            logits = logits.masked_fill(selected_mask, -1e4)

            total_scores = beam_scores[:, :, None] + logits
            flat_scores = total_scores.reshape(bs, -1)
            next_beam = min(beam_size, flat_scores.shape[1])
            beam_scores, top_flat = flat_scores.topk(next_beam, dim=1)
            parent = top_flat // num_candidates
            action = top_flat % num_candidates

            selected_mask = selected_mask[batch_idx[:, None], parent].clone()
            selected_mask.scatter_(2, action.unsqueeze(-1), True)
            selected_sum = selected_sum[batch_idx[:, None], parent]
            selected_gru_state = selected_gru_state[batch_idx[:, None], parent]
            prev_actions = beam_actions[batch_idx[:, None], parent]
            prev_values = beam_values[batch_idx[:, None], parent]
            prev_history = beam_history[batch_idx[:, None], parent]

            selected_feat = candidate_feat[batch_idx[:, None], action]
            selected_sum = selected_sum + selected_feat
            if self.selected_state_mode == "gru":
                selected_gru_state = self.selected_gru(
                    selected_feat.reshape(-1, self.embed_dims).float(),
                    selected_gru_state.reshape(-1, self.embed_dims).float(),
                ).to(dtype).reshape(bs, next_beam, self.embed_dims)

            chosen_values = value_logits.reshape(bs, -1).gather(1, top_flat)
            beam_actions = torch.cat([prev_actions, action.unsqueeze(-1)], dim=2)
            beam_values = torch.cat([prev_values, chosen_values.unsqueeze(-1)], dim=2)
            chosen_anchor = candidates[batch_idx[:, None], action]
            beam_history = torch.cat([prev_history, chosen_anchor.unsqueeze(2)], dim=2)

        actions = beam_actions[:, 0]
        values = beam_values[:, 0]
        raw_selected_anchor = candidates[batch_idx[:, None], actions]
        if self.sort_selected_anchors != "none":
            raw_selected_anchor = self._sort_selected_anchor_set(raw_selected_anchor)
        mix_ratio = raw_selected_anchor.new_ones(bs, self.num_select)
        zeros = values.new_zeros(bs, self.num_select)
        selection_info = {
            "actions": actions,
            "selected_anchors": raw_selected_anchor,
            "raw_selected_anchors": raw_selected_anchor,
            "base_anchors": raw_selected_anchor.detach(),
            "mix_ratio": mix_ratio,
            "log_probs": zeros,
            "values": values,
            "state_values": values,
            "target_state_values": values.detach(),
            "entropies": zeros,
            "obstacle_risk": obstacle_risk,
            "candidate_anchors": candidates,
            "candidate_metric_cost": None,
            "all_values": values.new_zeros(bs, self.num_select, num_candidates),
            "available_masks": torch.ones(
                bs, self.num_select, num_candidates, device=device, dtype=torch.bool
            ),
            "safety_scale": None,
            "metric_action_prob": raw_selected_anchor.new_zeros(()),
            "eval_beam_score": beam_scores[:, 0].detach(),
        }
        return raw_selected_anchor, selection_info

    def forward(
        self,
        cmd,
        base_plan_anchor,
        ego_feature,
        ego_anchor_embed,
        instance_feature_selected=None,
        map_instance_feature_selected=None,
        map_anchor_selected=None,
        ego_status=None,
        det_anchor_selected=None,
        det_confidence_selected=None,
        gt_ego_fut_trajs=None,
        gt_ego_fut_masks=None,
        fut_boxes=None,
        command_prob=None,
        behavior_prob=None,
    ):
        bs = cmd.shape[0]
        device = cmd.device
        batch_idx = torch.arange(bs, device=device)
        candidates = self._command_weighted_candidates(
            command_prob, base_plan_anchor.dtype, device, bs
        )
        if candidates is None:
            candidates = self.candidate_anchor.to(
                device=device, dtype=base_plan_anchor.dtype
            )
            candidates = candidates[cmd]
        num_candidates = candidates.shape[1]
        metric_action_prob = self._current_metric_action_prob()
        if self.training:
            self._metric_action_schedule_step.add_(1)
        context_scale = self._candidate_context_scale_factor()
        needs_base_anchor = (
            self.prior_weight != 0
            or self.prior_topk > 0
            or self.gate_mode != "none"
            or self.safety_gate
            or self.early_anchor_lock_steps > 0
            or self.keep_base_modes > 0
            or self.reward_drift_weight > 0
        )
        base_anchor = (
            self._command_weighted_base_anchor(base_plan_anchor, cmd, command_prob, bs)
            if needs_base_anchor
            else None
        )

        candidate_feat = self.anchor_encoder(candidates.flatten(2))
        candidate_geometry_feat = self._candidate_geometry_features(candidates)
        if candidate_geometry_feat is not None:
            candidate_feat = candidate_feat + self.candidate_geometry_proj(
                candidate_geometry_feat.float()
            ).to(candidate_feat.dtype) * (
                self.candidate_geometry_feature_scale * context_scale
            )
        candidate_obstacle_feat = self._candidate_obstacle_features(
            candidates, det_anchor_selected, det_confidence_selected
        )
        if candidate_obstacle_feat is not None:
            candidate_feat = candidate_feat + self.candidate_obstacle_proj(
                candidate_obstacle_feat.float()
            ).to(candidate_feat.dtype) * (
                self.candidate_obstacle_feature_scale * context_scale
            )
        candidate_map_feat = self._candidate_map_features(
            candidates, map_anchor_selected
        )
        if candidate_map_feat is not None:
            candidate_feat = candidate_feat + self.candidate_map_proj(
                candidate_map_feat.float()
            ).to(candidate_feat.dtype) * (
                self.candidate_map_feature_scale * context_scale
            )
        if self.training and self.use_target_value and not self._target_value_ready:
            self._sync_target_value_head()
        prior_keep = None
        if (
            self.training
            and self.prior_train_drop_prob > 0
            and self.prior_weight != 0
            and base_anchor is not None
        ):
            prior_keep = (
                torch.rand(bs, 1, device=device) >= self.prior_train_drop_prob
            ).to(candidate_feat.dtype)
        slot_context = self._slot_context(candidate_feat)
        context = self._build_context(
            cmd,
            ego_feature,
            ego_anchor_embed,
            instance_feature_selected,
            map_instance_feature_selected,
            ego_status,
            self._obstacle_context(det_anchor_selected, det_confidence_selected),
            command_prob=command_prob,
            behavior_prob=behavior_prob,
        )
        obstacle_risk = self._candidate_obstacle_risk(
            candidates, det_anchor_selected, det_confidence_selected
        )
        need_metric_cost = (
            self.training
            and self.loss_weight > 0
            and (
                metric_action_prob > 0
                or self.metric_bc_weight > 0
                or self.metric_rank_loss_weight > 0
                or self.metric_pairwise_rank_loss_weight > 0
                or self.all_action_value_weight > 0
            )
        )
        metric_action_cost = None
        if need_metric_cost:
            metric_action_cost = self._candidate_metric_cost(
                candidates,
                gt_ego_fut_trajs,
                gt_ego_fut_masks,
                obstacle_risk,
                fut_boxes=fut_boxes,
            )
        slot_prototype_context = self._slot_prototype_context(cmd, candidate_feat.dtype)

        if (
            not self.training
            and self.eval_beam_size > 1
            and self.selection_mode == "q_value"
            and self.gate_mode == "none"
            and self.prior_eval_weight == 0
            and self.prototype_prior_weight == 0
            and self.prior_topk <= 0
            and self.prototype_prior_topk <= 0
        ):
            return self._eval_beam_select(
                candidates,
                candidate_feat,
                context,
                slot_context,
                slot_prototype_context,
                obstacle_risk,
            )

        selected_mask = torch.zeros(
            bs, num_candidates, device=device, dtype=torch.bool
        )
        selected_sum = candidate_feat.new_zeros(bs, self.embed_dims)
        selected_gru_state = candidate_feat.new_zeros(bs, self.embed_dims)
        selected_anchor_history = []
        (
            log_probs,
            values,
            state_values,
            target_state_values,
            entropies,
            actions,
            gate_logits,
            all_values,
            available_masks,
            metric_action_uses,
            metric_action_accs,
            metric_bc_losses,
            metric_rank_losses,
            metric_pairwise_rank_losses,
        ) = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )

        for step in range(self.num_select):
            if self.selected_state_mode == "gru":
                selected_state = selected_gru_state
            else:
                selected_state = selected_sum / max(step, 1)
            step_state = (
                context
                + self.selected_proj(selected_state)
                + self.step_emb.weight[step].unsqueeze(0)
            )
            if slot_context is not None:
                step_state = step_state + (
                    self.slot_query_context_scale * slot_context[:, step]
                )
            if slot_prototype_context is not None:
                step_state = step_state + (
                    self.slot_prototype_context_scale
                    * slot_prototype_context[:, step]
                )
            step_candidate_feat = candidate_feat
            selected_relation_feat = self._selected_relation_features(
                candidates, selected_anchor_history
            )
            if selected_relation_feat is not None:
                step_candidate_feat = step_candidate_feat + (
                    self.selected_relation_proj(selected_relation_feat.float()).to(
                        candidate_feat.dtype
                    )
                    * (self.selected_relation_feature_scale * context_scale)
                )
            if self.score_fusion == "concat":
                expanded_step_state = step_state.unsqueeze(1).expand_as(
                    step_candidate_feat
                )
                joint = torch.cat(
                    [
                        step_candidate_feat,
                        expanded_step_state,
                        step_candidate_feat * expanded_step_state,
                    ],
                    dim=-1,
                )
                value_logits = self.concat_value_head(joint).squeeze(-1)
                if self.training and self.use_target_value:
                    with torch.no_grad():
                        target_value_logits = self.concat_target_value_head(
                            joint
                        ).squeeze(-1)
                else:
                    target_value_logits = value_logits.detach()
                policy_logits = self.concat_policy_head(joint).squeeze(-1)
                gate_value_logits = self.concat_gate_head(joint).squeeze(-1)
            else:
                joint = torch.tanh(step_candidate_feat + step_state.unsqueeze(1))
                value_logits = self.value_head(joint).squeeze(-1)
                if self.training and self.use_target_value:
                    with torch.no_grad():
                        target_value_logits = self.target_value_head(joint).squeeze(-1)
                else:
                    target_value_logits = value_logits.detach()
                policy_logits = self.policy_head(joint).squeeze(-1)
                gate_value_logits = self.gate_head(joint).squeeze(-1)
            if self.selection_mode == "q_value":
                logits = value_logits
            else:
                logits = policy_logits
            if self.gate_mode == "none":
                mix_logits = value_logits.new_zeros(value_logits.shape)
            else:
                mix_logits = gate_value_logits
            active_prior_weight = (
                self.prior_weight if self.training else self.prior_eval_weight
            )
            if active_prior_weight != 0 and base_anchor is not None:
                prior_score = self._step_prior(candidates, base_anchor, step)
                if prior_keep is not None:
                    prior_score = prior_score * prior_keep
                logits = logits + active_prior_weight * prior_score
            if self.prototype_prior_weight != 0:
                logits = logits + (
                    self.prototype_prior_weight
                    * self._prototype_step_prior(candidates, cmd, step)
                )
            diversity_penalty = self._selected_diversity_penalty(
                candidates, selected_anchor_history
            )
            if diversity_penalty is not None:
                logits = logits - (
                    self.selected_diversity_logit_weight
                    * diversity_penalty.to(logits.dtype)
                )
            if obstacle_risk is not None:
                logits = logits - self.obstacle_logit_weight * obstacle_risk
            available_mask = ~selected_mask
            step_candidate_mask = self._step_candidate_mask(
                candidates, base_anchor, step
            )
            prototype_candidate_mask = self._prototype_step_candidate_mask(
                candidates, cmd, step
            )
            if step_candidate_mask is None:
                step_candidate_mask = prototype_candidate_mask
            elif prototype_candidate_mask is not None:
                step_candidate_mask = step_candidate_mask & prototype_candidate_mask
            if step_candidate_mask is not None:
                step_available = available_mask & step_candidate_mask
                use_step_mask = step_available.any(dim=1, keepdim=True)
                available_mask = torch.where(
                    use_step_mask, step_available, available_mask
                )
            logits = logits.masked_fill(~available_mask, -1e4)
            masked_value_logits = value_logits.masked_fill(~available_mask, -1e4)
            masked_target_value_logits = target_value_logits.masked_fill(
                ~available_mask, -1e4
            )
            all_values.append(value_logits)
            available_masks.append(available_mask)

            dist = torch.distributions.Categorical(logits=logits.float())
            metric_action = None
            if self.training and metric_action_cost is not None:
                metric_scores = metric_action_cost.masked_fill(~available_mask, 1e4)
                metric_action = metric_scores.argmin(dim=-1)
                metric_positive_mask = None
                metric_action_topk = min(
                    int(self.metric_action_topk), num_candidates
                )
                if metric_action_topk > 1:
                    _, metric_topk_idx = torch.topk(
                        metric_scores,
                        k=metric_action_topk,
                        dim=-1,
                        largest=False,
                    )
                    metric_positive_mask = torch.zeros_like(available_mask)
                    metric_positive_mask.scatter_(1, metric_topk_idx, True)
                    metric_positive_mask = metric_positive_mask & available_mask
                    metric_topk_logits = logits.gather(1, metric_topk_idx)
                    metric_action = metric_topk_idx.gather(
                        1,
                        metric_topk_logits.argmax(dim=-1, keepdim=True),
                    ).squeeze(1)
                metric_action_accs.append(
                    (
                        metric_positive_mask[batch_idx, logits.argmax(dim=-1)]
                        if metric_positive_mask is not None
                        else (logits.argmax(dim=-1) == metric_action)
                    ).float()
                )
                if self.metric_bc_weight > 0:
                    if metric_positive_mask is None:
                        metric_bc_losses.append(
                            F.cross_entropy(logits.float(), metric_action)
                        )
                    else:
                        metric_log_probs = F.log_softmax(
                            logits.float().masked_fill(~available_mask, -1e4),
                            dim=-1,
                        )
                        positive_log_probs = metric_log_probs.masked_fill(
                            ~metric_positive_mask, -1e4
                        )
                        metric_bc_losses.append(
                            -torch.logsumexp(positive_log_probs, dim=-1).mean()
                        )
                if self.metric_rank_loss_weight > 0:
                    rank_temperature = max(
                        float(self.metric_rank_temperature), 1e-6
                    )
                    rank_logits = logits.float().masked_fill(~available_mask, -1e4)
                    rank_cost = metric_scores.float().masked_fill(
                        ~available_mask, 1e4
                    )
                    rank_target = F.softmax(-rank_cost / rank_temperature, dim=-1)
                    metric_rank_losses.append(
                        F.kl_div(
                            F.log_softmax(rank_logits, dim=-1),
                            rank_target,
                            reduction="batchmean",
                        )
                    )
                if self.metric_pairwise_rank_loss_weight > 0:
                    pair_logits = logits.float()
                    pair_cost = metric_scores.float()
                    cost_gap = pair_cost[:, None, :] - pair_cost[:, :, None]
                    pair_mask = (
                        available_mask[:, :, None]
                        & available_mask[:, None, :]
                        & (cost_gap > float(self.metric_pairwise_min_gap))
                    )
                    logit_margin = (
                        pair_logits[:, :, None]
                        - pair_logits[:, None, :]
                        - float(self.metric_pairwise_margin)
                    )
                    pair_loss = F.softplus(-logit_margin)
                    pair_weight = cost_gap.clamp(min=0.0, max=2.0).detach()
                    pair_loss = pair_loss * pair_weight * pair_mask.float()
                    pair_denom = pair_mask.float().sum().clamp(min=1.0)
                    metric_pairwise_rank_losses.append(pair_loss.sum() / pair_denom)
            if self.training and self.sample_train:
                action = dist.sample()
                if self.epsilon > 0:
                    random_action = torch.multinomial(
                        available_mask.float(), 1
                    ).squeeze(1)
                    explore = torch.rand(bs, device=device) < self.epsilon
                    action = torch.where(explore, random_action, action)
            else:
                action = logits.argmax(dim=-1)
            if (
                self.training
                and metric_action_prob > 0
                and metric_action is not None
            ):
                use_metric_action = (
                    torch.rand(bs, device=device) < metric_action_prob
                )
                action = torch.where(use_metric_action, metric_action, action)
                metric_action_uses.append(use_metric_action.float())

            one_hot = F.one_hot(action, num_candidates).bool()
            selected_mask = selected_mask | one_hot
            selected_feat = candidate_feat[batch_idx, action]
            selected_anchor_history.append(candidates[batch_idx, action])
            selected_sum = selected_sum + selected_feat
            if self.selected_state_mode == "gru":
                selected_gru_state = self.selected_gru(
                    selected_feat.float(), selected_gru_state.float()
                ).to(candidate_feat.dtype)

            log_probs.append(dist.log_prob(action))
            values.append(value_logits[batch_idx, action])
            state_values.append(masked_value_logits.max(dim=1).values)
            target_state_values.append(masked_target_value_logits.max(dim=1).values)
            gate_logits.append(mix_logits[batch_idx, action])
            entropies.append(dist.entropy())
            actions.append(action)

        actions = torch.stack(actions, dim=1)
        raw_selected_anchor = candidates[
            batch_idx[:, None], actions
        ]
        if self.sort_selected_anchors != "none":
            raw_selected_anchor = self._sort_selected_anchor_set(raw_selected_anchor)
        if base_anchor is None:
            base_selected_anchor = raw_selected_anchor.detach()
        else:
            base_selected_anchor = base_anchor[:, : self.num_select]
        gate_logits = torch.stack(gate_logits, dim=1)
        if self.gate_mode == "none":
            mix_ratio = raw_selected_anchor.new_ones(bs, self.num_select)
            selected_anchor = raw_selected_anchor
        elif self.gate_mode == "fixed":
            mix_ratio = raw_selected_anchor.new_full(
                (bs, self.num_select), self.max_anchor_mix
            )
            selected_anchor = base_selected_anchor + mix_ratio[..., None, None] * (
                raw_selected_anchor - base_selected_anchor
            )
        else:
            mix_ratio = torch.sigmoid(gate_logits).to(raw_selected_anchor.dtype)
            mix_ratio = mix_ratio * self.max_anchor_mix
            selected_anchor = base_selected_anchor + mix_ratio[..., None, None] * (
                raw_selected_anchor - base_selected_anchor
            )
        safety_scale = None
        if self.safety_gate:
            base_risk = self._candidate_obstacle_risk(
                base_selected_anchor, det_anchor_selected, det_confidence_selected
            )
            selected_risk = self._candidate_obstacle_risk(
                selected_anchor, det_anchor_selected, det_confidence_selected
            )
            if base_risk is not None and selected_risk is not None:
                safety_scale = torch.sigmoid(
                    (base_risk + self.safety_gate_margin - selected_risk)
                    / max(self.safety_gate_temperature, 1e-6)
                ).to(mix_ratio.dtype)
                if self.safety_gate_min_mix > 0:
                    safety_scale = safety_scale.clamp(
                        min=self.safety_gate_min_mix
                    )
                mix_ratio = mix_ratio * safety_scale
                selected_anchor = base_selected_anchor + mix_ratio[..., None, None] * (
                    raw_selected_anchor - base_selected_anchor
                )
        if self.early_anchor_lock_steps > 0:
            lock_steps = min(self.early_anchor_lock_steps, selected_anchor.shape[-2])
            selected_anchor = selected_anchor.clone()
            selected_anchor[..., :lock_steps, :] = base_selected_anchor[
                ..., :lock_steps, :
            ]
        if self.keep_base_modes > 0:
            keep_modes = min(self.keep_base_modes, selected_anchor.shape[1])
            selected_anchor = selected_anchor.clone()
            selected_anchor[:, :keep_modes] = base_selected_anchor[:, :keep_modes]
            mix_ratio = mix_ratio.clone()
            mix_ratio[:, :keep_modes] = 0.0

        selection_info = {
            "actions": actions,
            "selected_anchors": selected_anchor,
            "raw_selected_anchors": raw_selected_anchor,
            "base_anchors": base_selected_anchor,
            "mix_ratio": mix_ratio,
            "log_probs": torch.stack(log_probs, dim=1),
            "values": torch.stack(values, dim=1),
            "state_values": torch.stack(state_values, dim=1),
            "target_state_values": torch.stack(target_state_values, dim=1),
            "entropies": torch.stack(entropies, dim=1),
            "obstacle_risk": obstacle_risk,
            "candidate_anchors": candidates,
            "candidate_metric_cost": metric_action_cost,
            "all_values": torch.stack(all_values, dim=1),
            "available_masks": torch.stack(available_masks, dim=1),
            "safety_scale": safety_scale,
            "metric_action_prob": selected_anchor.new_tensor(metric_action_prob),
        }
        if len(metric_bc_losses) > 0:
            selection_info["metric_bc_loss"] = torch.stack(metric_bc_losses).mean()
        if len(metric_rank_losses) > 0:
            selection_info["metric_rank_loss"] = torch.stack(
                metric_rank_losses
            ).mean()
        if len(metric_pairwise_rank_losses) > 0:
            selection_info["metric_pairwise_rank_loss"] = torch.stack(
                metric_pairwise_rank_losses
            ).mean()
        if len(metric_action_uses) > 0:
            selection_info["metric_action_ratio"] = torch.stack(
                metric_action_uses, dim=1
            ).mean()
        if len(metric_action_accs) > 0:
            selection_info["metric_action_acc"] = torch.stack(
                metric_action_accs, dim=1
            ).mean()
        if prior_keep is not None:
            selection_info["prior_keep_ratio"] = prior_keep.mean()
        return selected_anchor, selection_info

    def _select_diffusion_modes(
        self,
        diffusion_prediction,
        diffusion_classification,
        data,
        command_prob=None,
    ):
        if diffusion_prediction is None:
            return None
        cmd = self._command_index_from_context(
            data, command_prob, diffusion_prediction.device
        )
        bs = cmd.shape[0]
        bs_idx = torch.arange(bs, device=cmd.device)
        pred = diffusion_prediction.reshape(
            bs, self.num_cmd, 1, self.num_select, self.ego_fut_ts, 2
        )[bs_idx, cmd, 0]
        pred_pos = pred.cumsum(dim=-2)
        if diffusion_classification is None:
            return pred_pos, None
        cls = diffusion_classification.reshape(
            bs, self.num_cmd, 1, self.num_select
        )[bs_idx, cmd, 0]
        mode_idx = cls.detach().argmax(dim=-1)
        return pred_pos, mode_idx

    def _command_index_from_context(self, data, command_prob, device):
        if command_prob is None:
            raise RuntimeError(
                "SequentialAnchorSelector requires predicted command_prob; "
                "refusing to fall back to gt_ego_fut_cmd."
            )
        bs = command_prob.shape[0]
        prob = self._normalize_command_prob(command_prob, bs, device)
        if prob is None:
            raise RuntimeError(
                "SequentialAnchorSelector received an invalid command_prob; "
                "refusing to fall back to gt_ego_fut_cmd."
            )
        return prob.argmax(dim=-1).long()

    def _time_weights(self, num_steps, device, dtype):
        if self.metric_time_weight:
            weights = torch.zeros(num_steps, device=device, dtype=dtype)
            for horizon_idx in (1, 3, 5):
                horizon_idx = min(horizon_idx, num_steps - 1)
                weights[: horizon_idx + 1] += 1.0 / float(horizon_idx + 1)
            return weights / weights.mean().clamp(min=1e-6)
        if self.collision_late_weight > 1.0:
            weights = torch.linspace(
                1.0,
                self.collision_late_weight,
                num_steps,
                device=device,
                dtype=dtype,
            )
            return weights / weights.mean().clamp(min=1e-6)
        return torch.ones(num_steps, device=device, dtype=dtype)

    def _l2_reward_terms(
        self,
        selected_anchors,
        diffusion_prediction,
        diffusion_classification,
        data,
        command_prob=None,
    ):
        gt = data["gt_ego_fut_trajs"][:, : self.ego_fut_ts]
        mask = data["gt_ego_fut_masks"][:, : self.ego_fut_ts].float()
        gt_cum = gt.cumsum(dim=-2)
        time_weights = self._time_weights(
            gt.shape[-2], gt.device, gt.dtype
        )
        weighted_mask = mask * time_weights
        valid = weighted_mask.sum(dim=-1).clamp(min=1.0)

        anchor_dist = torch.linalg.norm(
            selected_anchors - gt_cum.unsqueeze(1), dim=-1
        )
        anchor_l2 = (
            anchor_dist * weighted_mask.unsqueeze(1)
        ).sum(dim=-1) / valid[:, None]
        anchor_step_l2 = torch.cummin(anchor_l2, dim=1).values
        anchor_l2 = anchor_l2.min(dim=-1).values

        if diffusion_prediction is None:
            return anchor_l2, anchor_l2, anchor_step_l2

        pred_cum, mode_idx = self._select_diffusion_modes(
            diffusion_prediction, diffusion_classification, data, command_prob
        )
        if mode_idx is not None:
            bs_idx = torch.arange(pred_cum.shape[0], device=pred_cum.device)
            safe_mode_idx = mode_idx.reshape(-1).to(pred_cum.device).long()
            safe_mode_idx = safe_mode_idx.clamp(min=0, max=pred_cum.shape[1] - 1)
            pred_cum = pred_cum[bs_idx, safe_mode_idx].unsqueeze(1)
        pred_dist = torch.linalg.norm(pred_cum - gt_cum.unsqueeze(1), dim=-1)
        pred_l2 = (
            pred_dist * weighted_mask.unsqueeze(1)
        ).sum(dim=-1) / valid[:, None]
        pred_l2 = pred_l2.min(dim=-1).values
        return pred_l2, anchor_l2, anchor_step_l2

    def _as_box_tensor(self, boxes, device, dtype):
        if boxes is None:
            return None
        if torch.is_tensor(boxes):
            boxes = boxes.to(device=device, dtype=dtype)
        else:
            boxes = torch.as_tensor(boxes, device=device, dtype=dtype)
        while boxes.dim() > 2 and boxes.shape[0] == 1:
            boxes = boxes[0]
        if boxes.numel() == 0:
            return boxes.reshape(0, boxes.shape[-1] if boxes.dim() > 0 else 7)
        return boxes.reshape(-1, boxes.shape[-1])

    def _extract_sample_fut_boxes(self, fut_boxes, batch_idx):
        if hasattr(fut_boxes, "data"):
            fut_boxes = fut_boxes.data
        if torch.is_tensor(fut_boxes):
            if fut_boxes.dim() == 4:
                if fut_boxes.shape[0] > batch_idx:
                    return [
                        fut_boxes[batch_idx, t]
                        for t in range(min(self.ego_fut_ts, fut_boxes.shape[1]))
                    ]
                if fut_boxes.shape[1] > batch_idx:
                    return [
                        fut_boxes[t, batch_idx]
                        for t in range(min(self.ego_fut_ts, fut_boxes.shape[0]))
                    ]
            if fut_boxes.dim() == 3 and batch_idx == 0:
                return [
                    fut_boxes[t] for t in range(min(self.ego_fut_ts, fut_boxes.shape[0]))
                ]
            return None
        if not isinstance(fut_boxes, (list, tuple)) or len(fut_boxes) == 0:
            return None

        def is_box_like(item):
            if hasattr(item, "data") and not torch.is_tensor(item):
                item = item.data
            return torch.is_tensor(item) and item.dim() >= 2 and item.shape[-1] >= 7

        def collect_time_major(container):
            if len(container) < self.ego_fut_ts:
                return None
            if not isinstance(container[0], (list, tuple)):
                return None
            sample = []
            for t in range(self.ego_fut_ts):
                if not isinstance(container[t], (list, tuple)):
                    return None
                if len(container[t]) <= batch_idx:
                    return None
                item = container[t][batch_idx]
                if not is_box_like(item):
                    return None
                sample.append(item)
            return sample

        def collect_batch_major(container):
            if batch_idx >= len(container):
                return None
            sample = container[batch_idx]
            if not isinstance(sample, (list, tuple)) or len(sample) < self.ego_fut_ts:
                return None
            sample = list(sample[: self.ego_fut_ts])
            if not all(is_box_like(item) for item in sample):
                return None
            return sample

        def collect_single_sample(container):
            if batch_idx != 0 or len(container) < self.ego_fut_ts:
                return None
            sample = list(container[: self.ego_fut_ts])
            if not all(is_box_like(item) for item in sample):
                return None
            return sample

        # DataContainer collate keeps one GPU chunk around the time-major
        # structure: [chunk][time][batch][boxes].
        while (
            len(fut_boxes) == 1
            and isinstance(fut_boxes[0], (list, tuple))
            and collect_single_sample(fut_boxes) is None
        ):
            fut_boxes = fut_boxes[0]

        # Official PlanningMetric consumes fut_boxes as time-major, but train
        # collation can also expose batch-major lists in some contexts.
        for extractor in (collect_time_major, collect_batch_major, collect_single_sample):
            sample_boxes = extractor(fut_boxes)
            if sample_boxes is not None:
                return sample_boxes
        return None

    def _fut_boxes_box_risk(self, pred_pos, fut_boxes):
        if fut_boxes is None or len(fut_boxes) == 0 or pred_pos.numel() == 0:
            return pred_pos.new_zeros(pred_pos.shape[:-1])

        num_modes, num_steps = pred_pos.shape[:2]
        risk = pred_pos.new_zeros((num_modes, num_steps))
        ego_yaw = self._trajectory_yaw(pred_pos)
        ego_cos = torch.cos(ego_yaw)
        ego_sin = torch.sin(ego_yaw)
        ego_center = pred_pos.clone()
        ego_center[..., 0] = ego_center[..., 0] + 0.5 * ego_cos
        ego_center[..., 1] = ego_center[..., 1] + 0.5 * ego_sin
        ego_x = torch.stack([ego_cos, ego_sin], dim=-1)
        ego_y = torch.stack([-ego_sin, ego_cos], dim=-1)
        ego_half = pred_pos.new_tensor([self.ego_length * 0.5, self.ego_width * 0.5])

        for step, boxes_step in enumerate(fut_boxes[:num_steps]):
            boxes = self._as_box_tensor(boxes_step, pred_pos.device, pred_pos.dtype)
            if boxes is None or boxes.numel() == 0 or boxes.shape[-1] < 7:
                continue
            if self.reward_box_max_dist > 0 or self.reward_box_topk > 0:
                ego_center_t = ego_center[:, step]
                dist2 = (
                    (boxes[:, None, :2] - ego_center_t[None]).square().sum(dim=-1)
                ).amin(dim=1)
                if self.reward_box_max_dist > 0:
                    keep = dist2 <= float(self.reward_box_max_dist) ** 2
                    if keep.any():
                        boxes = boxes[keep]
                        dist2 = dist2[keep]
                    else:
                        continue
                if self.reward_box_topk > 0 and boxes.shape[0] > self.reward_box_topk:
                    keep_idx = dist2.topk(
                        int(self.reward_box_topk), largest=False
                    ).indices
                    boxes = boxes[keep_idx]
            agent_center = boxes[:, :2]
            agent_half = boxes[:, 3:5].clamp(min=0.1) * 0.5
            agent_yaw = boxes[:, 6]
            agent_cos = torch.cos(agent_yaw)
            agent_sin = torch.sin(agent_yaw)
            agent_x = torch.stack([agent_cos, agent_sin], dim=-1)
            agent_y = torch.stack([-agent_sin, agent_cos], dim=-1)

            delta = agent_center[None] - ego_center[:, step : step + 1]
            ego_x_t = ego_x[:, step]
            ego_y_t = ego_y[:, step]
            axes = [
                ego_x_t[:, None],
                ego_y_t[:, None],
                agent_x[None],
                agent_y[None],
            ]
            overlaps = []
            for axis in axes:
                center_dist = (delta * axis).sum(dim=-1).abs()
                ego_extent = (
                    ego_half[0] * (ego_x_t[:, None] * axis).sum(dim=-1).abs()
                    + ego_half[1] * (ego_y_t[:, None] * axis).sum(dim=-1).abs()
                )
                agent_extent = (
                    agent_half[:, 0][None]
                    * (agent_x[None] * axis).sum(dim=-1).abs()
                    + agent_half[:, 1][None]
                    * (agent_y[None] * axis).sum(dim=-1).abs()
                )
                overlaps.append(ego_extent + agent_extent - center_dist)

            min_overlap = torch.stack(overlaps, dim=-1).amin(dim=-1)
            if self.collision_hard_reward:
                step_risk = (min_overlap + self.collision_margin >= 0).to(pred_pos.dtype)
            else:
                step_risk = torch.sigmoid(
                    (min_overlap + self.collision_margin)
                    / max(self.collision_temperature, 1e-6)
                )
            risk[:, step] = step_risk.amax(dim=-1)
        return risk

    def _fut_boxes_collision_proxy(self, pred_pos, data):
        fut_boxes = data.get("fut_boxes")
        if fut_boxes is None:
            return None
        gt_ego = data["gt_ego_fut_trajs"][:, : self.ego_fut_ts].cumsum(dim=-2)
        risks = []
        for batch_idx, pred_i in enumerate(pred_pos):
            boxes_i = self._extract_sample_fut_boxes(fut_boxes, batch_idx)
            if boxes_i is None:
                return None
            risk_i = self._fut_boxes_box_risk(pred_i, boxes_i)
            gt_risk_i = self._fut_boxes_box_risk(
                gt_ego[batch_idx].unsqueeze(0), boxes_i
            )
            risk_i = risk_i * (1.0 - (gt_risk_i > 0.5).float())
            risks.append(self._time_weighted_risk(risk_i).mean())
        return torch.stack(risks)

    def _candidate_fut_boxes_risk(
        self,
        candidates,
        gt_ego_fut_trajs,
        fut_boxes,
    ):
        if (
            not self.use_fut_boxes_reward
            or fut_boxes is None
            or gt_ego_fut_trajs is None
        ):
            return None
        gt_ego = gt_ego_fut_trajs[:, : self.ego_fut_ts].cumsum(dim=-2)
        risks = []
        for batch_idx, candidate_i in enumerate(candidates):
            boxes_i = self._extract_sample_fut_boxes(fut_boxes, batch_idx)
            if boxes_i is None:
                return None
            risk_i = self._fut_boxes_box_risk(
                candidate_i[:, : self.ego_fut_ts], boxes_i
            )
            gt_risk_i = self._fut_boxes_box_risk(
                gt_ego[batch_idx].unsqueeze(0), boxes_i
            )
            risk_i = risk_i * (1.0 - (gt_risk_i > 0.5).float())
            risks.append(self._time_weighted_risk(risk_i))
        return torch.stack(risks).detach()

    def _collision_proxy(
        self,
        diffusion_prediction,
        diffusion_classification,
        data,
        command_prob=None,
    ):
        if diffusion_prediction is None:
            return None
        pred_pos, mode_idx = self._select_diffusion_modes(
            diffusion_prediction, diffusion_classification, data, command_prob
        )

        if self.use_fut_boxes_reward and "fut_boxes" in data:
            fut_box_pred_pos = pred_pos
            if mode_idx is not None:
                bs_idx = torch.arange(pred_pos.shape[0], device=pred_pos.device)
                safe_mode_idx = mode_idx.reshape(-1).to(pred_pos.device).long()
                safe_mode_idx = safe_mode_idx.clamp(min=0, max=pred_pos.shape[1] - 1)
                fut_box_pred_pos = pred_pos[bs_idx, safe_mode_idx].unsqueeze(1)
            fut_box_risk = self._fut_boxes_collision_proxy(fut_box_pred_pos, data)
            if fut_box_risk is not None:
                return fut_box_risk

        if mode_idx is not None:
            bs_idx = torch.arange(pred_pos.shape[0], device=pred_pos.device)
            safe_mode_idx = mode_idx.reshape(-1).to(pred_pos.device).long()
            safe_mode_idx = safe_mode_idx.clamp(min=0, max=pred_pos.shape[1] - 1)
            pred_pos = pred_pos[bs_idx, safe_mode_idx].unsqueeze(1)

        if "gt_agent_fut_trajs" not in data or "gt_agent_fut_masks" not in data:
            return None
        if "gt_bboxes_3d" not in data:
            return None

        gt_boxes = data["gt_bboxes_3d"]
        agent_fut = data["gt_agent_fut_trajs"]
        agent_mask = data["gt_agent_fut_masks"]
        gt_ego = data["gt_ego_fut_trajs"][:, : self.ego_fut_ts].cumsum(dim=-2)
        if isinstance(gt_boxes, (list, tuple)):
            risks = []
            for boxes_i, fut_i, mask_i, pred_i in zip(
                gt_boxes, agent_fut, agent_mask, pred_pos
            ):
                if boxes_i is None or fut_i is None or mask_i is None:
                    risks.append(pred_i.new_zeros(()))
                    continue
                boxes_i = boxes_i.to(device=pred_i.device, dtype=pred_i.dtype)
                fut_i = fut_i.to(device=pred_i.device, dtype=pred_i.dtype)
                mask_i = mask_i.to(device=pred_i.device, dtype=pred_i.dtype)
                fut_i = fut_i[:, : self.ego_fut_ts]
                mask_i = mask_i[:, : self.ego_fut_ts]
                if boxes_i.numel() == 0 or fut_i.numel() == 0:
                    risks.append(pred_i.new_zeros(()))
                    continue
                agent_pos = boxes_i[:, None, :2] + fut_i.cumsum(dim=-2)
                if self.collision_box_proxy and boxes_i.shape[-1] >= 7:
                    agent_yaw_i = boxes_i[:, 6]
                    if self.agent_yaw_mode == "future_direction":
                        agent_yaw_i = self._agent_future_yaw(agent_pos, agent_yaw_i)
                    risk_i = self._box_collision_risk(
                        pred_i,
                        agent_pos,
                        boxes_i[:, 3:5],
                        agent_yaw_i,
                        mask_i,
                    )
                    gt_risk_i = self._box_collision_risk(
                        gt_ego[len(risks)].unsqueeze(0),
                        agent_pos,
                        boxes_i[:, 3:5],
                        agent_yaw_i,
                        mask_i,
                    )
                    risk_i = risk_i * (1.0 - (gt_risk_i > 0.5).float())
                    risks.append(self._time_weighted_risk(risk_i).mean())
                else:
                    dist = torch.linalg.norm(
                        pred_i[:, None] - agent_pos[None], dim=-1
                    )
                    risk_i = torch.sigmoid(
                        (self.collision_margin - dist)
                        / max(self.collision_temperature, 1e-6)
                    )
                    risk_i = risk_i * mask_i[None]
                    risks.append(self._time_weighted_risk(risk_i.amax(dim=1)).mean())
            return torch.stack(risks)

        if not torch.is_tensor(gt_boxes):
            return None

        agent_fut = agent_fut[:, :, : self.ego_fut_ts]
        agent_mask = agent_mask[:, :, : self.ego_fut_ts].float()
        if agent_fut.numel() == 0:
            return None

        centers = gt_boxes[..., :2]
        agent_pos = centers[:, :, None, :] + agent_fut.cumsum(dim=-2)

        if self.collision_box_proxy and gt_boxes.shape[-1] >= 7:
            risks = []
            for boxes_i, agent_pos_i, mask_i, pred_i, gt_i in zip(
                gt_boxes, agent_pos, agent_mask, pred_pos, gt_ego
            ):
                agent_yaw_i = boxes_i[:, 6]
                if self.agent_yaw_mode == "future_direction":
                    agent_yaw_i = self._agent_future_yaw(agent_pos_i, agent_yaw_i)
                risk_i = self._box_collision_risk(
                    pred_i,
                    agent_pos_i,
                    boxes_i[:, 3:5],
                    agent_yaw_i,
                    mask_i,
                )
                gt_risk_i = self._box_collision_risk(
                    gt_i.unsqueeze(0),
                    agent_pos_i,
                    boxes_i[:, 3:5],
                    agent_yaw_i,
                    mask_i,
                )
                risk_i = risk_i * (1.0 - (gt_risk_i > 0.5).float())
                risks.append(self._time_weighted_risk(risk_i))
            return torch.stack(risks)

        dist = torch.linalg.norm(pred_pos[:, :, None] - agent_pos[:, None], dim=-1)
        risk = torch.sigmoid(
            (self.collision_margin - dist) / max(self.collision_temperature, 1e-6)
        )
        risk = risk * agent_mask[:, None]
        risk = self._time_weighted_risk(risk.amax(dim=2))
        return risk

    def _trajectory_yaw(self, traj):
        start = traj[:, 0]
        end = traj[:, -1]
        stationary = torch.linalg.norm(end - start, dim=-1) < 0.5

        zeros = traj.new_zeros((traj.shape[0], 1, 2))
        traj_cat = torch.cat([zeros, traj], dim=1)
        yaw = traj.new_zeros((traj.shape[0], traj.shape[1] + 1))
        yaw[:, 1:-1] = torch.atan2(
            traj_cat[:, 2:, 1] - traj_cat[:, :-2, 1],
            traj_cat[:, 2:, 0] - traj_cat[:, :-2, 0],
        )
        yaw[:, -1] = torch.atan2(
            traj_cat[:, -1, 1] - traj_cat[:, -2, 1],
            traj_cat[:, -1, 0] - traj_cat[:, -2, 0],
        )
        yaw = yaw[:, 1:]
        default_yaw = yaw.new_full(yaw.shape, np.pi / 2)
        return torch.where(stationary[:, None], default_yaw, yaw)

    def _agent_future_yaw(self, agent_pos, default_yaw):
        if agent_pos.numel() == 0:
            return default_yaw[:, None].expand(-1, agent_pos.shape[1])

        start = agent_pos[:, 0]
        end = agent_pos[:, -1]
        stationary = torch.linalg.norm(end - start, dim=-1) < 0.5

        prev = torch.cat([agent_pos[:, :1], agent_pos[:, :-1]], dim=1)
        nxt = torch.cat([agent_pos[:, 1:], agent_pos[:, -1:]], dim=1)
        yaw = torch.atan2(nxt[..., 1] - prev[..., 1], nxt[..., 0] - prev[..., 0])
        default = default_yaw.to(device=agent_pos.device, dtype=agent_pos.dtype)
        return torch.where(stationary[:, None], default[:, None], yaw)

    def _box_collision_risk(self, pred_pos, agent_pos, agent_size, agent_yaw, mask):
        # Differentiable proxy for PlanningMetric.check_collision:
        # same ego size, trajectory yaw, 0.5m forward offset, and oriented-box
        # overlap via the four separating axes of the ego/agent rectangles.
        if pred_pos.numel() == 0 or agent_pos.numel() == 0:
            return pred_pos.new_zeros(pred_pos.shape[:-1])

        ego_yaw = self._trajectory_yaw(pred_pos)
        ego_cos = torch.cos(ego_yaw)
        ego_sin = torch.sin(ego_yaw)
        ego_center = pred_pos.clone()
        ego_center[..., 0] = ego_center[..., 0] + 0.5 * ego_cos
        ego_center[..., 1] = ego_center[..., 1] + 0.5 * ego_sin

        ego_x = torch.stack([ego_cos, ego_sin], dim=-1)
        ego_y = torch.stack([-ego_sin, ego_cos], dim=-1)

        agent_yaw = agent_yaw.to(device=pred_pos.device, dtype=pred_pos.dtype)
        agent_cos = torch.cos(agent_yaw)
        agent_sin = torch.sin(agent_yaw)
        agent_x = torch.stack([agent_cos, agent_sin], dim=-1)
        agent_y = torch.stack([-agent_sin, agent_cos], dim=-1)
        if agent_x.dim() == 2:
            agent_x = agent_x[:, None].expand(-1, pred_pos.shape[1], -1)
            agent_y = agent_y[:, None].expand(-1, pred_pos.shape[1], -1)

        ego_half = pred_pos.new_tensor([self.ego_length * 0.5, self.ego_width * 0.5])
        agent_half = agent_size.to(device=pred_pos.device, dtype=pred_pos.dtype)
        agent_half = agent_half.clamp(min=0.1) * 0.5

        delta = agent_pos[None] - ego_center[:, None]
        agent_x_axis = agent_x[None].expand(pred_pos.shape[0], -1, -1, -1)
        agent_y_axis = agent_y[None].expand(pred_pos.shape[0], -1, -1, -1)
        axes = [
            ego_x[:, None],
            ego_y[:, None],
            agent_x_axis,
            agent_y_axis,
        ]

        overlaps = []
        ego_axes = (ego_x, ego_y)
        agent_axes = (agent_x[None], agent_y[None])
        for axis in axes:
            center_dist = (delta * axis).sum(dim=-1).abs()
            ego_extent = (
                ego_half[0] * (ego_axes[0][:, None] * axis).sum(dim=-1).abs()
                + ego_half[1] * (ego_axes[1][:, None] * axis).sum(dim=-1).abs()
            )
            agent_extent = (
                agent_half[:, 0][None, :, None]
                * (agent_axes[0] * axis).sum(dim=-1).abs()
                + agent_half[:, 1][None, :, None]
                * (agent_axes[1] * axis).sum(dim=-1).abs()
            )
            overlaps.append(ego_extent + agent_extent - center_dist)

        min_overlap = torch.stack(overlaps, dim=-1).amin(dim=-1)
        if self.collision_hard_reward:
            risk = (min_overlap + self.collision_margin >= 0).to(pred_pos.dtype)
        else:
            risk = torch.sigmoid(
                (min_overlap + self.collision_margin)
                / max(self.collision_temperature, 1e-6)
            )
        risk = risk * mask[None].float()
        return risk.amax(dim=1)

    def _time_weighted_risk(self, risk):
        if risk.numel() == 0:
            return risk.new_zeros(risk.shape[0])
        weights = self._time_weights(
            risk.shape[-1],
            device=risk.device,
            dtype=risk.dtype,
        )
        weighted_risk = (risk * weights).sum(dim=-1) / weights.sum().clamp(min=1e-6)
        if weighted_risk.dim() > 1:
            weighted_risk = weighted_risk.mean(dim=-1)
        return weighted_risk

    def _all_action_value_loss(self, selection, data):
        if self.all_action_value_weight <= 0:
            values = selection["values"]
            return values.new_zeros(())
        if "candidate_anchors" not in selection or "all_values" not in selection:
            values = selection["values"]
            return values.new_zeros(())

        candidates = selection["candidate_anchors"]
        all_values = selection["all_values"]
        available_masks = selection["available_masks"]
        actions = selection["actions"]
        cached_cost = selection.get("candidate_metric_cost")
        if (
            cached_cost is not None
            and abs(
                float(self.all_action_collision_weight)
                - float(self.train_metric_action_collision_weight)
            )
            < 1e-6
        ):
            candidate_cost = cached_cost.detach()
        else:
            gt = data["gt_ego_fut_trajs"][:, : self.ego_fut_ts]
            mask = data["gt_ego_fut_masks"][:, : self.ego_fut_ts].float()
            gt_cum = gt.cumsum(dim=-2)
            time_weights = self._time_weights(
                gt.shape[-2], gt.device, gt.dtype
            )
            weighted_mask = mask * time_weights
            valid = weighted_mask.sum(dim=-1).clamp(min=1.0)

            candidate_dist = torch.linalg.norm(
                candidates - gt_cum.unsqueeze(1), dim=-1
            )
            candidate_l2 = (
                candidate_dist * weighted_mask.unsqueeze(1)
            ).sum(dim=-1) / valid[:, None]
            candidate_cost = self.reward_l2_weight * candidate_l2
            candidate_box_risk = self._candidate_fut_boxes_risk(
                candidates,
                data.get("gt_ego_fut_trajs"),
                data.get("fut_boxes"),
            )
            obstacle_risk = selection.get("obstacle_risk")
            if (
                candidate_box_risk is not None
                and self.all_action_collision_weight > 0
            ):
                candidate_cost = candidate_cost + (
                    self.all_action_collision_weight * candidate_box_risk
                )
            elif obstacle_risk is not None and self.all_action_collision_weight > 0:
                candidate_cost = candidate_cost + (
                    self.all_action_collision_weight * obstacle_risk.detach()
                )

        bs = candidates.shape[0]
        batch_idx = torch.arange(bs, device=candidates.device)
        best_so_far = candidates.new_full((bs,), 1e4)
        losses = []
        for step in range(self.num_select):
            if self.all_action_target_mode == "candidate":
                step_cost = candidate_cost
            else:
                step_cost = torch.minimum(best_so_far[:, None], candidate_cost)
            target = -step_cost.detach()
            step_mask = available_masks[:, step].float()
            step_loss = F.smooth_l1_loss(
                all_values[:, step], target, reduction="none"
            )
            losses.append(
                (step_loss * step_mask).sum()
                / step_mask.sum().clamp(min=1.0)
            )
            selected_cost = candidate_cost[batch_idx, actions[:, step]]
            best_so_far = torch.minimum(best_so_far, selected_cost.detach())
        return torch.stack(losses).mean()

    def _candidate_metric_cost(
        self,
        candidates,
        gt_ego_fut_trajs,
        gt_ego_fut_masks,
        obstacle_risk=None,
        collision_weight=None,
        fut_boxes=None,
    ):
        if gt_ego_fut_trajs is None or gt_ego_fut_masks is None:
            return None
        gt = gt_ego_fut_trajs[:, : self.ego_fut_ts]
        mask = gt_ego_fut_masks[:, : self.ego_fut_ts].float()
        gt_cum = gt.cumsum(dim=-2)
        time_weights = self._time_weights(gt.shape[-2], gt.device, gt.dtype)
        weighted_mask = mask * time_weights
        valid = weighted_mask.sum(dim=-1).clamp(min=1.0)
        candidate_dist = torch.linalg.norm(
            candidates - gt_cum.unsqueeze(1), dim=-1
        )
        candidate_l2 = (
            candidate_dist * weighted_mask.unsqueeze(1)
        ).sum(dim=-1) / valid[:, None]
        candidate_cost = self.reward_l2_weight * candidate_l2
        candidate_box_risk = self._candidate_fut_boxes_risk(
            candidates,
            gt_ego_fut_trajs,
            fut_boxes,
        )
        if candidate_box_risk is not None:
            weight = (
                self.train_metric_action_collision_weight
                if collision_weight is None
                else collision_weight
            )
            if weight > 0:
                candidate_cost = candidate_cost + weight * candidate_box_risk
        elif obstacle_risk is not None:
            weight = (
                self.train_metric_action_collision_weight
                if collision_weight is None
                else collision_weight
            )
            if weight > 0:
                candidate_cost = candidate_cost + weight * obstacle_risk.detach()
        return candidate_cost.detach()

    def _selected_mode_metric_cost(
        self, diffusion_prediction, data, command_prob=None
    ):
        if diffusion_prediction is None:
            return None
        cmd = self._command_index_from_context(
            data, command_prob, diffusion_prediction.device
        )
        bs = cmd.shape[0]
        bs_idx = torch.arange(bs, device=cmd.device)
        pred = diffusion_prediction.reshape(
            bs, self.num_cmd, 1, self.num_select, self.ego_fut_ts, 2
        )[bs_idx, cmd, 0]
        pred_pos = pred.cumsum(dim=-2)

        gt = data["gt_ego_fut_trajs"][:, : self.ego_fut_ts]
        mask = data["gt_ego_fut_masks"][:, : self.ego_fut_ts].float()
        gt_cum = gt.cumsum(dim=-2)
        time_weights = self._time_weights(gt.shape[-2], gt.device, gt.dtype)
        weighted_mask = mask * time_weights
        valid = weighted_mask.sum(dim=-1).clamp(min=1.0)
        pred_dist = torch.linalg.norm(pred_pos - gt_cum.unsqueeze(1), dim=-1)
        pred_l2 = (
            pred_dist * weighted_mask.unsqueeze(1)
        ).sum(dim=-1) / valid[:, None]
        cost = self.reward_l2_weight * pred_l2

        if self.use_fut_boxes_reward and "fut_boxes" in data:
            fut_boxes = data.get("fut_boxes")
            gt_ego = data["gt_ego_fut_trajs"][:, : self.ego_fut_ts].cumsum(dim=-2)
            risks = []
            for batch_idx, pred_i in enumerate(pred_pos):
                boxes_i = self._extract_sample_fut_boxes(fut_boxes, batch_idx)
                if boxes_i is None:
                    return cost.detach()
                risk_i = self._fut_boxes_box_risk(pred_i, boxes_i)
                gt_risk_i = self._fut_boxes_box_risk(
                    gt_ego[batch_idx].unsqueeze(0), boxes_i
                )
                risk_i = risk_i * (1.0 - (gt_risk_i > 0.5).float())
                risks.append(self._time_weighted_risk(risk_i))
            mode_collision = torch.stack(risks)
            cost = cost + self.reward_collision_weight * mode_collision
        return cost.detach()

    def _current_command_classification_logits(
        self,
        diffusion_classification,
        num_modes,
        data,
        command_prob=None,
    ):
        if diffusion_classification is None or num_modes <= 0:
            return None
        cmd = self._command_index_from_context(
            data, command_prob, diffusion_classification.device
        )
        bs = cmd.shape[0]
        bs_idx = torch.arange(bs, device=cmd.device)
        cls = diffusion_classification.reshape(bs, -1)
        if cls.shape[1] == self.num_cmd * num_modes:
            return cls.reshape(bs, self.num_cmd, num_modes)[bs_idx, cmd]
        if cls.shape[1] % self.num_cmd == 0:
            cls_by_cmd = cls.reshape(bs, self.num_cmd, -1)[bs_idx, cmd]
            if cls_by_cmd.shape[1] == num_modes:
                return cls_by_cmd
        if cls.shape[1] == num_modes:
            return cls
        return None

    def _diffusion_cls_metric_loss(
        self,
        diffusion_prediction,
        diffusion_classification,
        data,
        command_prob=None,
    ):
        if self.diffusion_cls_metric_loss_weight <= 0:
            return None
        mode_cost = self._selected_mode_metric_cost(
            diffusion_prediction, data, command_prob
        )
        if mode_cost is None:
            return None
        logits = self._current_command_classification_logits(
            diffusion_classification,
            mode_cost.shape[1],
            data,
            command_prob,
        )
        if logits is None:
            return None
        target_prob = F.softmax(
            -mode_cost.detach() / max(self.diffusion_cls_metric_temperature, 1e-6),
            dim=-1,
        )
        log_prob = F.log_softmax(logits.float(), dim=-1)
        return -(target_prob * log_prob).sum(dim=-1).mean()

    def loss(
        self,
        selection,
        diffusion_prediction,
        data,
        diffusion_classification=None,
        command_prob=None,
    ):
        pred_l2, anchor_l2, anchor_step_l2 = self._l2_reward_terms(
            selection["selected_anchors"],
            diffusion_prediction,
            diffusion_classification,
            data,
            command_prob,
        )
        collision = self._collision_proxy(
            diffusion_prediction, diffusion_classification, data, command_prob
        )
        if collision is None:
            collision = pred_l2.new_zeros(pred_l2.shape)
        else:
            collision = collision.reshape(collision.shape[0], -1).mean(dim=1)
        drift = torch.linalg.norm(
            selection["selected_anchors"] - selection["base_anchors"], dim=-1
        ).mean(dim=(1, 2))
        if self.direct_surrogate_loss_weight <= 0:
            pred_l2 = pred_l2.detach()
            anchor_l2 = anchor_l2.detach()
            anchor_step_l2 = anchor_step_l2.detach()
            collision = collision.detach()
            drift = drift.detach()

        values = selection["values"]
        log_probs = selection["log_probs"]
        entropies = selection["entropies"]

        anchor_step_cost = (
            self.reward_anchor_l2_weight * anchor_step_l2
            + self.reward_collision_weight * collision[:, None]
            + self.reward_drift_weight * drift[:, None]
        )
        final_cost = (
            self.reward_l2_weight * pred_l2
            + self.reward_anchor_l2_weight * anchor_l2
            + self.reward_collision_weight * collision
            + self.reward_drift_weight * drift
        )
        final_reward = -final_cost
        if self.reward_mode == "improvement":
            previous_cost = torch.cat(
                [
                    anchor_step_cost.new_zeros(anchor_step_cost.shape[0], 1),
                    anchor_step_cost[:, :-1],
                ],
                dim=1,
            )
            step_reward = previous_cost - anchor_step_cost
            if diffusion_prediction is not None:
                step_reward = step_reward.clone()
                step_reward[:, -1] = (
                    step_reward[:, -1] + anchor_step_cost[:, -1] - final_cost
                )
            reward = final_reward
        else:
            anchor_step_reward = -anchor_step_cost
            if diffusion_prediction is None:
                reward = anchor_step_reward[:, -1]
                step_reward = anchor_step_reward
            else:
                reward = final_reward
                step_reward = self.anchor_step_weight * anchor_step_reward
                step_reward = step_reward.clone()
                step_reward[:, -1] = step_reward[:, -1] + final_reward

        returns = step_reward.new_empty(step_reward.shape)
        running_return = step_reward.new_zeros(step_reward.shape[0])
        for step in reversed(range(self.num_select)):
            running_return = step_reward[:, step] + self.gamma * running_return
            returns[:, step] = running_return

        next_values = torch.cat(
            [
                selection.get(
                    "target_state_values", selection["state_values"]
                )[:, 1:].detach(),
                values.new_zeros(values.shape[0], 1),
            ],
            dim=1,
        )
        td_target = step_reward.detach() + self.gamma * next_values
        target = (
            (1 - self.td_weight) * returns.detach()
            + self.td_weight * td_target.detach()
        )
        advantage = target - values.detach()
        if reward.shape[0] > 1:
            advantage = advantage - advantage.mean(dim=0, keepdim=True)

        if self.policy_weight > 0:
            policy_loss = -(log_probs * advantage).mean()
        else:
            policy_loss = values.new_zeros(())
        value_loss = F.smooth_l1_loss(values, target)
        if self.entropy_weight > 0:
            entropy_loss = -entropies.mean()
        else:
            entropy_loss = values.new_zeros(())
        all_action_value_loss = self._all_action_value_loss(selection, data)
        selected_mode_value_loss = all_action_value_loss.new_zeros(())
        if self.selected_mode_value_weight > 0:
            selected_mode_cost = self._selected_mode_metric_cost(
                diffusion_prediction, data, command_prob
            )
            if selected_mode_cost is not None:
                selected_mode_value_loss = F.smooth_l1_loss(
                    values, -selected_mode_cost.to(values.dtype)
                )
        metric_bc_loss = selection.get(
            "metric_bc_loss", all_action_value_loss.new_zeros(())
        )
        metric_rank_loss = selection.get(
            "metric_rank_loss", all_action_value_loss.new_zeros(())
        )
        metric_pairwise_rank_loss = selection.get(
            "metric_pairwise_rank_loss", all_action_value_loss.new_zeros(())
        )
        diffusion_cls_metric_loss = self._diffusion_cls_metric_loss(
            diffusion_prediction,
            diffusion_classification,
            data,
            command_prob,
        )
        if diffusion_cls_metric_loss is None:
            diffusion_cls_metric_loss = all_action_value_loss.new_zeros(())

        total = self.loss_weight * (
            self.policy_weight * policy_loss
            + self.value_weight * value_loss
            + self.all_action_value_weight * all_action_value_loss
            + self.selected_mode_value_weight * selected_mode_value_loss
            + self.diffusion_cls_metric_loss_weight * diffusion_cls_metric_loss
            + self.metric_bc_weight * metric_bc_loss
            + self.metric_rank_loss_weight * metric_rank_loss
            + self.metric_pairwise_rank_loss_weight * metric_pairwise_rank_loss
            + self.entropy_weight * entropy_loss
        )
        direct_surrogate_loss = pred_l2.new_zeros(())
        if self.direct_surrogate_loss_weight > 0:
            direct_surrogate_loss = (
                self.direct_surrogate_l2_weight * pred_l2
                + self.direct_surrogate_collision_weight * collision
            ).mean()
            total = total + self.direct_surrogate_loss_weight * direct_surrogate_loss
        if self.training and self.use_target_value:
            self._ema_update_target_value_head()
        log_vars = {
            "rl_anchor_loss": total,
            "rl_anchor_policy_loss": policy_loss.detach(),
            "rl_anchor_value_loss": value_loss.detach(),
            "rl_anchor_all_action_value_loss": all_action_value_loss.detach(),
            "rl_anchor_selected_mode_value_loss": selected_mode_value_loss.detach(),
            "rl_anchor_diffusion_cls_metric_loss": (
                diffusion_cls_metric_loss.detach()
            ),
            "rl_anchor_metric_bc_loss": metric_bc_loss.detach(),
            "rl_anchor_metric_rank_loss": metric_rank_loss.detach(),
            "rl_anchor_metric_pairwise_rank_loss": metric_pairwise_rank_loss.detach(),
            "rl_anchor_direct_surrogate_loss": direct_surrogate_loss.detach(),
            "rl_anchor_entropy": entropies.mean().detach(),
            "rl_anchor_reward": reward.mean().detach(),
            "rl_anchor_l2": pred_l2.mean().detach(),
            "rl_anchor_collision_proxy": collision.mean().detach(),
        }
        if self.gate_mode == "none":
            log_vars["rl_anchor_raw_ratio"] = selection["mix_ratio"].mean().detach()
        else:
            log_vars["rl_anchor_mix"] = selection["mix_ratio"].mean().detach()
        if self.reward_drift_weight > 0:
            log_vars["rl_anchor_drift"] = drift.mean().detach()
        if selection.get("safety_scale") is not None:
            log_vars["rl_anchor_safety_scale"] = (
                selection["safety_scale"].mean().detach()
            )
        if selection.get("prior_keep_ratio") is not None:
            log_vars["rl_anchor_prior_keep_ratio"] = (
                selection["prior_keep_ratio"].detach()
            )
        if selection.get("metric_action_ratio") is not None:
            log_vars["rl_anchor_metric_action_ratio"] = (
                selection["metric_action_ratio"].detach()
            )
        if selection.get("metric_action_prob") is not None:
            log_vars["rl_anchor_metric_action_prob"] = (
                selection["metric_action_prob"].detach()
            )
        if selection.get("metric_action_acc") is not None:
            log_vars["rl_anchor_metric_action_acc"] = (
                selection["metric_action_acc"].detach()
            )
        return log_vars

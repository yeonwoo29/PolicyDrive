import torch
from mmcv.runner import get_dist_info

from mmdet.models import DETECTORS
from .perception import Perception


@DETECTORS.register_module()
class PerceptionKeypointAux(Perception):
    def __init__(
        self,
        freeze_non_aux: bool = False,
        trainable_prefixes=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.freeze_non_aux = bool(freeze_non_aux)
        if trainable_prefixes is None:
            trainable_prefixes = ("img_view_transformer.aux_",)
        self.trainable_prefixes = tuple(trainable_prefixes)
        self._freeze_applied = False
        if self.freeze_non_aux:
            self._apply_freeze_policy()

    def _apply_freeze_policy(self) -> None:
        if self._freeze_applied:
            return
        total_params = 0
        trainable_params = 0
        for name, param in self.named_parameters():
            total_params += param.numel()
            keep_trainable = any(name.startswith(prefix) for prefix in self.trainable_prefixes)
            param.requires_grad = keep_trainable
            if keep_trainable:
                trainable_params += param.numel()
        self._freeze_applied = True
        rank, _ = get_dist_info()
        if rank == 0:
            print(
                "[PerceptionKeypointAux] freeze_non_aux enabled: "
                f"trainable_params={trainable_params} total_params={total_params} "
                f"prefixes={self.trainable_prefixes}",
                flush=True,
            )

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_non_aux:
            self._apply_freeze_policy()
            for module_name, module in self.named_modules():
                if module_name and any(module_name.startswith(prefix.rstrip(".")) for prefix in self.trainable_prefixes):
                    continue
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def prepare_bev_feat(
        self,
        img,
        rot,
        tran,
        intrin,
        post_rot,
        post_tran,
        bda,
        mlp_input,
        prev_data,
        bda_paste,
        frame_id,
        img_metas=None,
        aux_heatmap=None,
        aux_tokens=None,
        aux_valid_mask=None,
    ):
        x, _ = self.image_encoder(img)
        bev_feat, img_preds = self.img_view_transformer(
            [
                x,
                rot,
                tran,
                intrin,
                post_rot,
                post_tran,
                bda,
                mlp_input,
                prev_data,
                bda_paste,
                aux_heatmap,
                aux_tokens,
                aux_valid_mask,
            ],
            frame_id,
        )
        if self.pre_process:
            bev_feat = self.pre_process_net(bev_feat)[0]
        return bev_feat, img_preds

    def prepare_inputs(self, inputs, stereo=False):
        B, N, C, H, W = inputs[0].shape
        N = N // self.num_frame
        imgs = inputs[0].view(B, N, self.num_frame, C, H, W)
        imgs = torch.split(imgs, 1, 2)
        imgs = [t.squeeze(2) for t in imgs]
        sensor2egos, ego2globals, intrins, post_rots, post_trans, bda = inputs[1:7]

        sensor2egos = sensor2egos.view(B, self.num_frame, N, 4, 4)
        ego2globals = ego2globals.view(B, self.num_frame, N, 4, 4)

        keyego2global = ego2globals[:, 0, 0, ...].unsqueeze(1).unsqueeze(1)
        global2keyego = torch.inverse(keyego2global.double().cpu()).to(keyego2global.device)
        sensor2keyegos = global2keyego @ ego2globals.double() @ sensor2egos.double()
        sensor2keyegos = sensor2keyegos.float()

        curr2adjsensor = None
        if stereo:
            sensor2egos_cv, ego2globals_cv = sensor2egos, ego2globals
            sensor2egos_curr = sensor2egos_cv[:, : self.temporal_frame, ...].double()
            ego2globals_curr = ego2globals_cv[:, : self.temporal_frame, ...].double()
            sensor2egos_adj = sensor2egos_cv[:, 1 : self.temporal_frame + 1, ...].double()
            ego2globals_adj = ego2globals_cv[:, 1 : self.temporal_frame + 1, ...].double()
            curr2adjsensor = torch.inverse(ego2globals_adj @ sensor2egos_adj) @ ego2globals_curr @ sensor2egos_curr
            curr2adjsensor = curr2adjsensor.float()
            curr2adjsensor = torch.split(curr2adjsensor, 1, 1)
            curr2adjsensor = [p.squeeze(1) for p in curr2adjsensor]
            curr2adjsensor.extend([None for _ in range(self.extra_ref_frames)])
            assert len(curr2adjsensor) == self.num_frame

        extra = [
            sensor2keyegos,
            ego2globals,
            intrins.view(B, self.num_frame, N, 3, 3),
            post_rots.view(B, self.num_frame, N, 3, 3),
            post_trans.view(B, self.num_frame, N, 3),
        ]
        extra = [torch.split(t, 1, 1) for t in extra]
        extra = [[p.squeeze(1) for p in t] for t in extra]
        sensor2keyegos, ego2globals, intrins, post_rots, post_trans = extra

        aux_heatmaps = inputs[7].view(B, N, self.num_frame, *inputs[7].shape[2:])
        aux_tokens = inputs[8].view(B, N, self.num_frame, *inputs[8].shape[2:])
        aux_valid_masks = inputs[9].view(B, N, self.num_frame, *inputs[9].shape[2:])
        aux_heatmaps = [t.squeeze(2) for t in torch.split(aux_heatmaps, 1, 2)]
        aux_tokens = [t.squeeze(2) for t in torch.split(aux_tokens, 1, 2)]
        aux_valid_masks = [t.squeeze(2) for t in torch.split(aux_valid_masks, 1, 2)]

        if len(inputs) == 12:
            prev_data = inputs[10]
            bda_paste = inputs[11]
        else:
            prev_data = None
            bda_paste = None

        return (
            imgs,
            sensor2keyegos,
            ego2globals,
            intrins,
            post_rots,
            post_trans,
            bda,
            curr2adjsensor,
            prev_data,
            bda_paste,
            aux_heatmaps,
            aux_tokens,
            aux_valid_masks,
        )

    def extract_img_feat(self, img, img_metas, **kwargs):
        (
            imgs,
            rots,
            trans,
            intrins,
            post_rots,
            post_trans,
            bda,
            _,
            prev_data,
            bda_paste,
            aux_heatmaps,
            aux_tokens,
            aux_valid_masks,
        ) = self.prepare_inputs(img)
        bev_feat_list = []
        img_preds_list = []
        key_frame = True
        for frame_id, frame_inputs in enumerate(
            zip(imgs, rots, trans, intrins, post_rots, post_trans, aux_heatmaps, aux_tokens, aux_valid_masks)
        ):
            img, rot, tran, intrin, post_rot, post_tran, aux_heatmap, aux_token, aux_valid_mask = frame_inputs
            if key_frame or self.with_prev:
                mlp_input = self.img_view_transformer.get_mlp_input(rots[0], trans[0], intrin, post_rot, post_tran, bda)
                inputs_curr = (
                    img,
                    rot,
                    tran,
                    intrin,
                    post_rot,
                    post_tran,
                    bda,
                    mlp_input,
                    prev_data,
                    bda_paste,
                )
                if key_frame:
                    bev_feat, img_preds = self.prepare_bev_feat(
                        *inputs_curr,
                        frame_id,
                        img_metas=img_metas,
                        aux_heatmap=aux_heatmap,
                        aux_tokens=aux_token,
                        aux_valid_mask=aux_valid_mask,
                    )
                else:
                    with torch.no_grad():
                        bev_feat, img_preds = self.prepare_bev_feat(
                            *inputs_curr,
                            frame_id,
                            aux_heatmap=aux_heatmap,
                            aux_tokens=aux_token,
                            aux_valid_mask=aux_valid_mask,
                        )
            else:
                bev_feat = torch.zeros_like(bev_feat_list[0])
                img_preds = None
            bev_feat_list.append(bev_feat)
            img_preds_list.append(img_preds)
            key_frame = False

        if self.align_after_view_transfromation:
            for adj_id in range(1, self.num_frame):
                bev_feat_list[adj_id] = self.shift_feature(
                    bev_feat_list[adj_id],
                    [trans[0], trans[adj_id]],
                    [rots[0], rots[adj_id]],
                    bda,
                )

        bev_feat = torch.cat(bev_feat_list, dim=1)
        x = self.bev_encoder(bev_feat)
        return [x], img_preds_list

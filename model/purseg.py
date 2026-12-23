from typing import Optional, Tuple
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.stratified_transformer import Stratified
from model.common import MLPWithoutResidual, KPConvResBlock, AggregatorLayer

import torch_points_kernels as tp
from util.logger import get_logger
from lib.pointops2.functions import pointops
from model.purification import RecurrentPrototypePurification

class PurSeg(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.n_way = args.n_way
        self.k_shot = args.k_shot
        self.n_subprototypes = args.n_subprototypes
        self.n_queries = args.n_queries
        self.n_classes = self.n_way + 1
        self.args = args
        self.criterion = nn.CrossEntropyLoss(
            weight=torch.tensor([0.1] + [1 for _ in range(self.n_way)]),
            ignore_index=args.ignore_label,
        )
        self.criterion_base = nn.CrossEntropyLoss(
            ignore_index=args.ignore_label
        )

        args.patch_size = args.grid_size * args.patch_size
        args.window_size = [
            args.patch_size * args.window_size * (2**i)
            for i in range(args.num_layers)
        ]
        args.grid_sizes = [
            args.patch_size * (2**i) for i in range(args.num_layers)
        ]
        args.quant_sizes = [
            args.quant_size * (2**i) for i in range(args.num_layers)
        ]

        if args.data_name == "s3dis":
            self.base_classes = 6
            if args.cvfold == 1:
                self.base_class_to_pred_label = {
                    0: 1,
                    3: 2,
                    4: 3,
                    8: 4,
                    10: 5,
                    11: 6,
                }
            else:
                self.base_class_to_pred_label = {
                    1: 1,
                    2: 2,
                    5: 3,
                    6: 4,
                    7: 5,
                    9: 6,
                }
        else:
            self.base_classes = 10
            if args.cvfold == 1:
                self.base_class_to_pred_label = {
                    2: 1,
                    3: 2,
                    5: 3,
                    6: 4,
                    7: 5,
                    10: 6,
                    12: 7,
                    13: 8,
                    14: 9,
                    19: 10,
                }
            else:
                self.base_class_to_pred_label = {
                    1: 1,
                    4: 2,
                    8: 3,
                    9: 4,
                    11: 5,
                    15: 6,
                    16: 7,
                    17: 8,
                    18: 9,
                    20: 10,
                }

        self.logger = get_logger(args.save_path)

        self.encoder = Stratified(
            args.downsample_scale,
            args.depths,
            args.channels,
            args.num_heads,
            args.window_size,
            args.up_k,
            args.grid_sizes,
            args.quant_sizes,
            rel_query=args.rel_query,
            rel_key=args.rel_key,
            rel_value=args.rel_value,
            drop_path_rate=args.drop_path_rate,
            concat_xyz=args.concat_xyz,
            num_classes=self.args.classes // 2 + 1,
            ratio=args.ratio,
            k=args.k,
            prev_grid_size=args.grid_size,
            sigma=1.0,
            num_layers=args.num_layers,
            stem_transformer=args.stem_transformer,
            backbone=True,
            logger=get_logger(args.save_path),
        )

        self.feat_dim = args.channels[2]



        self.lin1 = nn.Sequential(
            nn.Linear(self.n_subprototypes, self.feat_dim),
            nn.ReLU(inplace=True),
        )

        self.kpconv = KPConvResBlock(
            self.feat_dim, self.feat_dim, 0.04, sigma=2
        )

        self.cls = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(self.feat_dim, self.n_classes),
        )

        self.bk_ffn = nn.Sequential(
            nn.Linear(self.feat_dim + self.feat_dim // 2, 4 * self.feat_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(4 * self.feat_dim, self.feat_dim),
        )

        if self.args.data_name == "s3dis":
            agglayers = 2
        else:
            agglayers = 4

        print(f"use agglayers {agglayers}")
        self.agglayers = nn.ModuleList(
            [
                AggregatorLayer(
                    hidden_dim=self.feat_dim,
                    guidance_dim=0,
                    nheads=4,
                    attention_type="linear",
                )
                for _ in range(agglayers)
            ]
        )


        self.prototype_purification = RecurrentPrototypePurification(
            feature_dim=self.feat_dim,
            num_ways=self.n_way,
            prototypes_per_class=self.n_subprototypes,
            calibration_floor=0.8 if args.data_name == "s3dis" else 0.3,
            num_iterations=3,
        )


        if self.n_way == 1:
            self.class_reduce = nn.Sequential(
                nn.LayerNorm(self.feat_dim),
                nn.Conv1d(self.n_classes, 1, kernel_size=1),
                nn.ReLU(inplace=True),
            )
        else:
            self.class_reduce = MLPWithoutResidual(
                self.feat_dim * (self.n_way + 1), self.feat_dim
            )

        self.bg_proto_reduce = MLPWithoutResidual(
            self.n_subprototypes * self.n_way, self.n_subprototypes
        )

        self.init_weights()

        self.register_buffer(
            "base_prototypes", torch.zeros(self.base_classes, self.feat_dim)
        )

    def init_weights(self):
        for name, m in self.named_parameters():
            if "class_attention.base_merge" in name:
                continue
            if m.dim() > 1:
                nn.init.xavier_uniform_(m)

    def main_process(self):
        return not self.args.multiprocessing_distributed or (
            self.args.multiprocessing_distributed
            and self.args.rank % self.args.ngpus_per_node == 0
        )


    def forward(
        self,
        support_offset: torch.Tensor,
        support_x: torch.Tensor,
        support_y: torch.Tensor,
        query_offset: torch.Tensor,
        query_x: torch.Tensor,
        query_y: torch.Tensor,
        epoch: int,
        support_base_y: Optional[torch.Tensor] = None,
        query_base_y: Optional[torch.Tensor] = None,
        sampled_classes: Optional[np.array] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:


        (
            support_feat,
            support_x_low,
            support_offset_low,
            support_y_low,
            _,
            support_base_y,
        ) = self.getFeatures(
            support_x, support_offset, support_y, support_base_y
        )
        assert support_y_low.shape[0] == support_x_low.shape[0]

        support_offset_low = support_offset_low[:-1].long().cpu()
        support_feat = torch.tensor_split(support_feat, support_offset_low)
        support_x_low = torch.tensor_split(support_x_low, support_offset_low)
        if support_base_y is not None:
            support_base_y = torch.tensor_split(
                support_base_y, support_offset_low
            )


        fg_mask = support_y_low
        bg_mask = torch.logical_not(support_y_low)
        fg_mask = torch.tensor_split(fg_mask, support_offset_low)
        bg_mask = torch.tensor_split(bg_mask, support_offset_low)


        fg_prototypes = self.getPrototypes(
            support_x_low,
            support_feat,
            fg_mask,
            k=self.n_subprototypes // self.k_shot,
        )
        bg_prototype = self.getPrototypes(
            support_x_low,
            support_feat,
            bg_mask,
            k=self.n_subprototypes // self.k_shot,
        )


        if bg_prototype.shape[0] > self.n_subprototypes:
            bg_prototype = self.bg_proto_reduce(
                bg_prototype.permute(1, 0)
            ).permute(1, 0)


        (
            query_feat,
            query_x_low,
            query_offset_low,
            query_y_low,
            q_base_pred,
            query_base_y,
        ) = self.getFeatures(query_x, query_offset, query_y, query_base_y)


        query_offset_low_cpu = query_offset_low[:-1].long().cpu()
        query_feat = torch.tensor_split(query_feat, query_offset_low_cpu)
        query_x_low_list = torch.tensor_split(
            query_x_low, query_offset_low_cpu
        )
        if query_base_y is not None:
            query_base_y_list = torch.tensor_split(
                query_base_y, query_offset_low_cpu
            )


        if self.training:
            for base_feat, base_y in zip(
                list(query_feat) + list(support_feat),
                list(query_base_y_list) + list(support_base_y),
            ):
                cur_baseclsses = base_y.unique()
                cur_baseclsses = cur_baseclsses[
                    cur_baseclsses != 0
                ]
                for class_label in cur_baseclsses:
                    class_mask = base_y == class_label
                    class_features = (
                        base_feat[class_mask].sum(dim=0) / class_mask.sum()
                    ).detach()

                    if torch.all(self.base_prototypes[class_label - 1] == 0):
                        self.base_prototypes[class_label - 1] = class_features
                    else:
                        self.base_prototypes[class_label - 1] = (
                            self.base_prototypes[class_label - 1] * 0.995
                            + class_features * 0.005
                        )
            mask_list = [
                self.base_class_to_pred_label[base_cls] - 1
                for base_cls in sampled_classes
            ]
            base_mask = self.base_prototypes.new_ones(
                (self.base_prototypes.shape[0]), dtype=torch.bool
            )
            base_mask[mask_list] = False
            base_avail_pts = self.base_prototypes[base_mask]
            assert len(base_avail_pts) == self.base_classes - self.n_way
        else:
            base_avail_pts = self.base_prototypes


        query_pred = []
        for i, q_feat in enumerate(query_feat):
            try:
                if epoch < 1:
                    base_guidance = None
                else:
                    base_similarity = F.cosine_similarity(
                        q_feat[:, None, :],
                        base_avail_pts[None, :, :],
                        dim=2,
                    )
                    base_guidance = base_similarity.max(dim=1, keepdim=True)[
                        0
                    ]


                coord = query_x_low_list[i]


                purified_foreground_prototypes = self.prototype_purification(
                    fg_prototypes, q_feat, coord
                )
                purified_prototypes = torch.cat(
                    [bg_prototype, purified_foreground_prototypes], dim=0
                )


                purified_correlations = F.cosine_similarity(
                    q_feat[:, None, :],
                    purified_prototypes[None, :, :],
                    dim=2,
                )

                purified_correlations = purified_correlations.view(
                    purified_correlations.shape[0], self.n_way + 1, self.n_subprototypes
                )

                if torch.isnan(purified_correlations).any():
                    raise ValueError("NaN in purified_correlations")


                correlations = (
                    self.lin1(purified_correlations)
                    .permute(2, 1, 0)
                    .unsqueeze(0)
                )

                if torch.isnan(correlations).any():
                    raise ValueError("NaN after lin1 layer")


                for layer in self.agglayers:
                    correlations = layer(
                        correlations, base_guidance
                    )
                    if torch.isnan(correlations).any():
                        raise ValueError(f"NaN after agglayer")

                correlations = (
                    correlations.squeeze(0).permute(2, 1, 0).contiguous()
                )

                if torch.isnan(correlations).any():
                    raise ValueError("NaN after permute")


                if self.n_way == 1:
                    correlations = self.class_reduce(correlations).squeeze(1)
                else:
                    correlations = self.class_reduce(
                        correlations.view(correlations.shape[0], -1)
                    )

                if torch.isnan(correlations).any():
                    raise ValueError("NaN after class reduce")


                batch = torch.zeros(
                    correlations.shape[0], dtype=torch.int64, device=coord.device
                )
                sigma = 2.0
                radius = 2.5 * self.args.grid_size * sigma
                neighbors = tp.ball_query(
                    radius,
                    self.args.max_num_neighbors,
                    coord,
                    coord,
                    mode="partial_dense",
                    batch_x=batch,
                    batch_y=batch,
                )[
                    0
                ]
                correlations = self.kpconv(
                    correlations, coord, batch, neighbors.clone()
                )
                if torch.isnan(correlations).any():
                    raise ValueError("NaN detected after kpconv layer")


                out = self.cls(correlations)

                if torch.isnan(out).any():
                    raise ValueError("NaN detected in final output (cls layer)")
                query_pred.append(out)

            except Exception as e:
                print(f"\n==== Error occurred at query_feat[{i}]: {str(e)}")
                print(f"q_feat: shape={q_feat.shape}, has_nan={torch.isnan(q_feat).any()}")
                raise

        query_pred = torch.cat(query_pred)
        assert not torch.any(
            torch.isnan(query_pred)
        ), "torch.any(torch.isnan(query_pred))"
        loss = self.criterion(query_pred, query_y_low)
        if query_base_y is not None:
            loss += self.criterion_base(q_base_pred, query_base_y.cuda())

        final_pred = (
            pointops.interpolation(
                query_x_low,
                query_x[:, :3].cuda().contiguous(),
                query_pred.contiguous(),
                query_offset_low,
                query_offset.cuda(),
            )
            .transpose(0, 1)
            .unsqueeze(0)
        )

        return final_pred, loss

    def getFeatures(self, ptclouds, offset, gt, query_base_y=None):


        coord, feat = (
            ptclouds[:, :3].contiguous(),
            ptclouds[:, 3:6].contiguous(),
        )

        offset_ = offset.clone()
        offset_[1:] = offset_[1:] - offset_[:-1]
        batch = torch.cat(
            [torch.tensor([ii] * o) for ii, o in enumerate(offset_)], 0
        ).long()

        sigma = 1.0
        radius = 2.5 * self.args.grid_size * sigma
        batch = batch.to(coord.device)
        neighbor_idx = tp.ball_query(
            radius,
            self.args.max_num_neighbors,
            coord,
            coord,
            mode="partial_dense",
            batch_x=batch,
            batch_y=batch,
        )[
            0
        ]

        coord, feat, offset, gt = (
            coord.cuda(non_blocking=True),
            feat.cuda(non_blocking=True),
            offset.cuda(non_blocking=True),
            gt.cuda(non_blocking=True),
        )
        batch = batch.cuda(non_blocking=True)
        neighbor_idx = neighbor_idx.cuda(non_blocking=True)
        assert batch.shape[0] == feat.shape[0]

        if self.args.concat_xyz:
            feat = torch.cat([feat, coord], 1)

        feat, coord, offset, gt, base_pred, query_base_y = self.encoder(
            feat, coord, offset, batch, neighbor_idx, gt, query_base_y
        )

        feat = self.bk_ffn(feat)
        return feat, coord, offset, gt, base_pred, query_base_y

    def getPrototypes(self, coords, feats, masks, k=100):


        prototypes = []
        for i in range(0, self.n_way * self.k_shot):
            coord = coords[i][:, :3]
            feat = feats[i]
            mask = masks[i].bool()

            coord_mask = coord[mask]
            feat_mask = feat[mask]
            protos = self.getMutiplePrototypes(
                coord_mask, feat_mask, k
            )
            prototypes.append(protos)

        prototypes = torch.cat(prototypes)
        return prototypes

    def getMutiplePrototypes(self, coord, feat, num_prototypes):


        if feat.shape[0] <= num_prototypes:
            no_feats = feat.new_zeros(
                1,
                self.feat_dim,
            ).expand(num_prototypes - feat.shape[0], -1)
            feat = torch.cat([feat, no_feats])
            return feat


        fps_index = pointops.furthestsampling(
            coord,
            torch.cuda.IntTensor([coord.shape[0]]),
            torch.cuda.IntTensor([num_prototypes]),
        ).long()


        num_prototypes = len(fps_index)
        farthest_seeds = feat[fps_index]
        distances = torch.linalg.norm(
            feat[:, None, :] - farthest_seeds[None, :, :], dim=2
        )


        assignments = torch.argmin(distances, dim=1)


        prototypes = torch.zeros(
            (num_prototypes, self.feat_dim), device="cuda"
        )
        for i in range(num_prototypes):
            selected = torch.nonzero(assignments == i).squeeze(
                1
            )
            selected = feat[selected, :]
            if (
                len(selected) == 0
            ):

                prototypes[i] = feat[fps_index[i]]
                if self.main_process():
                    self.logger.info("len(selected) == 0")
            else:
                prototypes[i] = selected.mean(0)

        return prototypes

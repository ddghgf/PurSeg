import torch
import torch.nn as nn

from einops import rearrange

from torch_points3d.core.common_modules import FastBatchNorm1d
from torch_points3d.modules.KPConv.kernels import KPConvLayer
from util.logger import get_logger

class KPConvResBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        prev_grid_size,
        sigma=1.0,
        negative_slope=0.2,
        bn_momentum=0.02,
    ):
        super().__init__()
        d_2 = out_channels // 4
        activation = nn.LeakyReLU(negative_slope=negative_slope)
        self.unary_1 = torch.nn.Sequential(
            nn.Linear(in_channels, d_2, bias=False),
            FastBatchNorm1d(d_2, momentum=bn_momentum),
            activation,
        )
        self.unary_2 = torch.nn.Sequential(
            nn.Linear(d_2, out_channels, bias=False),
            FastBatchNorm1d(out_channels, momentum=bn_momentum),
            activation,
        )
        self.kpconv = KPConvLayer(
            d_2, d_2, point_influence=prev_grid_size * sigma, add_one=False
        )
        self.bn = FastBatchNorm1d(out_channels, momentum=bn_momentum)
        self.activation = activation

        if in_channels != out_channels:
            self.shortcut_op = torch.nn.Sequential(
                nn.Linear(in_channels, out_channels, bias=False),
                FastBatchNorm1d(out_channels, momentum=bn_momentum),
            )
        else:
            self.shortcut_op = nn.Identity()

    def forward(self, feats, xyz, batch, neighbor_idx):




        shortcut = feats.clone()
        feats = self.unary_1(feats)
        feats = self.kpconv(xyz, xyz, neighbor_idx, feats)
        feats = self.unary_2(feats)
        shortcut = self.shortcut_op(shortcut)
        feats = feats + shortcut
        return feats


def elu_feature_map(x):
    return torch.nn.functional.elu(x) + 1


class FullAttention(nn.Module):
    def __init__(self, use_dropout=False, attention_dropout=0.1,logger=None):
        super().__init__()
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(attention_dropout)
        self.logger = logger

    def forward(self, queries, keys, values, q_mask=None, kv_mask=None):










        if self.logger and (torch.isnan(queries).any() or torch.isinf(queries).any()):
            self.logger.warning(
                f"fullattention NAN/INF in queries,shapeL{queries.shape},"
                f"min: {queries.min().item():.4f}, max: {queries.max().item():.4f}"
            )

        if self.logger and (torch.isnan(keys).any() or torch.isinf(keys).any()):
            self.logger.warning(
                f"FullAttention - NaN/Inf in keys, shape: {keys.shape}, "
                f"min: {keys.min().item():.4f}, max: {keys.max().item():.4f}"
            )



        QK = torch.einsum("nlhd,nshd->nlsh", queries, keys)

        if self.logger and (torch.isnan(QK).any() or torch.isinf(QK).any()):
            self.logger.warning(
                f"FullAttention - NaN/Inf in QK, shape: {QK.shape}, "
                f"min: {QK.min().item():.4f}, max: {QK.max().item():.4f}, mean: {QK.mean().item():.4f}"
            )


        if kv_mask is not None:
            QK.masked_fill_(
                ~(q_mask[:, :, None, None] * kv_mask[:, None, :, None]),
                float("-inf"),
            )


        softmax_temp = 1.0 / queries.size(3) ** 0.5
        A = torch.softmax(softmax_temp * QK, dim=2)

        if self.logger and (torch.isnan(A).any() or torch.isinf(A).any()):
            self.logger.warning(
                f"FullAttention - NaN/Inf in QK_stable, shape: {A.shape}, "
                f"min: {A.min().item():.4f}, max: {A.max().item():.4f}"
            )
        if self.use_dropout:
            A = self.dropout(A)

        queried_values = torch.einsum("nlsh,nshd->nlhd", A, values)
        if self.logger and (torch.isnan(queried_values).any() or torch.isinf(queried_values).any()):
            self.logger.warning(
                f"FullAttention - NaN/Inf in queried_values, shape: {queried_values.shape}, "
                f"min: {queried_values.min().item():.4f}, max: {queried_values.max().item():.4f}"
            )

        return queried_values.contiguous()


class LinearAttention(nn.Module):
    def __init__(self, eps=1e-6,logger=None):
        super().__init__()
        self.feature_map = elu_feature_map
        self.eps = eps
        self.logger = logger

    def forward(self, queries, keys, values):










        Q = self.feature_map(queries)
        K = self.feature_map(keys)
        if self.logger and (torch.isnan(Q).any() or torch.isinf(Q).any()):
            self.logger.warning(
                f"LinearAttention - NaN/Inf in Q after feature_map, shape: {Q.shape}, "
                f"min: {Q.min().item():.4f}, max: {Q.max().item():.4f}"
            )
        if self.logger and (torch.isnan(K).any() or torch.isinf(K).any()):
            self.logger.warning(
                f"LinearAttention - NaN/Inf in K after feature_map, shape: {K.shape}, "
                f"min: {K.min().item():.4f}, max: {K.max().item():.4f}"
            )


        v_length = values.size(1)
        values = values / v_length
        KV = torch.einsum("nshd,nshv->nhdv", K, values)
        if self.logger and (torch.isnan(KV).any() or torch.isinf(KV).any()):
            self.logger.warning(
                f"LinearAttention - NaN/Inf in KV, shape: {KV.shape}, "
                f"min: {KV.min().item():.4f}, max: {KV.max().item():.4f}"
            )

        Z = 1 / (torch.einsum("nlhd,nhd->nlh", Q, K.sum(dim=1)) + self.eps)
        if self.logger and (torch.isnan(Z).any() or torch.isinf(Z).any()):
            self.logger.warning(
                f"LinearAttention - NaN/Inf in Z, shape: {Z.shape}, "
                f"min: {Z.min().item():.4f}, max: {Z.max().item():.4f}"
            )
        queried_values = (
            torch.einsum("nlhd,nhdv,nlh->nlhv", Q, KV, Z) * v_length
        )
        if self.logger and (torch.isnan(queried_values).any() or torch.isinf(queried_values).any()):
            self.logger.warning(
                f"LinearAttention - NaN/Inf in queried_values, shape: {queried_values.shape}, "
                f"min: {queried_values.min().item():.4f}, max: {queried_values.max().item():.4f}"
            )

        return queried_values.contiguous()


class AttentionLayer(nn.Module):
    def __init__(
        self, hidden_dim, guidance_dim, nheads=8, attention_type="linear",logger=None
    ):
        super().__init__()
        self.nheads = nheads
        self.q = nn.Linear(hidden_dim + guidance_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim + guidance_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)
        self.logger=logger

        if attention_type == "linear":
            self.attention = LinearAttention()
        elif attention_type == "full":
            self.attention = FullAttention()
        else:
            raise NotImplementedError

    def forward(self, x):





        if self.logger and (torch.isnan(x).any() or torch.isinf(x).any()):
            self.logger.warning(
                f"AttentionLayer - NaN/Inf in input x, shape: {x.shape}, "
                f"min: {x.min().item():.4f}, max: {x.max().item():.4f}"
            )
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        if self.logger and (torch.isnan(q).any() or torch.isinf(q).any()):
            self.logger.warning(
                f"AttentionLayer - NaN/Inf in q after linear, shape: {q.shape}, "
                f"min: {q.min().item():.4f}, max: {q.max().item():.4f}"
            )

        if self.logger and (torch.isnan(k).any() or torch.isinf(k).any()):
            self.logger.warning(
                f"AttentionLayer - NaN/Inf in k after linear, shape: {k.shape}, "
                f"min: {k.min().item():.4f}, max: {k.max().item():.4f}"
            )

        if self.logger and (torch.isnan(v).any() or torch.isinf(v).any()):
            self.logger.warning(
                f"AttentionLayer - NaN/Inf in v after linear, shape: {v.shape}, "
                f"min: {v.min().item():.4f}, max: {v.max().item():.4f}"
            )



        q = rearrange(q, "B L (H D) -> B L H D", H=self.nheads)
        k = rearrange(k, "B S (H D) -> B S H D", H=self.nheads)
        v = rearrange(v, "B S (H D) -> B S H D", H=self.nheads)

        if self.logger and (torch.isnan(q).any() or torch.isinf(q).any()):
            self.logger.warning(
                f"AttentionLayer - NaN/Inf in q after rearrange, shape: {q.shape}"
            )

        if self.logger and (torch.isnan(k).any() or torch.isinf(k).any()):
            self.logger.warning(
                f"AttentionLayer - NaN/Inf in k after rearrange, shape: {k.shape}"
            )

        if self.logger and (torch.isnan(v).any() or torch.isinf(v).any()):
            self.logger.warning(
                f"AttentionLayer - NaN/Inf in v after rearrange, shape: {v.shape}"
            )


        out = self.attention(q, k, v)
        if self.logger and (torch.isnan(out).any() or torch.isinf(out).any()):
            self.logger.warning(
                f"AttentionLayer - NaN/Inf in attention output, shape: {out.shape}, "
                f"min: {out.min().item():.4f}, max: {out.max().item():.4f}, mean: {out.mean().item():.4f}"
            )
        out = rearrange(out, "B L H D -> B L (H D)")
        if self.logger and (torch.isnan(out).any() or torch.isinf(out).any()):
            self.logger.warning(
                f"AttentionLayer - NaN/Inf in final output, shape: {out.shape}, "
                f"min: {out.min().item():.4f}, max: {out.max().item():.4f}, mean: {out.mean().item():.4f}"
            )
        return out


class ClassTransformerLayer(nn.Module):
    def __init__(
        self,
        hidden_dim=64,
        guidance_dim=64,
        nheads=8,
        attention_type="linear",
        logger=None,
    ) -> None:
        super().__init__()
        self.attention = AttentionLayer(
            hidden_dim,
            guidance_dim,
            nheads=nheads,
            attention_type=attention_type,
        )
        self.MLP = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.logger=logger
        self.norm_xbg = nn.LayerNorm([2, hidden_dim])
        self.base_merge = nn.Conv1d(2, 1, kernel_size=1, bias=False)
        self.base_merge.weight = nn.Parameter(
            torch.tensor([[1.0], [0.0]]).reshape_as(self.base_merge.weight)
        )

    def forward(self, x, base_pred):





        if torch.isnan(x).any() or torch.isinf(x).any():
            self.logger.warning(
                f"NaN/Inf in input x, shape: {x.shape}"
            )

        if base_pred is not None and (torch.isnan(base_pred).any() or torch.isinf(base_pred).any()):
            self.logger.warning(
                f"NaN/Inf in base_pred, shape: {base_pred.shape}"
            )

        B, _, _, N = x.size()
        x_pool = rearrange(x, "B C T N -> (B N) T C")

        if base_pred is not None:
            x_bg = x_pool[:, :1].clone()

            if torch.isnan(x_bg).any() or torch.isinf(x_bg).any():
                self.logger.warning(
                    f"NaN/Inf in x_bg, shape: {x_bg.shape}"
                )


            base_expanded = base_pred.unsqueeze(-1).repeat(1, 1, x_bg.shape[-1])
            if torch.isnan(base_expanded).any() or torch.isinf(base_expanded).any():
                self.logger.warning(
                    f"NaN/Inf in base_expanded, shape: {base_expanded.shape}"
                )

            concat = torch.cat([x_bg, base_expanded], dim=1)
            if torch.isnan(concat).any() or torch.isinf(concat).any():
                self.logger.warning(
                    f"NaN/Inf in concat, shape: {concat.shape}"
                )

            normed = self.norm_xbg(concat)
            if torch.isnan(normed).any() or torch.isinf(normed).any():
                self.logger.warning(
                    f"NaN/Inf in normed, shape: {normed.shape}"
                )

            merged = self.base_merge(normed)
            if torch.isnan(merged).any() or torch.isinf(merged).any():
                self.logger.warning(
                    f"NaN/Inf in merged, shape: {merged.shape}"
                )

            x_pool[:, :1] = merged
            if torch.isnan(x_pool).any() or torch.isinf(x_pool).any():
                self.logger.warning(
                    f"NaN/Inf in x_pool after base merge, shape: {x_pool.shape}"
                )



        norm1_out = self.norm1(x_pool)
        if torch.isnan(norm1_out).any() or torch.isinf(norm1_out).any():
            self.logger.warning(
                f"NaN/Inf in norm1_out, shape: {norm1_out.shape}"
            )

        attn_out = self.attention(norm1_out)
        if torch.isnan(attn_out).any() or torch.isinf(attn_out).any():
            self.logger.warning(
                f"NaN/Inf in attn_out, shape: {attn_out.shape}, "
                f"min: {attn_out.min().item():.4f}, max: {attn_out.max().item():.4f}, "
                f"mean: {attn_out.mean().item():.4f}"
            )

        x_pool = x_pool + attn_out
        if torch.isnan(x_pool).any() or torch.isinf(x_pool).any():
            self.logger.warning(
                f"NaN/Inf in x_pool after attention, shape: {x_pool.shape}"
            )


        norm2_out = self.norm2(x_pool)
        if torch.isnan(norm2_out).any() or torch.isinf(norm2_out).any():
            self.logger.warning(
                f"NaN/Inf in norm2_out, shape: {norm2_out.shape}"
            )

        mlp_out = self.MLP(norm2_out)
        if torch.isnan(mlp_out).any() or torch.isinf(mlp_out).any():
            self.logger.warning(
                f"NaN/Inf in mlp_out, shape: {mlp_out.shape}"
            )

        x_pool = x_pool + mlp_out
        if torch.isnan(x_pool).any() or torch.isinf(x_pool).any():
            self.logger.warning(
                f"NaN/Inf in x_pool after MLP, shape: {x_pool.shape}"
            )
            x_pool = torch.nan_to_num(x_pool, nan=0.0, posinf=1e6, neginf=-1e6)


        x_pool = rearrange(x_pool, "(B N) T C -> B C T N", N=N)
        if torch.isnan(x_pool).any() or torch.isinf(x_pool).any():
            self.logger.warning(
                f"NaN/Inf in rearranged x_pool, shape: {x_pool.shape}"
            )
        output = x + x_pool
        if torch.isnan(output).any() or torch.isinf(output).any():
            self.logger.warning(
                f"NaN/Inf in final output, shape: {output.shape}"
            )
        return output


class SpatialTransformerLayer(nn.Module):
    def __init__(
        self,
        hidden_dim=64,
        guidance_dim=64,
        nheads=8,
        attention_type="linear",
    ) -> None:
        super().__init__()
        self.attention = AttentionLayer(
            hidden_dim,
            guidance_dim,
            nheads=nheads,
            attention_type=attention_type,
        )
        self.MLP = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x):




        B, _, T, N = x.size()

        x_pool = rearrange(x, "B C T N -> (B T) N C")

        x_pool = x_pool + self.attention(self.norm1(x_pool))
        x_pool = x_pool + self.MLP(self.norm2(x_pool))

        x_pool = rearrange(x_pool, "(B T) N C -> B C T N", T=T)

        x = x + x_pool
        return x


class AggregatorLayer(nn.Module):
    def __init__(
        self,
        hidden_dim=64,
        guidance_dim=512,
        nheads=4,
        attention_type="linear",
        logger=None,
    ) -> None:
        super().__init__()
        self.logger=logger
        self.spatial_attention = SpatialTransformerLayer(
            hidden_dim,
            guidance_dim,
            nheads=nheads,
            attention_type=attention_type,
        )

        self.class_attention = ClassTransformerLayer(
            hidden_dim,
            guidance_dim,
            nheads=nheads,
            attention_type=attention_type,
            logger=self.logger
        )


    def forward(self, x, basept_guidance):




        if torch.isnan(x).any() or torch.isinf(x).any():
            self.logger.warning("Warning: NaN/Inf detected in AggregatorLayer input")

        x = self.spatial_attention(x)
        if torch.isnan(x).any():
            self.logger.warning("NaN after spatial_attention")

        x = self.class_attention(x, basept_guidance)
        if torch.isnan(x).any():
            self.logger.warning("NaN after class_attention")

        if torch.isnan(x).any() or torch.isinf(x).any():
            self.logger.warning("NaN/Inf after AggregatorLayer")

        return x


class MLPWithoutResidual(nn.Module):
    def __init__(self, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.fc2 = nn.Linear(4 * hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

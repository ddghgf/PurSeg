import torch
import torch.nn as nn
import torch.nn.functional as F


class DensityAwareBackgroundEstimation(nn.Module):
    def __init__(
        self,
        feature_dim,
        num_ways,
        prototypes_per_class,
        calibration_floor,
        num_negative_queries=8,
        neighborhood_size=32,
        background_quantile=0.3,
    ):
        super().__init__()
        self.num_ways = num_ways
        self.prototypes_per_class = prototypes_per_class
        self.calibration_floor = calibration_floor
        self.neighborhood_size = neighborhood_size
        self.background_quantile = background_quantile
        self.density_mlp = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid()
        )
        self.geometry_mlp = nn.Sequential(
            nn.Linear(feature_dim + 4, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
        )
        self.background_norm = nn.LayerNorm(feature_dim)
        self.negative_queries = nn.Parameter(
            torch.randn(num_negative_queries, feature_dim) * 0.02
        )
        self.negative_attention = nn.MultiheadAttention(
            feature_dim, num_heads=8, batch_first=True
        )

    def estimate_density(self, coordinates):
        num_points = coordinates.shape[0]
        if num_points == 1:
            return coordinates.new_full((1, 1), 0.5)
        k = min(self.neighborhood_size, num_points - 1)
        neighbor_distances = []
        for start in range(0, num_points, 1024):
            distances = torch.cdist(
                coordinates[start : start + 1024].float(), coordinates.float()
            )
            neighbor_distances.append(
                distances.topk(k + 1, dim=1, largest=False).values[:, 1:]
            )
        neighbor_distances = torch.cat(neighbor_distances, dim=0)
        density = (neighbor_distances.mean(dim=1, keepdim=True) + 1e-6).reciprocal()
        return (density - density.min()) / (density.max() - density.min() + 1e-6)

    def calibrated_similarity(self, query_features, prototypes, calibration):
        similarity = F.cosine_similarity(
            query_features[:, None, :], prototypes[None, :, :], dim=-1
        )
        return similarity * calibration

    def forward(self, prototypes, query_features, query_coordinates, density):
        calibration = self.calibration_floor + (
            1.0 - self.calibration_floor
        ) * self.density_mlp(density)
        scores = self.calibrated_similarity(query_features, prototypes, calibration)
        scores = scores.reshape(
            query_features.shape[0], self.num_ways, self.prototypes_per_class
        )
        confidence = scores.max(dim=2).values.sigmoid().max(dim=1).values
        threshold = torch.quantile(confidence.detach(), self.background_quantile)
        background_mask = confidence <= threshold
        background_features = query_features[background_mask]
        background_coordinates = query_coordinates[background_mask]
        background_density = density[background_mask].to(background_features.dtype)
        background_confidence = confidence[background_mask]
        reliability = torch.softmax(-background_confidence, dim=0)
        feature_offset = background_features - background_features.mean(dim=0, keepdim=True)
        coordinate_offset = background_coordinates - background_coordinates.mean(
            dim=0, keepdim=True
        )
        offsets = torch.cat(
            [feature_offset, coordinate_offset.to(background_features.dtype), background_density],
            dim=1,
        )
        background_tokens = self.background_norm(
            background_features + self.geometry_mlp(offsets)
        )
        background_tokens = background_tokens * reliability[:, None]
        negative_context, _ = self.negative_attention(
            self.negative_queries[None, :, :],
            background_tokens[None, :, :],
            background_tokens[None, :, :],
            need_weights=False,
        )
        return negative_context, background_features, reliability, calibration[background_mask]


class DiscriminativePrototypePurification(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.injection_attention = nn.MultiheadAttention(
            feature_dim, num_heads=8, batch_first=True
        )
        self.contamination_attention = nn.MultiheadAttention(
            feature_dim, num_heads=8, batch_first=True
        )
        self.contamination_ffn = nn.Sequential(
            nn.Linear(feature_dim, 4 * feature_dim),
            nn.ReLU(),
            nn.Linear(4 * feature_dim, feature_dim),
        )
        self.purification_gate = nn.Sequential(
            nn.Linear(2 * feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        prototypes,
        negative_context,
        query_features,
        background_features,
        reliability,
        background_calibration,
    ):
        injected, _ = self.injection_attention(
            prototypes[None, :, :],
            negative_context,
            negative_context,
            need_weights=False,
        )
        conditioned = F.normalize(prototypes + injected.squeeze(0), dim=-1)
        residual = conditioned - prototypes
        before = F.cosine_similarity(
            background_features[:, None, :], prototypes[None, :, :], dim=-1
        )
        after = F.cosine_similarity(
            background_features[:, None, :], conditioned[None, :, :], dim=-1
        )
        response_increase = (
            torch.sigmoid(after * background_calibration)
            - torch.sigmoid(before * background_calibration)
        ).clamp_min(0)
        sensitivity = (response_increase * reliability[:, None]).sum(dim=0)
        weighted_residual = sensitivity[:, None] * residual
        contamination, _ = self.contamination_attention(
            weighted_residual[None, :, :],
            query_features[None, :, :],
            query_features[None, :, :],
            need_weights=False,
        )
        contamination = contamination.squeeze(0)
        gate = self.purification_gate(
            torch.cat([conditioned, contamination], dim=-1)
        )
        return F.normalize(
            conditioned - gate * self.contamination_ffn(contamination), dim=-1
        )


class RecurrentPrototypePurification(nn.Module):
    def __init__(
        self, feature_dim, num_ways, prototypes_per_class, calibration_floor, num_iterations=3
    ):
        super().__init__()
        self.num_iterations = num_iterations
        self.dabe = DensityAwareBackgroundEstimation(
            feature_dim, num_ways, prototypes_per_class, calibration_floor
        )
        self.dpp = DiscriminativePrototypePurification(feature_dim)

    def forward(self, prototypes, query_features, query_coordinates):
        if prototypes.shape[0] == 0 or query_features.shape[0] == 0:
            return prototypes
        density = self.dabe.estimate_density(query_coordinates)
        for _ in range(self.num_iterations):
            (
                negative_context,
                background_features,
                reliability,
                background_calibration,
            ) = self.dabe(prototypes, query_features, query_coordinates, density)
            prototypes = self.dpp(
                prototypes,
                negative_context,
                query_features,
                background_features,
                reliability,
                background_calibration,
            )
        return prototypes

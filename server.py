from dataclasses import dataclass

import torch


@dataclass
class EvidencePacket:
    """Compressed fused concentrations and conflict on shared training rows."""

    indices: torch.Tensor
    centered_alpha: torch.Tensor
    mean_alpha: torch.Tensor
    conflict: torch.Tensor
    mean_conflict: torch.Tensor

    def reconstruct_alpha(self, n_samples, mean_only=False):
        alpha = self.mean_alpha.expand(n_samples, -1)
        if mean_only:
            return alpha
        return alpha.clone().index_add_(0, self.indices, self.centered_alpha)

    def conflict_at(self, n_samples, indices):
        conflict = self.mean_conflict.expand(n_samples, -1).clone()
        conflict.index_copy_(0, self.indices, self.conflict)
        return conflict.index_select(0, indices)


class AdaptiveEvidenceFusion:
    """Fuse Dirichlet concentrations using uncertainty and historical conflict."""

    def __init__(self, classes, eta=1.0):
        self.classes = classes
        self.eta = float(eta)

    def aef(self, alpha_list, conflict_prior=None):
        alpha = torch.stack(alpha_list).clamp(1.0 + 1e-6, 1e6)
        strength = alpha.sum(dim=2, keepdim=True)
        belief = (alpha - 1.0) / (strength + 1e-8)
        uncertainty = self.classes / (strength + 1e-8)

        reliability = (1.0 - uncertainty).clamp_min(0.0)
        weights = reliability / (reliability.sum(dim=0, keepdim=True) + 1e-8)

        uniform_belief = belief.mean(dim=0)
        conflict = (1.0 - uniform_belief.square().sum(dim=1, keepdim=True)).clamp(0.0, 1.0 - 1e-6)
        weighted_belief = (weights * belief).sum(dim=0)
        weighted_conflict = (1.0 - weighted_belief.square().sum(dim=1, keepdim=True)).clamp(0.0, 1.0 - 1e-6)

        scale = 1.0 - conflict
        if conflict_prior is not None:
            scale = scale / (1.0 + self.eta * conflict_prior + 1e-8)
        fused = (scale * (weights * alpha).sum(dim=0)).clamp(1.0 + 1e-6, 1e6)
        return fused, weighted_conflict


@torch.no_grad()
def build_evidence_packet(alpha_list, fusion, previous, compress_dim, uncertainty_sampling, seed, round_idx):
    n_samples = alpha_list[0].size(0)
    sample_size = min(compress_dim, n_samples)
    device = alpha_list[0].device
    generator = torch.Generator().manual_seed(seed + n_samples * 1009 + round_idx * 9176)

    if uncertainty_sampling:
        mean_uncertainty = torch.stack([fusion.classes / alpha.sum(dim=1) for alpha in alpha_list]).mean(dim=0)
        indices = torch.multinomial(mean_uncertainty.cpu(), sample_size, replacement=False, generator=generator)
    else:
        indices = torch.randperm(n_samples, generator=generator)[:sample_size]
    indices = indices.to(device)

    # Center and sample the evidence for the uplink, then reconstruct the sampled
    # rows on the server using the view's mean.
    sampled_alphas = []
    for alpha in alpha_list:
        evidence = alpha - 1.0
        mean_evidence = evidence.mean(dim=0)
        centered = evidence.index_select(0, indices) - mean_evidence
        sampled_alphas.append((centered + mean_evidence).clamp_min(0.0) + 1.0)

    prior = None if previous is None else previous.conflict_at(n_samples, indices)
    fused, conflict = fusion.aef(sampled_alphas, prior)
    mean_alpha = fused.mean(dim=0)
    return EvidencePacket(indices, fused - mean_alpha, mean_alpha, conflict, conflict.mean(dim=0))


@torch.no_grad()
def compute_pairwise_conflict_matrix(alpha_list, classnum):
    alpha = torch.stack(alpha_list).clamp(1.0 + 1e-6, 1e6)
    strength = alpha.sum(dim=2, keepdim=True)
    belief = (alpha - 1.0) / (strength + 1e-8)
    reliability = (1.0 - classnum / (strength + 1e-8)).clamp_min(0.0)
    num_views = alpha.size(0)
    matrix = alpha.new_zeros((num_views, num_views))

    for i in range(num_views):
        for j in range(i + 1, num_views):
            w_i = reliability[i] / (reliability[i] + reliability[j] + 1e-8)
            belief_ij = w_i * belief[i] + (1.0 - w_i) * belief[j]
            conflict = (1.0 - belief_ij.square().sum(dim=1)).clamp(0.0, 1.0 - 1e-6)
            matrix[i, j] = matrix[j, i] = conflict.mean()
    return matrix.cpu().numpy()

"""Shared latent observation correction, distinct from per-axis feature recovery.

No covariance propagation or Kalman-optimality claim.  The diagonal observation
operator permits a bounded normalized innovation update in a learned common space.
"""

import math
import torch
from torch import nn
import torch.nn.functional as F
from normalized_evidence_ssm import EvidenceSSM

VARIANTS = (
    "mean",
    "static_quality",
    "shared_static",
    "shared_fixed_gain",
    "shared_dynamic",
)


def innovation_update(prior, z, observation_diagonal, weights, gain):
    """h <- hbar + beta sum(w C^T(z-C hbar))/sum(w C^T C).

    For fixed nonnegative weights and diagonal C this is a convex blend of prior
    and the weighted least-squares estimate; no observation implies no correction.
    """
    c = observation_diagonal[None]
    residual = z - c * prior[:, None]
    denominator = (weights[..., None] * c.square()).sum(1)
    correction = (weights[..., None] * c * residual).sum(1) / denominator.clamp_min(
        1e-8
    )
    return prior + gain * correction, residual, correction


class SharedObservationSSM(EvidenceSSM):
    def __init__(self, axes, classes, head, variant="shared_dynamic", dim=32):
        super().__init__(axes, classes, head, "mean")
        assert variant in VARIANTS[2:]
        self.variant = variant
        self.dim = dim
        del self.quality, self.axis_quality, self.decay_logit
        self.observation_encoder = nn.Parameter(
            torch.randn(axes, 64, dim) / math.sqrt(64)
        )
        self.observation_offset = nn.Parameter(torch.zeros(axes, dim))
        self.observation_diagonal_logit = nn.Parameter(torch.zeros(axes, dim))
        self.transition_logit = nn.Parameter(torch.full((dim,), 2.0))
        # Current coverage, entropy, confidence, disagreement, and residual size.
        # No clock/age feature: the static ablation is permutation invariant in time.
        self.gain_net = nn.Sequential(nn.Linear(6, 24), nn.GELU(), nn.Linear(24, 2))
        nn.init.zeros_(self.gain_net[-1].weight)
        nn.init.zeros_(self.gain_net[-1].bias)
        self.shared_head = nn.Linear(dim, classes)
        nn.init.zeros_(self.shared_head.weight)
        nn.init.zeros_(self.shared_head.bias)

    def forward(self, q, observed, coverage, diagnostics=False):
        b, t, a, d = q.shape
        safe = torch.where(observed[..., None] > 0, q, torch.zeros_like(q))
        v = (
            safe
            + torch.einsum(
                "btad,afd->btaf", F.layer_norm(safe, (64,)), self.observation_weight
            )
            + self.observation_bias[None, None]
        )
        v = torch.where(observed[..., None] > 0, v, torch.zeros_like(v))
        mass = observed.sum(1)
        axis_state = (v * observed[..., None]).sum(1) / mass[..., None].clamp_min(1e-12)
        p_axis = self.classify_axes(axis_state).softmax(-1)
        present = (mass > 0).to(q.dtype)
        base = (p_axis * present[..., None]).sum(1) / present.sum(
            -1, keepdim=True
        ).clamp_min(1)
        z = (
            torch.einsum(
                "btad,adr->btar", F.layer_norm(v, (64,)), self.observation_encoder
            )
            + self.observation_offset[None, None]
        )
        z = torch.where(observed[..., None] > 0, z, torch.zeros_like(z))
        local = (
            torch.einsum("btad,acd->btac", F.relu(v), self.class_weight)
            + self.class_bias[None, None]
        )
        p = local.softmax(-1)
        consensus = (p * observed[..., None]).sum(2) / observed.sum(
            2, keepdim=True
        ).clamp_min(1e-12)
        entropy = -(p * p.clamp_min(1e-8).log()).sum(-1) / math.log(self.classes)
        disagreement = (p - consensus[:, :, None]).square().sum(-1)
        features = torch.stack(
            (observed, coverage, entropy, p.amax(-1), disagreement), -1
        )
        c = 0.5 + torch.sigmoid(self.observation_diagonal_logit)
        transition = 0.8 + 0.199 * torch.sigmoid(self.transition_logit)
        h = q.new_zeros(b, self.dim)
        pooled = torch.zeros_like(h)
        support = q.new_zeros(b, 1)
        states = []
        gain_values = []
        correction_values = []
        for k in range(t):
            prior = (
                torch.zeros_like(h)
                if self.variant == "shared_static"
                else h * transition
            )
            residual = z[:, k] - c[None] * prior[:, None]
            residual_size = torch.log1p(residual.square().mean(-1)).clamp_max(8)
            if self.variant == "shared_fixed_gain":
                weights = observed[:, k]
                gain = q.new_full((b, 1), 0.5)
            else:
                raw = self.gain_net(
                    torch.cat((features[:, k], residual_size[..., None]), -1)
                )
                weights = observed[:, k] * raw[..., 0].clamp(-2, 2).exp()
                gain = 0.05 + 0.9 * torch.sigmoid(
                    (raw[..., 1] * observed[:, k]).sum(-1, keepdim=True)
                    / observed[:, k].sum(-1, keepdim=True).clamp_min(1e-12)
                )
            h, residual, correction = innovation_update(
                prior, z[:, k], c, weights, gain
            )
            step_support = observed[:, k].mean(-1, keepdim=True)
            pooled = pooled + step_support * h
            support = support + step_support
            if diagnostics:
                states.append(h)
                gain_values.append(gain)
                correction_values.append(correction.norm(dim=-1))
        representation = pooled / support.clamp_min(1e-12)
        correction_logits = self.shared_head(F.layer_norm(representation, (self.dim,)))
        probability = (base.clamp_min(1e-8).log() + correction_logits).softmax(-1)
        probability = torch.where(
            present.sum(-1, keepdim=True) > 0,
            probability,
            torch.full_like(probability, 1 / self.classes),
        )
        if diagnostics:
            return probability, {
                "correction_logits": correction_logits,
                "base_probability": base,
                "state_sequence": torch.stack(states, 1),
                "gain_sequence": torch.stack(gain_values, 1),
                "correction_norm": torch.stack(correction_values, 1),
                "residual_logit_norm": correction_logits.norm(dim=-1),
                "transition": transition,
                "observation_diagonal": c,
            }
        return probability


def build_model(axes, classes, head, variant):
    return (
        EvidenceSSM(axes, classes, head, variant)
        if variant in VARIANTS[:2]
        else SharedObservationSSM(axes, classes, head, variant)
    )

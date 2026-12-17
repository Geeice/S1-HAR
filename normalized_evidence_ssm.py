"""Discriminative evidence and support-mass SSM; no missing-feature imputation."""

import math
import torch
from torch import nn
import torch.nn.functional as F

VARIANTS = ("mean", "static_quality", "unnormalized_ssm", "normalized_ssm")


def final_states(evidence, write, log_decay):
    """Exact parallel evaluation of S_t=L_t S_(t-1)+w_t v_t, N_t=L_t N_(t-1)+w_t."""
    tail = torch.flip(torch.cumsum(torch.flip(log_decay, [1]), dim=1), [1]) - log_decay
    effective = write * torch.exp(tail)
    return (effective * evidence).sum(1), effective.sum(1)


class EvidenceSSM(nn.Module):
    def __init__(self, axes, classes, head, variant="normalized_ssm"):
        super().__init__()
        self.axes = axes
        self.classes = classes
        self.variant = variant
        self.observation_weight = nn.Parameter(torch.zeros(axes, 64, 64))
        self.observation_bias = nn.Parameter(torch.zeros(axes, 64))
        self.class_weight = nn.Parameter(head["weight"].clone())
        self.class_bias = nn.Parameter(head["bias"].clone())
        self.quality = nn.Sequential(nn.Linear(7, 24), nn.GELU(), nn.Linear(24, 2))
        nn.init.zeros_(self.quality[-1].weight)
        nn.init.zeros_(self.quality[-1].bias)
        self.axis_quality = nn.Parameter(torch.zeros(axes))
        self.decay_logit = nn.Parameter(torch.full((axes, 64), -6.0))

    def classify_axes(self, h):
        return (
            torch.einsum("bad,acd->bac", F.relu(h), self.class_weight) + self.class_bias
        )

    def forward(self, q, observed, coverage, diagnostics=False):
        # q: [B,T,A,64]; observed is the fraction of newly observed native samples.
        b, t, a, d = q.shape
        safe = torch.where(observed[..., None] > 0, q, torch.zeros_like(q))
        adapted = (
            safe
            + torch.einsum(
                "btad,afd->btaf", F.layer_norm(safe, (64,)), self.observation_weight
            )
            + self.observation_bias[None, None]
        )
        v = torch.where(observed[..., None] > 0, adapted, torch.zeros_like(adapted))
        if self.variant == "mean":
            write = observed[..., None]
            s = (write * v).sum(1)
            mass = write.sum(1)
            state = s / mass.clamp_min(1e-12)
            axis_weight = (mass[..., 0] > 0).to(q.dtype)
        else:
            local_logits = (
                torch.einsum("btad,acd->btac", F.relu(v), self.class_weight)
                + self.class_bias[None, None]
            )
            local_p = local_logits.softmax(-1)
            consensus = (local_p * observed[..., None]).sum(2) / observed.sum(
                2, keepdim=True
            ).clamp_min(1e-12)
            entropy = -(local_p * local_p.clamp_min(1e-8).log()).sum(-1) / math.log(
                self.classes
            )
            disagreement = (local_p - consensus[:, :, None]).square().sum(-1)
            clock = torch.arange(t, device=q.device)[None, :, None].expand(b, -1, a)
            last = (
                torch.where(observed > 0, clock, torch.full_like(clock, -1))
                .cummax(1)
                .values
            )
            age = (clock - last).to(q.dtype) / t
            support = observed.cumsum(1) / (clock.to(q.dtype) + 1)
            features = torch.stack(
                (
                    observed,
                    coverage,
                    entropy,
                    local_p.amax(-1),
                    disagreement,
                    age,
                    support,
                ),
                -1,
            )
            reliability = self.quality(features)
            log_quality = (reliability[..., 0] + self.axis_quality[None, None]).clamp(
                -2, 2
            )
            write = (observed * log_quality.exp())[..., None]
            if self.variant == "static_quality":
                s = (write * v).sum(1)
                mass = write.sum(1)
            else:
                # Same positive forgetting multiplies content and support mass.
                log_decay = -0.2 * torch.sigmoid(
                    self.decay_logit[None, None] + reliability[..., 1, None]
                )
                s, mass = final_states(v, write, log_decay)
            state = (
                s / t
                if self.variant == "unnormalized_ssm"
                else s / mass.clamp_min(1e-12)
            )
            axis_weight = mass.mean(-1)
        p_axis = self.classify_axes(state).softmax(-1)
        total = axis_weight.sum(-1, keepdim=True)
        probability = (p_axis * axis_weight[..., None]).sum(1) / total.clamp_min(1e-12)
        probability = torch.where(
            total > 0, probability, torch.full_like(probability, 1 / self.classes)
        )
        if diagnostics:
            return probability, {
                "support_mass": mass,
                "state": state,
                "axis_weight": axis_weight,
            }
        return probability

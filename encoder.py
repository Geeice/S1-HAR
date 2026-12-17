import math, itertools
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np


class PackedAxes(nn.Module):
    def __init__(self, axes, classes):
        super().__init__()
        self.axes, self.classes = axes, classes
        self.conv1 = nn.Conv1d(axes, axes * 64, 7, padding=3, groups=axes)
        self.bn1 = nn.BatchNorm1d(axes * 64)
        self.conv2 = nn.Conv1d(axes * 64, axes * 128, 5, padding=2, groups=axes)
        self.bn2 = nn.BatchNorm1d(axes * 128)
        self.conv3 = nn.Conv1d(axes * 128, axes * 256, 3, padding=1, groups=axes)
        self.bn3 = nn.BatchNorm1d(axes * 256)
        self.fc = nn.Conv1d(axes * 256, axes * 128, 1, groups=axes)
        self.head1 = nn.Conv1d(axes * 128, axes * 64, 1, groups=axes)
        self.head2 = nn.Conv1d(axes * 64, axes * classes, 1, groups=axes)
        self.dropout = nn.Dropout(0.3)

    @torch.no_grad()
    def copy_references(self, models):
        assert len(models) == self.axes
        for name, path in [
            ("conv1", "encoder.conv1.0"),
            ("bn1", "encoder.conv1.1"),
            ("conv2", "encoder.conv2.0"),
            ("bn2", "encoder.conv2.1"),
            ("conv3", "encoder.conv3.0"),
            ("bn3", "encoder.conv3.1"),
            ("fc", "encoder.fc"),
            ("head1", "classifier.0"),
            ("head2", "classifier.3"),
        ]:
            dst = getattr(self, name)
            for field, value in dst.state_dict().items():
                source = [m.get_submodule(path).state_dict()[field] for m in models]
                combined = source[0] if value.ndim == 0 else torch.cat(source, 0)
                if value.ndim == 3 and combined.ndim == 2:
                    combined = combined.unsqueeze(-1)
                value.copy_(combined)

    def forward(self, x):
        # [B,axis,L] -> [B,axis,class]
        x = F.max_pool1d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool1d(F.relu(self.bn2(self.conv2(x))), 2)
        x = F.adaptive_avg_pool1d(F.relu(self.bn3(self.conv3(x))), 1)
        x = self.fc(x)
        x = self.head2(self.dropout(F.relu(self.head1(x))))
        return x.squeeze(-1).reshape(len(x), self.axes, self.classes)


def confidence_fusion(logits):
    """Exactly upstream weighted_conf_probs, normalized along classes."""
    p = logits.softmax(-1)
    weighted = (p * p.amax(-1, keepdim=True)).sum(1)
    return weighted / weighted.sum(-1, keepdim=True)


def raw_axes(raw):
    # Existing input layout: [B,sensor,time,physical_channel].
    return raw.permute(0, 1, 3, 2).reshape(len(raw), -1, raw.shape[2])


def fit_stats(pairs, subjects):
    shape = (pairs[0][0].shape[1], pairs[0][0].shape[3])
    total = np.zeros(shape)
    square = np.zeros(shape)
    counts = np.zeros(shape)
    for x, _ in pairs:
        finite = np.isfinite(x)
        safe = np.where(finite, x, 0).astype(np.float64)
        total += safe.sum((0, 2))
        square += (safe * safe).sum((0, 2))
        counts += finite.sum((0, 2))
    assert (counts > 0).all()
    mean = total / counts
    std = np.sqrt(np.maximum(square / counts - mean * mean, 0)).clip(1e-5)
    return {
        "mean": mean.astype(np.float32).tolist(),
        "std": std.astype(np.float32).tolist(),
        "finite_counts": counts.tolist(),
        "train_subjects": subjects,
        "policy": "Finite values from training windows only; overlap-weighted moments; no imputation or report data in fit.",
    }


def normalize(x, stats):
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    out = np.array(x, dtype=np.float32, copy=True)
    last = np.broadcast_to(mean, (len(x),) + mean.shape).copy()
    for t in range(x.shape[2]):
        last = np.where(np.isfinite(out[:, :, t]), out[:, :, t], last)
        out[:, :, t] = last
    out = (out - mean[None, :, None, :]) / std[None, :, None, :]
    assert np.isfinite(out).all()
    return out


def geometry(length, cuts):
    steps = length // 4
    clock = torch.arange(steps)
    lo = (4 * clock - 11).clamp_min(0)
    hi = (4 * clock + 15).clamp_max(length)
    fractions = []
    coverage = []
    slots = []
    positions = []
    offset = 0
    for cut in cuts:
        m = ((cut - 4 * clock).clamp(0, 4) / 4).float()
        cov = (
            (torch.minimum(hi, torch.full_like(hi, cut)) - lo).clamp_min(0) / (hi - lo)
        ).float()
        pos = torch.nonzero((m > 0) & (hi > cut)).flatten()
        slot = torch.full((steps,), -1, dtype=torch.long)
        slot[pos] = torch.arange(offset, offset + len(pos))
        offset += len(pos)
        fractions.append(m)
        coverage.append(cov)
        slots.append(slot)
        positions.append(pos)
    return {
        "fraction": torch.stack(fractions),
        "coverage": torch.stack(coverage),
        "slot": torch.stack(slots),
        "positions": positions,
    }


class Experts(nn.Module):
    def __init__(self, n, ch, classes, weights):
        super().__init__()
        self.axes = n * ch
        self.classes = classes
        self.base = PackedAxes(self.axes, classes)
        self.base.load_state_dict(weights)
        wf = weights["fc.weight"].reshape(self.axes, 128, 256)
        bf = weights["fc.bias"].reshape(self.axes, 128)
        wh = weights["head1.weight"].reshape(self.axes, 64, 128)
        bh = weights["head1.bias"].reshape(self.axes, 64)
        self.register_buffer(
            "combined_weight", torch.bmm(wh, wf).reshape(self.axes * 64, 256, 1)
        )
        self.register_buffer(
            "combined_bias", (torch.bmm(wh, bf[..., None]).squeeze(-1) + bh).reshape(-1)
        )
        self.requires_grad_(False)
        self.eval()

    def forward(self, raw):
        m = self.base
        x = raw_axes(raw)
        x = F.max_pool1d(F.relu(m.bn1(m.conv1(x))), 2)
        x = F.max_pool1d(F.relu(m.bn2(m.conv2(x))), 2)
        x = F.relu(m.bn3(m.conv3(x)))
        q = F.conv1d(x, self.combined_weight, self.combined_bias, groups=self.axes)
        return q.reshape(len(x), self.axes, 64, -1).permute(0, 3, 1, 2).contiguous()

    def head(self):
        return {
            "weight": self.base.head2.weight.detach()
            .reshape(self.axes, self.classes, 64)
            .cpu(),
            "bias": self.base.head2.bias.detach()
            .reshape(self.axes, self.classes)
            .cpu(),
        }


def select_ids(y, per_class, maximum):
    ids = np.concatenate(
        [
            np.flatnonzero(y == k)[
                np.linspace(
                    0,
                    len(np.flatnonzero(y == k)) - 1,
                    min(per_class, len(np.flatnonzero(y == k))),
                    dtype=int,
                )
            ]
            for k in np.unique(y)
        ]
    )
    if len(ids) > maximum:
        ids = ids[np.linspace(0, len(ids) - 1, maximum, dtype=int)]
    return np.sort(ids)

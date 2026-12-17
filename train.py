"""Portable S1 training and device-set evaluation from prepared UCI windows."""

import argparse
from pathlib import Path
from itertools import combinations
import copy
import numpy as np
import torch
from torch.nn import functional as F
from encoder import PackedAxes, Experts, raw_axes, fit_stats, normalize, select_ids
from shared_observation_ssm import SharedObservationSSM
from normalized_evidence_ssm import EvidenceSSM

CONFIG = {
    "dsads": (5, 6, 19, 20, 1e-4, 1e-4, 48, 1.0),
    "pamap2": (3, 6, 12, 20, 1e-3, 1e-4, 24, 0.5),
    "realdisp": (9, 9, 33, 40, 3e-4, 1e-3, 48, 0.25),
}


def panel(n, length, full=False):
    cases = []
    for cut in [0, length // 10, length // 4, length // 2]:
        for count in sorted({1, 2, n // 2 + 1}):
            targets = list(combinations(range(n), count))
            if count > 2 and not full:
                targets = sorted(
                    {
                        tuple(sorted((start + i) % n for i in range(count)))
                        for start in range(n)
                    }
                )
            for group in targets:
                onset = np.full(n, length)
                onset[list(group)] = cut
                cases.append(onset)
    return np.array(cases)


def masked(x, onsets):
    b, n, length, ch = x.shape
    cuts = torch.as_tensor(onsets, device=x.device).expand(b, n)
    raw = x.masked_fill(
        torch.arange(length, device=x.device)[None, None, :, None]
        >= cuts[:, :, None, None],
        0,
    )
    start = 4 * torch.arange(length // 4, device=x.device)[None, :, None]
    valid = (cuts[:, None] - start).clamp(0, 4) / 4
    lo = (start - 11).clamp_min(0)
    hi = (start + 15).clamp_max(length)
    coverage = (torch.minimum(cuts[:, None], hi) - lo).clamp_min(0) / (hi - lo)
    return raw, valid.repeat_interleave(ch, 2), coverage.repeat_interleave(ch, 2)


def sample(rng, cases, size, length, heavy):
    groups = (cases < length).sum(1)
    levels = np.unique(groups)
    prob = (
        [0.3, 0.7]
        if len(levels) == 2
        else ([0.2, 0.2, 0.6] if heavy else [0.3, 0.35, 0.35])
    )
    choices = rng.choice(levels, size, p=prob)
    indices = {level: np.flatnonzero(groups == level) for level in levels}
    return cases[[rng.choice(indices[level]) for level in choices]]


def train(args):
    n, ch, k, length, lr, wd, epochs, clean_weight = CONFIG[args.dataset]
    tests = (
        [[0, 1, 2], [3, 4, 5], [6, 7], [8, 9]]
        if n == 9
        else [[0, 1], [2, 3], [4, 5], [6, 7]]
    )
    test = tests[args.fold - 1]
    valid = tests[args.fold % 4][0]
    subjects = [i for fold in tests for i in fold if i not in test + [valid]]
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(i):
        if args.smoke:
            return (
                rng.normal(size=(8, n, length, ch)).astype("float32"),
                np.arange(8) % k,
            )
        with np.load(Path("data") / args.dataset / f"sub{i}.npz") as z:
            return z["x"], z["y"]

    pairs = [load(i) for i in subjects]
    stats = fit_stats(pairs, subjects)

    def tensors(pair):
        return torch.from_numpy(normalize(pair[0], stats)), torch.tensor(
            pair[1], dtype=torch.long
        )

    x, y = tensors(tuple(np.concatenate(items) for items in zip(*pairs)))
    del pairs
    vx, vy = tensors(load(valid))
    ids = select_ids(vy.numpy(), 8, 288)
    cases = panel(n, length)
    backbone = PackedAxes(n * ch, k).to(device)
    pre_epochs = 1 if args.smoke else 60
    optimizer = torch.optim.AdamW(backbone.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, pre_epochs, eta_min=1e-6
    )
    for _ in range(pre_epochs):
        for batch in torch.as_tensor(rng.permutation(len(y))).split(64):
            onsets = sample(rng, cases, len(batch), length, False)
            onsets[rng.random(len(batch)) < 0.5] = length
            raw, _, _ = masked(x[batch].to(device), onsets)
            logits = backbone(raw_axes(raw))
            target = y[batch].to(device)[:, None].expand(-1, n * ch)
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten()) * n * ch
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    enc = Experts(n, ch, k, backbone.state_dict()).to(device).eval()
    torch.manual_seed(args.seed + 202)
    model_cls = EvidenceSSM if args.variant == "base" else SharedObservationSSM
    model = model_cls(
        n * ch, k, enc.head(), "mean" if args.variant == "base" else "shared_dynamic"
    ).to(device)

    def predict(inputs, onsets):
        raw, m, cov = masked(inputs, onsets)
        features = enc(raw)
        if args.variant == "shared":
            _, details = model(features, m, cov, diagnostics=True)
            return details["correction_logits"].softmax(-1)
        return model(features, m, cov)

    @torch.no_grad()
    def evaluate(inputs, labels, rows):
        model.eval()
        scores = {}
        for onset in rows:
            pred = torch.cat(
                [
                    predict(b.to(device), onset[None]).argmax(1).cpu()
                    for b in inputs.split(128)
                ]
            )
            cm = (
                torch.bincount(labels * k + pred, minlength=k * k)
                .reshape(k, k)
                .double()
            )
            f1 = (2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)).mean().item()
            scores.setdefault(int((onset < length).sum()), []).append(100 * f1)
        return {level: float(np.mean(values)) for level, values in scores.items()}

    if args.smoke:
        epochs = 1
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.05 * lr
    )
    counts = torch.bincount(y, minlength=k).float().clamp_min(1).rsqrt()
    weights = (counts / counts.mean()).clamp(0.5, 2).to(device)
    best = -1
    rng = np.random.default_rng(args.seed + 202 + 991)
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.as_tensor(rng.permutation(len(y))).split(128):
            inputs = x[batch].to(device)
            labels = y[batch].to(device)
            cuts = sample(rng, cases, len(batch), length, n == 9)

            def loss_for(onsets):
                return F.nll_loss(
                    predict(inputs, onsets).clamp_min(1e-8).log(),
                    labels,
                    weight=weights,
                )

            loss = loss_for(cuts) + clean_weight * loss_for(np.full_like(cuts, length))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        schedule.step()
        if epoch in (1, epochs) or epoch % 4 == 0:
            scores = evaluate(vx[ids], vy[ids], cases[[0, -1]] if args.smoke else cases)
            score = 0.3 * scores[1] + 0.7 * scores[max(scores)]
            if score > best:
                best = score
                state = copy.deepcopy(model.state_dict())
                selected_epoch = epoch
    model.load_state_dict(state)
    rows = panel(n, length, args.full)
    if args.smoke:
        rows = rows[[0, -1]]
    rows = np.vstack([np.full(n, length), rows])
    for i in test:
        print(
            "subject",
            i,
            "selected epoch",
            selected_epoch,
            "macro-F1 by failed device count",
            evaluate(*tensors(load(i)), rows),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=CONFIG)
    p.add_argument("--fold", type=int, choices=range(1, 5), default=1)
    p.add_argument("--seed", type=int, default=20261015)
    p.add_argument("--variant", choices=["s1", "base", "shared"], default="s1")
    p.add_argument("--full", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    train(args)

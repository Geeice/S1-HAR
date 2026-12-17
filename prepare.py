"""Prepare the three UCI datasets. Paths refer to the extracted data or original ZIP."""

from pathlib import Path
import argparse
import zipfile
import numpy as np

PAM_LABELS = (1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24)
REAL_SUBJECTS = (1, 2, 5, 8, 9, 10, 11, 13, 14, 16)


def fixed_windows(sequence, label):
    for start in range(0, len(sequence) - 19, 10):
        yield sequence[start : start + 20].transpose(1, 0, 2), label


def dsads(root, subject):
    for label in range(19):
        for segment in range(1, 61):
            path = root / f"a{label+1:02d}" / f"p{subject+1}" / f"s{segment:02d}.txt"
            signal = np.loadtxt(path, delimiter=",", dtype=np.float32).reshape(
                125, 5, 9
            )
            yield from fixed_windows(signal[:, :, :6], label)


def pamap2(path, subject):
    cols = (1, 21, 22, 23, 27, 28, 29, 4, 5, 6, 10, 11, 12, 38, 39, 40, 44, 45, 46)
    with zipfile.ZipFile(path) as z, z.open(
        f"PAMAP2_Dataset/Protocol/subject{101+subject}.dat"
    ) as f:
        data = np.loadtxt(f, dtype=np.float32, usecols=cols)
    labels = data[:, 0].astype(int)
    edges = np.r_[0, np.flatnonzero(np.diff(labels) != 0) + 1, len(labels)]
    for lo, hi in zip(edges, edges[1:]):
        if labels[lo] in PAM_LABELS:
            yield from fixed_windows(
                data[lo:hi:4, 1:].reshape(-1, 3, 6), PAM_LABELS.index(labels[lo])
            )


def realdisp(path, subject):
    cols = tuple(2 + 13 * n + c for n in range(9) for c in range(9)) + (119,)
    with zipfile.ZipFile(path) as z, z.open(
        f"subject{REAL_SUBJECTS[subject]}_ideal.log"
    ) as f:
        data = np.loadtxt(f, dtype=np.float32, usecols=cols)
    for i in range(0, len(data) - 39, 20):
        window = data[i : i + 40]
        label = np.bincount(window[:, -1].astype(int)).argmax()
        if label:
            yield window[:, :-1].reshape(40, 9, 9).transpose(1, 0, 2), label - 1


if __name__ == "__main__":
    loaders = {"dsads": dsads, "pamap2": pamap2, "realdisp": realdisp}
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=loaders)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    out = Path("data") / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    for subject in range(10 if args.dataset == "realdisp" else 8):
        x, y = zip(*loaders[args.dataset](args.path, subject))
        np.savez_compressed(
            out / f"sub{subject}.npz", x=np.stack(x), y=np.array(y, dtype=np.int64)
        )
        print(subject, len(y))

# S1-HAR

**Shared Latent Discrimination and Base Probability Fusion for Wearable Human Activity Recognition under Persistent IMU Failures**

This repository provides a portable PyTorch implementation of S1, preparation code for three public datasets, and anonymized numerical results for checking the reported comparisons. No raw participant recordings are distributed.

## Quick verification

Run commands from this directory. Use Python 3.10–3.12 in a clean virtual environment. Install PyTorch for your hardware if a specific CUDA build is required.

```sh
python -m pip install -r requirements.txt
python verify.py
python render_results.py
python train.py dsads --smoke
```

The verification script requires only NumPy. It averages three seeds within each subject before comparing subjects. The columns below give macro-F1 differences in percentage points under majority failure.

| Dataset | First seed vs best external | Three seeds vs DecoupledHAR | All sets vs DecoupledHAR | Shared branch gain | Base fusion gain |
|---|---:|---:|---:|---:|---:|
| DSADS | 1.014 | 1.071 | 1.207 | 4.147 | 1.257 |
| PAMAP2 | 1.556 | 1.350 | 1.350 | 3.656 | 0.378 |
| REALDISP | 4.675 | 4.834 | 3.768 | 5.558 | -0.041 |

The smoke test uses synthetic windows, one epoch per stage and a reduced evaluation panel. Its scores are only for checking execution. The plotting script regenerates Figures 3 and 4 and Supplementary Figure S1 (file prefix Fig5) in SVG and PNG. Arial is optional.

## Inputs

Obtain the datasets from UCI and follow their terms. Unpack DSADS until the data directory contains a01 through a19. For PAMAP2 use the inner PAMAP2_Dataset.zip. For REALDISP use the ZIP containing the subject logs.

- [DSADS](https://doi.org/10.24432/C5C59F) — B. Barshan and K. Altun. Five IMUs, acceleration and angular velocity. Keep the original 125-sample segment boundaries.
- [PAMAP2](https://doi.org/10.24432/C5NW2H) — A. Reiss. Protocol subjects 101–108, twelve classes. Use chest, hand and ankle in that order. Sample every fourth point within each activity run.
- [REALDISP](https://doi.org/10.24432/C5GP6D) — O. Banos, M. Toth and O. Amft. Ten ideal-placement recordings, nine IMUs. Use the modal label and omit null-majority windows.

```sh
python prepare.py dsads /path/to/data
python prepare.py pamap2 /path/to/PAMAP2_Dataset.zip
python prepare.py realdisp /path/to/realdisp+activity+recognition+dataset.zip
```

Each command writes one local archive per subject under data/. Windows span 800 ms, stride 400 ms. Natural missing values are preserved until training-fold normalization. Subject indices in the result files are zero-based within each dataset.

## Training

```sh
python train.py dsads --fold 1 --seed 20261015
python train.py pamap2 --fold 2 --variant base
python train.py realdisp --fold 3 --variant shared --full
```

Repeat for folds 1–4 and seeds 20261015, 20261016, 20261017. The default variant is full S1. The base variant removes the shared branch. The shared variant removes the final log base probability term while retaining local quality cues. The full flag enumerates all majority-failure device sets during evaluation only. Device sets in training are cyclic for majority failure on DSADS and REALDISP. All devices in a set fail at the same onset (0, 80, 200, or 400 ms). Scores are printed per subject by failed-device count. The split, training budgets and checkpoint selection are in train.py.

The portable runner uses direct grouped CNN initialization and computes features on demand. The archived experiments initialized the packed CNN from individual axis encoders and cached frozen features. Fresh runs can differ numerically. Use the archived scores to verify published aggregates. External comparison methods are represented by their results. Their original training environments and pretrained weights are outside this release.

## Files and provenance

- encoder.py implements axis-wise CNN packing, feature extraction and training-fold standardization. The axis architecture follows [DecoupledHAR](https://github.com/Empty-Thought/DecoupledHAR) and [Tang et al.](https://doi.org/10.1109/TMC.2026.3723993).
- shared_observation_ssm.py and normalized_evidence_ssm.py implement the shared update and base path.
- results/subject_results.csv contains per-subject percentage scores by seed and panel. Use main and combinations for the matched S1 analyses. Budget rows represent additional validation-selected baseline candidates.
- results/external.json contains the final seven-system single-seed means and sample standard deviations. results/combination_diagnostics.csv contains per-set means, with zero-based device indices. results/efficiency.csv records RTX 4090 single-window profiles.
- S1_plot_data.json contains paired differences, onset summaries and row-normalized confusion matrices. Rows are averaged over subjects with examples of that class. The plotted matrices use all majority-failure sets.


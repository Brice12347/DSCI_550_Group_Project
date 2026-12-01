# Underwater Vessel Noise Challenge (Zindi): DSCI 550 Project 2

Predict `share_added_vessel`, the fraction of each 15-minute window's acoustic energy contributed by a
controlled vessel-passage addition. Leaderboard metric: 1 − RMSE.

The real South African data are unlabelled, so we build our own labels: take a real background window, add a
simulated vessel passage in **linear energy**, and record exactly how much energy was added. Models are trained
on these synthetic windows and validated with **5-fold GroupKFold, holding out whole sites**.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Data (from the competition's Data tab) should sit in the repo root: `Test.csv`, `sample_submission.csv`, and
`South_African_Real_Acoustics/` (unzipped). Results below were produced on a Mac with 18 CPU cores, CPU only.

## Reproduce everything (about 15 minutes)

Run in this order; each step reads the previous step's output in `out/`.

```bash
.venv/bin/python src/build_windows.py   # A3: cut 15-minute background windows -> out/windows.npz
.venv/bin/python src/simulate.py        # A4: simulate passages, label windows   -> out/train_sim.npz
.venv/bin/python src/realism.py         # A5: label-free realism check          -> out/realism.csv, figs/realism.png
.venv/bin/python src/train.py           # A6-A8: features, 5-fold CV, final fit -> out/cv_*.csv, models/, submissions/
.venv/bin/python src/blend.py           # equal-weight blends on OOF            -> out/blend_cv.json, submissions/sub_final_blend.csv
.venv/bin/python src/figures.py         # A9: figures + error analysis          -> figs/, out/error_breakdown.json
```

## Optional experiment: real vessel passages from VTUAD

`src/vtuad_library.py` converts 17 real passages (pilot vessel, rescue, sailing, tanker clips) from the public VTUAD
dataset (Zenodo doi:10.5281/zenodo.23037895, v1.3.2, CC BY 4.0, derived from Ocean Networks Canada hydrophone
data) into 25-band power series. Download `vtuad_wav_{pilotvessel,rescue,sailing,tanker}.zip` (about 0.8 GB total)
from that record into a folder, then:

```bash
.venv/bin/python src/vtuad_library.py /path/to/vtuad_data     # -> out/vtuad_passages.npz
export RUN=real REAL_FRAC=0.5                                  # separate out_real/, models_real/, submissions_real/
.venv/bin/python src/simulate.py && .venv/bin/python src/train.py && .venv/bin/python src/blend.py
```

`REAL_FRAC` is the share of added passages drawn from the real library; the rest use the formula passages. Setting
`RUN` keeps this experiment's outputs apart from the main run.

## Inference only (uses saved weights, no training)

```bash
.venv/bin/python src/predict.py         # -> submissions/all_models/sub_from_weights.csv (the final blend)
```

`predict.py` loads `models/*.joblib` and `models/kmeans.joblib` and applies only fixed per-window feature
transforms to `Test.csv`. It does not fit, calibrate or pseudo-label on test data.

## Submissions

`submissions/` holds the two files we upload to Zindi: `sub_mlp.csv` and `sub_final_blend.csv`. Every other model's
submission, plus the weights-reproduction check, is in `submissions/all_models/`.

## Files

| File | Purpose |
|---|---|
| `src/common.py` | band list, loaders, dB/energy helpers, background-window cutter |
| `src/build_windows.py` | step A3, writes `out/windows.npz` |
| `src/simulate.py` | passage simulator and labelled training set (parameters in dict `P`) |
| `src/realism.py` | compares synthetic and test windows on label-free statistics |
| `src/features.py` | 216 NaN-aware window features and k-means++ minute-cluster features (16) |
| `src/train.py` | CV, per-model metrics, final fit, one submission per model |
| `src/blend.py`, `src/predict.py`, `src/figures.py` | blending, inference, figures |

Seeds are fixed (`SEED = 0` in `train.py`, `default_rng` seeds in `simulate.py`). Two full runs of `train.py` give
identical CV scores and test predictions on the same machine and library versions; the only differences are about
1e-16 in the random forests (multi-threaded float sums). k-means is fit single-threaded on purpose: with several
threads its cluster centres differ slightly each run, which changed the k-means MLP's test predictions by up to 0.3.

`train.py` caches the features in `out/base_features.npz`. **Delete that file after changing `features.py` or the
simulator**, otherwise stale features are used. Run scripts as `python src/<name>.py` from the repo root.

## Cross-validation results (5-fold GroupKFold by site, synthetic labels)

| Model | 1 - RMSE |
|---|---|
| Blend: MLP + MLP with k-means | 0.9182 |
| MLP | 0.9199 |
| MLP + k-means | 0.9093 |
| Gradient boosting | 0.9012 |
| Random forest + k-means | 0.8949 |
| Random forest | 0.8928 |
| Ridge | 0.8772 |
| Mean baseline | 0.6867 |
| Rule: p25 excess share | 0.6222 |

Full metrics (RMSE, MAE, AUC, fold std, timing) are in `out/cv_results.csv` and `out/cv_folds.csv`. These scores are
on our own synthetic labels, so the Zindi public score can differ.

## Data-use declarations (Zindi rules)

- Training data: only the released `South_African_Real_Acoustics` files plus our own synthetic passages. No
  external datasets were used. Test windows are used for inference only.
- The simulator's parameters follow the project playbook. `realism.py` compares synthetic and test **summary
  statistics** (no labels, no test rows used as training data) as a diagnostic. The simulator's blank-minute
  rate is a fixed generic value (`p_blank_minute`), not read from `Test.csv`.
- CV scores are measured on our own synthetic labels, so they can be optimistic about the real leaderboard.
- The final blend was selected on the same out-of-fold predictions it is scored on, so its CV score is slightly
  optimistic.

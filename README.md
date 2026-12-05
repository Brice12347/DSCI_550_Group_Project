# Underwater Vessel Noise Challenge (Zindi): DSCI 550 Project 2

Predict `share_added_vessel`, the fraction of each 15-minute window's acoustic energy contributed by a controlled
vessel-passage addition. Leaderboard metric: 1 − RMSE.

**Final result: public leaderboard 0.7947** (constant-0.1 benchmark: 0.7539). The submitted file is
`submissions/sub_final_blend.csv`, an equal-weight blend of ridge, an MLP and an MLP with k-means features.

The real South African data are unlabelled, so we build our own labels: take a real background window, add a
**real vessel passage from the public VTUAD dataset** in **linear energy**, and record exactly how much energy was
added. Models are trained on these synthetic windows and validated with **5-fold GroupKFold, holding out whole sites**.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Data from the competition's Data tab sits in the repo root: `Test.csv`, `sample_submission.csv`, and
`South_African_Real_Acoustics/` (unzipped). Results were produced on a Mac with 18 CPU cores, CPU only.

### External data: VTUAD vessel passages (required, not in the repo)

Download from Zenodo (doi:10.5281/zenodo.23037895, v1.3.2, CC BY 4.0) into one folder, e.g. `~/Downloads/vtuad_data/`:
`metadata.csv` and `vtuad_strict_wav_vessel.zip.part01`, `.part02`, `.part03` (about 3.7 GB). Join the parts and
check them against the md5 values in the record's `record.json`:

```bash
cd ~/Downloads/vtuad_data
cat vtuad_strict_wav_vessel.zip.part01 vtuad_strict_wav_vessel.zip.part02 vtuad_strict_wav_vessel.zip.part03 > vtuad_strict_wav_vessel.zip
```

`src/vtuad_library.py` converts the clips to 25-band power series (2 s Hann periodograms, the starter notebook's
method). Labels from `metadata.csv` decide the passage kind: cargo, tanker, dredger and passenger ship are large
ships; tug, fishing, pleasure craft, sailing, rescue, pilot vessel and other are small craft. 487 clips are usable.

## Reproduce everything

Run from the repo root, in this order; each step reads the previous step's output in `out/`.

```bash
.venv/bin/python src/build_windows.py                          # cut 15-minute background windows -> out/windows.npz
.venv/bin/python src/vtuad_library.py ~/Downloads/vtuad_data   # real passages -> out/vtuad_passages.npz (about 1 min)
.venv/bin/python src/simulate.py        # add passages, label windows        -> out/train_sim.npz, out/sim_config.json
.venv/bin/python src/realism.py         # label-free comparison with test    -> out/realism.csv, figs/realism.png
.venv/bin/python src/train.py           # features, 5-fold CV, final fit     -> out/cv_*.csv, models/, submissions/
.venv/bin/python src/blend.py           # equal-weight blends from OOF       -> out/blend_cv.json, submissions/sub_final_blend.csv
.venv/bin/python src/figures.py         # figures and error analysis         -> figs/, out/error_breakdown.json
.venv/bin/python src/predict.py         # inference only, from models/       -> submissions/all_models/sub_from_weights.csv
```

The default settings are the final ones: passage SNR drawn from −15 to +6 dB, 100% real VTUAD passages. Experiments
change them with environment variables, and `RUN=<tag>` writes everything to separate `out_<tag>/`, `models_<tag>/`,
`submissions_<tag>/` and `figs_<tag>/` folders:

```bash
RUN=weak0b SNR_LO=-15 SNR_HI=6 REAL_FRAC=0.0 .venv/bin/python src/simulate.py   # formula passages instead of VTUAD
```

`predict.py` loads `models/*.joblib` and `models/kmeans.joblib` and applies only fixed per-window transforms to
`Test.csv`. It does not fit, calibrate or pseudo-label on test data, and it rebuilds `sub_final_blend.csv` exactly
(maximum difference 0.0).

## Cross-validation results (final run, 5-fold GroupKFold by site, synthetic labels)

| Model | 1 − RMSE |
|---|---|
| Blend: ridge + MLP + MLP with k-means (submitted) | 0.9488 |
| MLP + k-means | 0.9462 |
| MLP | 0.9406 |
| Gradient boosting | 0.9372 |
| Ridge | 0.9344 |
| Random forest + k-means | 0.9329 |
| Random forest | 0.9309 |
| Mean baseline | 0.8925 |
| Rule: p25 excess share | 0.5210 |

These are scored against our own synthetic labels, whose mean is 0.083, so the mean baseline is already high. They
cannot be compared with the leaderboard directly, and the sweep below shows they do not predict it. Full metrics
(RMSE, MAE, AUC, fold std, timing) are in `out/cv_results.csv` and `out/cv_folds.csv`.

## What moved the leaderboard: the simulator's passage strength

Our first models scored below the benchmark: cross-validation said 0.92, the leaderboard said 0.76 and then 0.68.
The training labels were far larger than the real test shares (label mean 0.34 against a true mean that we estimate
to be well below that), so the models predicted too high. Lowering the simulated SNR range, and using real VTUAD
passages, raised the public score. All runs, `results/sweep.csv`:

| Run | SNR range (dB) | Real-passage share | Label mean | CV MLP | CV best blend | Mean test prediction | Public score |
|---|---|---|---|---|---|---|---|
| orig_formula | −8 to 18 | 0% | 0.355 | 0.9199 | 0.9182 | 0.242 | 0.7617 |
| full100 | −8 to 18 | 100% | 0.336 | 0.8886 | 0.8946 | 0.351 | 0.6758 |
| weak0 | −12 to 10 | 0% | 0.169 | 0.9252 | 0.9325 | 0.192 | 0.7868 |
| weak100 | −12 to 10 | 100% | 0.154 | 0.9157 | 0.9230 | 0.270 | 0.7686 |
| weak0b | −15 to 6 | 0% | 0.093 | 0.9472 | 0.9495 | 0.139 | 0.7847 |
| **weak100b (final)** | **−15 to 6** | **100%** | **0.083** | **0.9406** | **0.9488** | **0.188** | **0.7947** |
| weak100c | −17 to 4 | 100% | 0.057 | 0.9532 | 0.9587 | 0.136 | not submitted |
| weak100d | −18 to 2 | 100% | 0.040 | 0.9655 | 0.9688 | 0.099 | not submitted |
| full50 | −8 to 18 | 50% | 0.349 | 0.8842 | 0.8926 | 0.342 | not submitted |

Lower average predictions scored better, and at the same prediction level the real passages beat the formula ones.
"Best blend" is the best blend found in that run. The weak100b blend is ridge + MLP + MLP with k-means. Public
scores are on about 30% of the test windows.

## Data-use declarations (Zindi rules)

- **Competition data:** the released `South_African_Real_Acoustics` files. Test windows are used for inference only.
- **External public data (declared):** VTUAD v1.3.2, Yuan et al., doi:10.5281/zenodo.23037895, CC BY 4.0, derived from
  Ocean Networks Canada hydrophone data. We use 487 vessel clips from `vtuad_strict_wav_vessel.zip`, converted to
  band-power series (`src/vtuad_library.py`); no audio is redistributed in this repository. The starter notebook
  states that the organisers' test additions are also derived from VTUAD.
- **How the simulator settings were chosen (disclosure):** the passage SNR range was tuned by running the settings in
  the table above and observing (a) public leaderboard scores of the uploaded files and (b) the mean of our models'
  predictions on `Test.csv`. No test rows were used as training examples, labels or pseudo-labels, and nothing was
  fitted to test inputs, but the choice of range was informed by test-set feedback. `realism.py` and the end of
  `figures.py` print test-set summary statistics for that reason; they are diagnostics and are not read by any
  training step. The blank-minute rate is a fixed generic value (`p_blank_minute`), not read from `Test.csv`.
- CV scores are on our own synthetic labels and are optimistic about the real leaderboard. The final blend was
  selected on the same out-of-fold predictions it is scored on, so its CV score is slightly optimistic too. The
  MLP's early-stopping split is random within the training fold, and each background window is used twice with
  different passages, so early stopping sees near-duplicates; this does not touch the held-out fold.

## Files

| File | Purpose |
|---|---|
| `src/common.py` | band list, loaders, dB/energy helpers, window cutter, submission writer, blend helpers |
| `src/build_windows.py` | cuts 15-minute background windows from the 10 site files, writes `out/windows.npz` |
| `src/vtuad_library.py` | converts VTUAD clips to 25-band power series, writes `out/vtuad_passages.npz` |
| `src/simulate.py` | adds passages to backgrounds and computes exact labels (parameters in dict `P`) |
| `src/realism.py` | compares synthetic and test windows on label-free summary statistics (diagnostic) |
| `src/features.py` | 216 NaN-aware window features and k-means++ minute-cluster features (16) |
| `src/train.py` | CV, per-model metrics, final fit, one submission per model, saved weights |
| `src/blend.py`, `src/predict.py`, `src/figures.py` | blending, inference from weights, figures and error analysis |
| `results/sweep.csv` | one row per experiment: settings, CV, prediction mean, public score |
| `out/`, `figs/`, `models/`, `submissions/` | outputs of the final run; `submissions/sub_final_blend.csv` is the uploaded file |

`submissions/` holds the two final files, `sub_mlp.csv` and `sub_final_blend.csv`. Every other model's
submission, plus the weights-reproduction check, is in `submissions/all_models/`.

## Reproducibility

Seeds are fixed (`SEED = 0` in `train.py`, `default_rng` seeds in `simulate.py`). Two full runs give identical CV
scores and test predictions on the same machine and library versions; the final run reproduced the uploaded blend
exactly. Random-forest differences are about 1e-16 (multi-threaded float sums). k-means is fit single-threaded on
purpose: with several threads its cluster centres differ slightly each run, which changed the k-means MLP's test
predictions by up to 0.3. `train.py` caches the features in `out/base_features.npz` and rebuilds the cache
automatically if `features.py` or the data change. Run scripts as `python src/<name>.py` from the repo root.

Random-forest weights are hundreds of MB and are not saved, so blends only consider models whose weights are kept
(ridge, gradient boosting, MLP, MLP with k-means).

## AI assistance

The pipeline was written and reviewed with Claude Code (Anthropic). The team chose the approach, ran every experiment
and reviewed the results.

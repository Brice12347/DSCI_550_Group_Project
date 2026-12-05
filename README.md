# Underwater Vessel Noise Challenge (DSCI 550 Project 2)

Can you tell how much of an underwater recording is a ship when nobody ever gave you the answer? That is the Zindi
"Underwater Vessel Noise Challenge" from the French Embassy in South Africa. Each test row is a 15-minute window of
sound from a South African hydrophone, and we predict `share_added_vessel`: the fraction of the window's energy that
comes from a vessel passage the organisers added. The score is 1 - RMSE.

Our final model scored **0.7947 on the public leaderboard**. The organisers' constant guess of 0.1 scores 0.7539.

## What we found

- There are no labels for any real window, so we made our own. We take a real background window, add a real vessel
  passage from the public VTUAD dataset in linear energy, and the true share is just added energy divided by total
  energy.
- Our cross-validation lied to us. It said about 0.92. Our first uploads scored 0.76 and then 0.68, which is below the
  constant-0.1 baseline.
- The problem was how loud we made the ships. Our training labels averaged about 0.35, the real additions are much
  quieter, and so the models predicted too much ship on the test set. Every time we made the simulated passages
  quieter, the leaderboard score went up.
- At the same prediction level, real VTUAD passages beat our formula-made ones (0.7947 against 0.7868). The real
  passages carry information the formulas did not.
- Cross-validation on labels we invented cannot catch a label scale that is wrong. Only the leaderboard could.

## Pipeline

```
 real backgrounds              real ship passages           models + validation
 10 site files ─► 15-min       VTUAD clips ─► 25-band       216 features + 8 k-means types
 windows (103,236)  ─┐         power series (487)  ─┐       8 models, 5-fold CV by site
                     ├─► add passage in linear energy ─► 55,662 labelled windows ─► blend ─► Test.csv
                     └─ label = added energy / total energy
```

## Components

- `src/common.py`: band list, loaders, dB and energy helpers, the background-window cutter, the submission writer.
- `src/build_windows.py`: cuts 15-minute background windows from the ten site files into `out/windows.npz`.
- `src/vtuad_library.py`: turns VTUAD audio clips into 25-band power series, the same way the starter notebook does.
- `src/simulate.py`: adds a passage to each background and computes the exact label. Settings live in the dict `P`.
- `src/realism.py`: compares synthetic and test windows on summary statistics, as a diagnostic only.
- `src/features.py`: 216 features per window that ignore missing minutes, plus 16 k-means minute-type features.
- `src/train.py`: five-fold cross-validation, the final fit, one submission per model, and the saved weights.
- `src/blend.py`, `src/predict.py`, `src/figures.py`: equal-weight blends, inference from the saved weights, figures.
- `results/sweep.csv`: one row per experiment with its settings, CV score, prediction mean and public score.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The competition files go in the repo root: `Test.csv`, `sample_submission.csv` and the unzipped
`South_African_Real_Acoustics/`. Everything here ran on a Mac with 18 CPU cores, no GPU.

The VTUAD audio is not in the repo. Download `metadata.csv` and `vtuad_strict_wav_vessel.zip.part01` to `.part03`
(about 3.7 GB) from Zenodo, doi 10.5281/zenodo.23037895, v1.3.2, into one folder. Check them against the md5 values
in the record, then join the parts:

```bash
cd ~/Downloads/vtuad_data
cat vtuad_strict_wav_vessel.zip.part01 vtuad_strict_wav_vessel.zip.part02 vtuad_strict_wav_vessel.zip.part03 > vtuad_strict_wav_vessel.zip
```

Cargo, tanker, dredger and passenger ship clips count as large ships. Tug, fishing, pleasure craft, sailing, rescue,
pilot vessel and "other" count as small craft. 487 clips come out usable, 181 large and 306 small.

## Run it

From the repo root, in this order. Each step reads the one before it from `out/`.

```bash
.venv/bin/python src/build_windows.py                          # background windows -> out/windows.npz
.venv/bin/python src/vtuad_library.py ~/Downloads/vtuad_data   # real passages -> out/vtuad_passages.npz
.venv/bin/python src/simulate.py        # add passages, label windows -> out/train_sim.npz, out/sim_config.json
.venv/bin/python src/realism.py         # synthetic vs test summary statistics -> out/realism.csv
.venv/bin/python src/train.py           # CV, final fit -> out/cv_*.csv, models/, submissions/
.venv/bin/python src/blend.py           # blends from out-of-fold predictions -> submissions/sub_final_blend.csv
.venv/bin/python src/figures.py         # figures and error analysis -> figs/
.venv/bin/python src/predict.py         # inference only, from models/ -> submissions/all_models/sub_from_weights.csv
```

The defaults are our final settings: ships drawn from -15 to +6 dB against the background, and every passage from the
real VTUAD library. For experiments, set `SNR_LO`, `SNR_HI` and `REAL_FRAC` (the share of real passages, 0 means
formula passages), and set `RUN=<name>` to write everything into separate `out_<name>/`, `models_<name>/`,
`submissions_<name>/` and `figs_<name>/` folders:

```bash
RUN=weak0b SNR_LO=-15 SNR_HI=6 REAL_FRAC=0.0 .venv/bin/python src/simulate.py
```

`predict.py` loads the saved weights and applies only fixed per-window transforms to `Test.csv`. It never fits,
calibrates or pseudo-labels on test data, and it rebuilds the submitted blend exactly.

## Results

Five-fold cross-validation, holding out whole recording sites, scored on our own synthetic labels (their mean is
0.083, so even the mean baseline looks high):

| Model | 1 - RMSE |
|---|---|
| Blend: ridge + MLP + MLP with k-means (submitted) | 0.9488 |
| MLP with k-means | 0.9462 |
| MLP | 0.9406 |
| Gradient boosting | 0.9372 |
| Ridge | 0.9344 |
| Random forest with k-means | 0.9329 |
| Random forest | 0.9309 |
| Mean baseline | 0.8925 |
| Rule: p25 excess share | 0.5210 |

Those scores do not predict the leaderboard. This table does: every submission, how loud its simulated ships were,
and what Zindi said. It is also in `results/sweep.csv`.

| Run | Ship loudness vs background (dB) | Real passages | Label mean | CV, MLP | CV, best blend | Mean test prediction | Public score |
|---|---|---|---|---|---|---|---|
| first model | -8 to 18 | 0% | 0.355 | 0.9199 | 0.9182 | 0.242 | 0.7617 |
| full100 | -8 to 18 | 100% | 0.336 | 0.8886 | 0.8946 | 0.351 | 0.6758 |
| weak0 | -12 to 10 | 0% | 0.169 | 0.9252 | 0.9325 | 0.192 | 0.7868 |
| weak100 | -12 to 10 | 100% | 0.154 | 0.9157 | 0.9230 | 0.270 | 0.7686 |
| weak0b | -15 to 6 | 0% | 0.093 | 0.9472 | 0.9495 | 0.139 | 0.7847 |
| **weak100b (final)** | **-15 to 6** | **100%** | **0.083** | **0.9406** | **0.9488** | **0.188** | **0.7947** |
| weak100c | -17 to 4 | 100% | 0.057 | 0.9532 | 0.9587 | 0.136 | not submitted |
| weak100d | -18 to 2 | 100% | 0.040 | 0.9655 | 0.9688 | 0.099 | not submitted |
| full50 | -8 to 18 | 50% | 0.349 | 0.8842 | 0.8926 | 0.342 | not submitted |

The pattern is simple. The lower the average prediction, the better the score, and at the same average level the
real passages win. Public scores use about 30% of the test windows.

## Data use and what we did

- **Competition data:** the released South African files. `Test.csv` is used for inference only.
- **External data we declared:** VTUAD v1.3.2 (Yuan et al.), doi 10.5281/zenodo.23037895, CC BY 4.0, built from Ocean
  Networks Canada hydrophone data. We use 487 vessel clips, converted to band power. No audio is in this repo. The
  starter notebook says the organisers' own test additions also come from VTUAD.
- **How we picked the ship loudness:** we ran the settings in the table above and looked at two things, the public
  score of each uploaded file and the average of our predictions on `Test.csv`. We did not use test rows as training
  examples, labels or pseudo-labels, and nothing was fitted to test inputs. But the loudness range we ended on was
  chosen with test-set feedback, and you should read our result with that in mind. `realism.py` and the last lines
  of `figures.py` print test summary statistics for this reason. They are diagnostics and no training step reads them.
- The blank-minute rate in the simulator is a fixed generic number, not read from `Test.csv`.

## Reproducibility

Seeds are fixed (`SEED = 0` in `train.py`, `default_rng` seeds in `simulate.py`). A fresh run with the default
settings reproduced our uploaded blend exactly, and `predict.py` rebuilds the same file from the saved weights.
The random forests differ by about 1e-16 between runs because of multi-threaded float sums. We fit k-means on one
thread on purpose: with several threads the cluster centres changed a little every run, which moved the k-means
MLP's test predictions by up to 0.3.

`train.py` caches the features in `out/base_features.npz` and rebuilds the cache itself when `features.py` or the data
change. Random forest weights are hundreds of MB, so we do not save them, and the blend search only considers models
whose weights we keep: ridge, gradient boosting, the MLP and the MLP with k-means.

## Scope

The pipeline runs end to end and the result beats the benchmark, but a few things are worth saying plainly.

- Cross-validation is on labels we made, so it is optimistic about the real leaderboard. The final blend was also
  picked on the same out-of-fold predictions it is scored on.
- The same 487 passages appear in both training and validation folds. Folds hold out sites, not ships, so the model
  can partly recognise a passage it has seen.
- The library is thin for some ships (5 tankers, 2 pilot vessels) and big for others (188 tugs).
- The MLP stops early on a random split of the training fold. Each background is used twice with different passages,
  so that split sees near-duplicates. It does not touch the held-out fold.
- Our final loudness range came from a handful of uploads. Two quieter runs (-17 to 4 and -18 to 2) have lower
  average predictions and were never scored, so we do not know if the best setting is lower still.
- The public score uses about 30% of the test windows. The private score uses the rest and may move.

## AI assistance

We wrote and reviewed this code with Claude Code (Anthropic). We chose the approach, ran the experiments and checked
the results.

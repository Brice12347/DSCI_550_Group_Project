"""Shared helpers: band list, loaders, dB/energy conversion, and the background-window cutter.

Conventions
- Test/synthetic windows are float32 arrays shaped (n, 15, 25): minute-major, band-minor.
- Missing minutes are NaN (never 0). dB values are never averaged directly; use db2e / e2db.
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT
ACOUSTICS_DIR = ROOT / "South_African_Real_Acoustics" / "acoustics"
BASE_OUT = ROOT / "out"                      # run-independent inputs (windows, VTUAD library) live here
WINDOWS_NPZ = BASE_OUT / "windows.npz"
RUN = os.environ.get("RUN", "")              # optional experiment tag: separate out_/models_/submissions_/figs_ dirs
if RUN and not re.fullmatch(r"[A-Za-z0-9_-]+", RUN):
    raise ValueError(f"RUN must be letters, digits, - or _ (got {RUN!r})")
_sfx = f"_{RUN}" if RUN else ""
OUT_DIR = ROOT / f"out{_sfx}"
SUB_DIR = ROOT / f"submissions{_sfx}"
MODELS_DIR = ROOT / f"models{_sfx}"
FIG_DIR = ROOT / f"figs{_sfx}"

BANDS = ["31.6", "39.8", "50.1", "63.1", "79.4", "100", "125.9", "158.5", "199.5", "251.2",
         "316.2", "398.1", "501.2", "631", "794.3", "1000", "1258.9", "1584.9", "1995.3",
         "2511.9", "3162.3", "3981.1", "5011.9", "6309.6", "7943.3"]
FREQ = np.array([float(b) for b in BANDS])
LOGF = np.log10(FREQ)
GROUPS = {                                   # band masks over the 25 bands, shared by features and realism
    "broadband": np.ones(len(BANDS), bool),
    "low": FREQ <= 160,                      # 31.6-158.5 Hz
    "mid": (FREQ >= 199) & (FREQ <= 1000),   # 200-1000 Hz
    "high": FREQ >= 1250,                    # 1.26-7.9 kHz
}
G_NAMES = list(GROUPS)
TOL = [f"TOL_{b}" for b in BANDS]
N_MIN, N_BAND = 15, len(BANDS)
META = ["site", "recorder", "sample_rate_hz", "t", "dur", "qc_duration_ge55", "qc_25band_finite"]


def db2e(db):
    """dB -> linear energy (NaN stays NaN)."""
    return np.power(10.0, np.asarray(db, dtype=np.float64) / 10.0)


def e2db(e):
    """Linear energy -> dB."""
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(np.asarray(e, dtype=np.float64))


def load_test(path=None):
    """Return (ids, X) with X shaped (n, 15, 25); blanks stay NaN."""
    path = Path(path) if path else DATA_DIR / "Test.csv"
    test = pd.read_csv(path, dtype={"ID": str})
    cols = [c for c in test.columns if c != "ID"]
    expected = [f"m{m:02d}_TOL_{b}" for m in range(1, N_MIN + 1) for b in BANDS]
    assert cols == expected, "Test.csv columns are not minute-major in the expected band order"
    X = test[cols].to_numpy(np.float32).reshape(-1, N_MIN, N_BAND)
    return test["ID"].to_numpy(), X


def site_files():
    return sorted(ACOUSTICS_DIR.glob("*.parquet"))


def load_site(path):
    """Read one site file, keeping only provenance, QC flags and the 25 test bands."""
    df = pd.read_parquet(path, columns=META + TOL)      # raises if any band column is missing
    df["site_id"] = int(df["site"].iloc[0].split()[0])
    df["site_name"] = df["site"].iloc[0].split(" ", 1)[1].replace("_", " ")
    return df


def _cut_recorder(minute, levels, min_obs, max_overrun, gap_split):
    """Cut 15-minute windows from one recorder's already-clean minute table.

    minute: int64 minute index (sorted, unique); levels: (n, 25) float32 with NaN for bad minutes.
    """
    wins, starts = [], []
    breaks = np.flatnonzero(np.diff(minute) > gap_split) + 1
    for seg in np.split(np.arange(len(minute)), breaks):
        m0 = minute[seg[0]]
        length = int(minute[seg[-1]] - m0 + 1)
        n_win = (length + max_overrun) // N_MIN          # windows may run up to max_overrun past the end
        if n_win == 0:
            continue
        grid = np.full((n_win * N_MIN, N_BAND), np.nan, np.float32)
        pos = (minute[seg] - m0).astype(int)
        keep = pos < grid.shape[0]
        grid[pos[keep]] = levels[seg][keep]
        grid = grid.reshape(n_win, N_MIN, N_BAND)
        observed = np.isfinite(grid).all(axis=2).sum(axis=1)
        ok = observed >= min_obs
        wins.append(grid[ok])
        starts.append(m0 + N_MIN * np.flatnonzero(ok))
    if not wins:
        return np.empty((0, N_MIN, N_BAND), np.float32), np.empty(0, np.int64)
    return np.concatenate(wins), np.concatenate(starts)


def cut_windows(df, min_obs=12, max_overrun=3, gap_split=2):
    """Cut 15-minute background windows from one site's dataframe (from load_site).

    Per recorder: snap timestamps to the nearest minute, drop duplicate minutes (keep larger dur),
    set QC-failing / negative-sentinel minutes to NaN (kept, not dropped), split into segments where
    consecutive minutes are more than `gap_split` apart, lay each segment on a minute grid, cut
    windows of 15 with stride 15, and keep windows with >= `min_obs` observed minutes. Windows may run
    up to `max_overrun` minutes past the end of a segment, so duty-cycled sites still contribute.

    Returns dict with X (n,15,25), site_id, recorder, sample_rate_hz, start_minute (None if no windows).
    """
    out = {k: [] for k in ["X", "site_id", "recorder", "sample_rate_hz", "start_minute"]}
    for rec, g in df.groupby("recorder", sort=False):
        epoch_s = g["t"].to_numpy("datetime64[ms]").astype(np.int64) // 1000
        minute = (epoch_s + 30) // 60
        order = np.lexsort((-g["dur"].to_numpy(), minute))   # per minute, larger dur first
        minute, g = minute[order], g.iloc[order]
        first = np.r_[True, minute[1:] != minute[:-1]]        # keep the larger-dur duplicate
        minute, g = minute[first], g[first]
        levels = g[TOL].to_numpy(np.float32, copy=True)
        bad = ~(g["qc_duration_ge55"].to_numpy(bool) & g["qc_25band_finite"].to_numpy(bool))
        bad |= (levels < 0).any(axis=1)                       # -156.5 dB sentinels (Richards Bay)
        bad |= ~np.isfinite(levels).all(axis=1)
        levels[bad] = np.nan
        X, starts = _cut_recorder(minute, levels, min_obs, max_overrun, gap_split)
        if len(X):
            out["X"].append(X)
            out["start_minute"].append(starts)
            out["site_id"].append(np.full(len(X), g["site_id"].iloc[0]))
            out["recorder"].append(np.full(len(X), rec))
            out["sample_rate_hz"].append(np.full(len(X), g["sample_rate_hz"].iloc[0]))
    if not out["X"]:
        return None
    return {k: np.concatenate(v) for k, v in out.items()}


def metrics(y, p):
    """Competition metric (1 - RMSE) plus RMSE, MAE and ROC AUC of the prediction against (y > 0)."""
    from sklearn.metrics import mean_absolute_error, roc_auc_score
    p = np.clip(p, 0, 1)
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    try:
        auc = float(roc_auc_score(y > 0, p))
    except ValueError:                                   # constant prediction or single class
        auc = float("nan")
    return {"score_1_minus_rmse": 1 - rmse, "rmse": rmse, "mae": float(mean_absolute_error(y, p)), "auc": auc}


def write_submission(ids, share, path):
    """Write a validated Zindi submission (ID, share_added_vessel, score_added_vessel = share)."""
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"ID": str})
    sub = sample[["ID"]].merge(pd.DataFrame({"ID": ids, "share_added_vessel": share}), on="ID", how="left")
    sub["score_added_vessel"] = sub["share_added_vessel"]
    vals = sub[["share_added_vessel", "score_added_vessel"]].to_numpy()
    if len(sub) != len(sample) or not (np.isfinite(vals).all() and ((vals >= 0) & (vals <= 1)).all()):
        raise ValueError("invalid submission: wrong row count, non-finite or out-of-range values")
    sub.to_csv(path, index=False)


def blend_mean(store, name):
    """Equal-weight mean of the named models' predictions in `store` (a dict / NpzFile); name like 'ridge+mlp'."""
    return np.mean([store[m] for m in name.split("+")], axis=0)


def best_model_name():
    """The final blend (e.g. 'ridge+mlp+mlp_km') if blend.py has run, else the best single model from CV."""
    bp = OUT_DIR / "blend_cv.json"
    if bp.exists():
        with open(bp) as f:
            return json.load(f)["best"]
    return pd.read_csv(OUT_DIR / "cv_results.csv").iloc[0]["model"]

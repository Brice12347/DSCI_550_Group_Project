"""Steps A6/A7: NaN-aware window features (216 base) and k-means++ minute-cluster features (16).

All energy maths is done in linear units; dB is only used for per-minute levels and spectra shapes.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

F = C.FREQ
GROUPS = {                                   # band masks over the 25 bands
    "broadband": np.ones(C.N_BAND, bool),
    "low": F <= 160,                         # 31.6-158.5 Hz
    "mid": (F >= 199) & (F <= 1000),         # 200-1000 Hz
    "high": F >= 1250,                       # 1.26-7.9 kHz
}
G_NAMES = list(GROUPS)
THRESH = (3, 6, 10)
PCTS = (10, 25, 50)
LOGF = np.log10(F)


def _slope(y, x, mask=None):
    """Least-squares slope of y (n, bands) vs x, per row; NaN-safe (rows with <2 points -> 0)."""
    x = np.broadcast_to(x, y.shape).astype(float)
    ok = np.isfinite(y) if mask is None else np.isfinite(y) & mask
    n = ok.sum(1)
    xm = np.where(ok, x, 0).sum(1) / np.maximum(n, 1)
    ym = np.where(ok, y, 0).sum(1) / np.maximum(n, 1)
    sxy = np.where(ok, (x - xm[:, None]) * (y - ym[:, None]), 0).sum(1)
    sxx = np.where(ok, (x - xm[:, None]) ** 2, 0).sum(1)
    return np.where(sxx > 0, sxy / np.maximum(sxx, 1e-12), 0.0)


def _rowcorr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    n = np.maximum(ok.sum(1), 1)
    am = np.where(ok, a, 0).sum(1) / n
    bm = np.where(ok, b, 0).sum(1) / n
    da, db = np.where(ok, a - am[:, None], 0), np.where(ok, b - bm[:, None], 0)
    den = np.sqrt((da ** 2).sum(1) * (db ** 2).sum(1))
    return np.where(den > 0, (da * db).sum(1) / np.maximum(den, 1e-12), 0.0)


def feature_names():
    names = []
    for stat in ("median", "min", "maxminusmedian", "std"):
        names += [f"{stat} over minutes, {b} Hz" for b in C.BANDS]
    names += ["mean level (dB)", "slope of median spectrum vs log10 f"]
    for g in G_NAMES:
        names += [f"sorted minute excess #{k + 1}, {g}" for k in range(C.N_MIN)]
    for g in G_NAMES:
        names += [f"minutes > median+{t} dB, {g}" for t in THRESH]
    names += ["low/high minute-series correlation"]
    names += [f"energy fraction, {g}" for g in G_NAMES[1:]]
    for g in G_NAMES:
        names += [f"excess share over p{p} background, {g}" for p in PCTS]
    names += [f"loudest minute minus median, {b} Hz" for b in C.BANDS]
    names += ["missing minutes"]
    return names


def base_features(X):
    """X: (n, 15, 25) dB with NaN. Returns (n, d) float32, all finite."""
    n = len(X)
    with np.errstate(all="ignore"):
        E = C.db2e(X)
        obs = np.isfinite(E)
        minute_ok = obs.all(axis=2)                                   # (n, 15)
        feats = []

        med = np.nanmedian(X, axis=1)                                 # (n, 25)
        feats += [med, np.nanmin(X, axis=1), np.nanmax(X, axis=1) - med, np.nanstd(X, axis=1)]

        Ebb = np.where(obs, E, 0).sum(axis=2)                         # (n, 15) linear
        Ebb_mean = np.nansum(np.where(minute_ok, Ebb, np.nan), axis=1) / np.maximum(minute_ok.sum(1), 1)
        mean_level = C.e2db(Ebb_mean)
        feats += [mean_level[:, None], _slope(med, LOGF)[:, None]]

        gdb = {}                                                      # per-minute group level (dB)
        for g, m in GROUPS.items():
            s = np.where(obs[..., m], E[..., m], 0).sum(-1)
            gdb[g] = np.where(minute_ok, C.e2db(s), np.nan)
        excess = {g: gdb[g] - np.nanmedian(gdb[g], axis=1, keepdims=True) for g in G_NAMES}
        for g in G_NAMES:
            srt = -np.sort(-np.where(np.isnan(excess[g]), -np.inf, excess[g]), axis=1)   # loudest first
            feats.append(np.where(np.isfinite(srt), srt, 0.0))
        for g in G_NAMES:
            feats.append(np.stack([np.nansum(excess[g] > t, axis=1) for t in THRESH], axis=1))
        feats.append(_rowcorr(gdb["low"], gdb["high"])[:, None])

        tot = np.where(obs, E, 0).sum(axis=(1, 2))
        for g in G_NAMES[1:]:
            feats.append((np.where(obs[..., GROUPS[g]], E[..., GROUPS[g]], 0).sum(axis=(1, 2)) / tot)[:, None])

        bgs = {p: C.db2e(np.nanpercentile(X, p, axis=1, keepdims=True)) for p in PCTS}   # (n, 1, 25), once
        for g in G_NAMES:
            m = GROUPS[g]
            gtot = np.where(obs[..., m], E[..., m], 0).sum(axis=(1, 2))
            cols = []
            for p in PCTS:
                bg = bgs[p]
                ex = np.where(obs[..., m], np.clip(E[..., m] - bg[..., m], 0, None), 0).sum(axis=(1, 2))
                cols.append(ex / gtot)
            feats.append(np.stack(cols, axis=1))

        bb = np.where(minute_ok, C.e2db(Ebb), np.nan)
        loud = np.nanargmax(np.where(np.isnan(bb), -np.inf, bb), axis=1)
        feats.append(X[np.arange(n), loud] - med)
        feats.append((~minute_ok).sum(axis=1, keepdims=True).astype(float))

    out = np.concatenate([np.asarray(f, float).reshape(n, -1) for f in feats], axis=1)
    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32)


class KMeansFeatures:
    """k-means++ on per-minute spectra relative to the window median (fit only on data passed to fit)."""

    def __init__(self, k=8, max_minutes=200_000, seed=0):
        self.k, self.max_minutes, self.seed = k, max_minutes, seed

    @staticmethod
    def _rel(X):
        with np.errstate(all="ignore"):
            rel = X - np.nanmedian(X, axis=1, keepdims=True)
        return rel                                                    # (n, 15, 25), NaN minutes stay NaN

    def fit(self, X):
        rel = self._rel(X).reshape(-1, C.N_BAND)
        rel = rel[np.isfinite(rel).all(axis=1)]
        rng = np.random.default_rng(self.seed)
        if len(rel) > self.max_minutes:
            rel = rel[rng.choice(len(rel), self.max_minutes, replace=False)]
        self.km = KMeans(self.k, init="k-means++", n_init=4, random_state=self.seed).fit(rel)
        return self

    def transform(self, X):
        n = len(X)
        rel = self._rel(X)
        ok = np.isfinite(rel).all(axis=2)                             # (n, 15)
        flat = np.where(ok[..., None], rel, 0).reshape(-1, C.N_BAND)
        d = self.km.transform(flat).reshape(n, C.N_MIN, self.k)       # distance to each centroid
        d = np.where(ok[..., None], d, np.inf)
        lab = np.where(ok, d.argmin(axis=2), -1)
        frac = np.stack([(lab == c).sum(1) for c in range(self.k)], axis=1) / np.maximum(ok.sum(1, keepdims=True), 1)
        mind = d.min(axis=1)
        mind[~np.isfinite(mind)] = 0.0
        return np.concatenate([frac, mind], axis=1).astype(np.float32)


if __name__ == "__main__":
    import time
    d = np.load(C.OUT_DIR / "train_sim.npz")
    idx = np.random.default_rng(0).choice(len(d["y"]), 3000, replace=False)
    X, y = d["X"][idx], d["y"][idx]
    t = time.time()
    Fm = base_features(X)
    names = feature_names()
    print("shape", Fm.shape, "| names", len(names), "| seconds", round(time.time() - t, 2),
          "| all finite", bool(np.isfinite(Fm).all()))
    j = names.index("excess share over p25 background, broadband")
    print("corr(p25 excess share, target) =", round(float(np.corrcoef(Fm[:, j], y)[0, 1]), 3))
    kf = KMeansFeatures().fit(X)
    K = kf.transform(X)
    print("kmeans feats", K.shape, "| cluster sizes (fraction of minutes):", np.round(K[:, :8].mean(0), 3))
    print("centroid broadband offset (dB, mean over bands):", np.round(kf.km.cluster_centers_.mean(1), 1))

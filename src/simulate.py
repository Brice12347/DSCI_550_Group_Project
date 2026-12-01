"""Step A4: build the labelled synthetic training set.

Real background window + simulated vessel passage added in LINEAR ENERGY.
target share = sum(E_add over observed cells) / sum(E_total over observed cells).
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

# ---- simulator parameters (tuned against label-free test statistics in realism.py) ----
P = dict(
    p_none=0.10,            # no passage added -> target 0
    p_second=0.15,          # chance of a second passage
    p_small=0.75,           # small craft vs large ship
    small=dict(fp=(1500, 8000), s_lo=(0, 12), s_hi=(0, 10), D=(0.8, 6.0)),
    large=dict(fp=(50, 400), s_lo=(0, 10), s_hi=(-2, 12), D=(3.0, 12.0)),
    tau_frac=(0.15, 1.0),   # envelope width as a fraction of clip length D
    texture_db=1.5,         # per-band spectral texture (dB)
    jitter_db=1.0,          # per-cell lognormal jitter (dB)
    p_ambient=0.5,          # passage reference carries its own steady ambient floor
    ambient_below_db=(20, 40),
    snr_db=(-8, 18),        # loudest passage minute vs background median broadband minute
    artifact_db=20,         # drop backgrounds whose loudest minute is > 20 dB over the median
    p_real=float(os.environ.get("REAL_FRAC", 0.0)),   # share of passages drawn from the real VTUAD library
    stretch=(0.5, 1.5),     # time-stretch range applied to a real passage
    tilt_db_dec=4.0,        # random spectral tilt (+/- dB per decade around 1 kHz) applied to a real passage
    p_blank_minute=0.03,    # per-minute blanking probability (fixed round number, not fitted to the test)
    site_cap=6000,
    reuse=2,                # each background used twice with different random additions
)
LOGF = np.log10(C.FREQ)
SUB = 12                    # sub-samples per minute for the envelope
T_SUB = (np.arange(C.N_MIN)[:, None] + (np.arange(SUB)[None, :] + 0.5) / SUB)  # (15, 12) minutes


def broadband_db(X):
    """Per-minute energy-summed level (dB), NaN for missing minutes. X: (n,15,25) dB."""
    with np.errstate(all="ignore"):
        e = C.db2e(X)
        return C.e2db(np.where(np.isnan(e).all(axis=-1), np.nan, np.nansum(e, axis=-1)))


def screen_artifacts(X, thresh):
    bb = broadband_db(X)
    with np.errstate(all="ignore"):
        peak = np.nanmax(bb, axis=1) - np.nanmedian(bb, axis=1)
    return np.isfinite(peak) & (peak <= thresh)


def missing_minute_rates():
    """Generic robustness augmentation: each minute position is blanked independently with a fixed
    probability. NOT calibrated to Test.csv (Zindi rules: test inputs are inference-only)."""
    return np.full(C.N_MIN, P["p_blank_minute"])


def passage(rng, bg_med_bb_e):
    """One simulated passage: returns (E_add (15,25) linear, type 1=small/2=large, snr_db)."""
    kind = "small" if rng.random() < P["p_small"] else "large"
    q = P[kind]
    fp = np.log10(rng.uniform(*q["fp"]))
    s_lo, s_hi = rng.uniform(*q["s_lo"]), rng.uniform(*q["s_hi"])
    # piecewise-linear spectrum in log-frequency around the peak (dB, 0 at the peak)
    S = np.where(LOGF < fp, -s_lo * (fp - LOGF), -s_hi * (LOGF - fp))
    S = S + rng.normal(0, P["texture_db"], C.N_BAND)

    D = rng.uniform(*q["D"])
    tau = rng.uniform(*P["tau_frac"]) * D
    c0 = rng.uniform(-0.7 * D, C.N_MIN - 0.3 * D)          # clip may be partly outside the window
    t0 = rng.uniform(c0, c0 + D)
    inside = (T_SUB >= c0) & (T_SUB <= c0 + D)
    g = (inside / (1.0 + ((T_SUB - t0) / tau) ** 2)).mean(axis=1)    # (15,) minute-average envelope
    on = inside.mean(axis=1)                                          # fraction of each minute the clip plays

    E = g[:, None] * C.db2e(S)[None, :]
    if rng.random() < P["p_ambient"]:                                 # steady floor only while the clip plays
        E = E + on[:, None] * C.db2e(S - rng.uniform(*P["ambient_below_db"]))[None, :]
    E = E * C.db2e(rng.normal(0, P["jitter_db"], E.shape))            # lognormal per-cell jitter

    peak = E.sum(axis=1).max()
    snr = rng.uniform(*P["snr_db"])
    if peak <= 0:
        return np.zeros((C.N_MIN, C.N_BAND)), 0, snr
    E *= bg_med_bb_e * C.db2e(snr) / peak
    return E, (1 if kind == "small" else 2), snr


LIB = None   # real passage library, loaded in main() when REAL_FRAC > 0: dict(P=[(T,25) power], kind=[1|2])


def real_passage(rng, bg_med_bb_e):
    """A real VTUAD passage (2 s band-power series) stretched, tilted, placed and minute-averaged."""
    i = rng.integers(len(LIB["P"]))
    Pm = LIB["P"][i].astype(np.float64)
    T = len(Pm)
    L = max(2, int(round(T * rng.uniform(*P["stretch"]))))
    ti = np.linspace(0, T - 1, L)
    Ps = np.stack([np.interp(ti, np.arange(T), Pm[:, b]) for b in range(C.N_BAND)], axis=1)
    Ps = Ps * C.db2e(rng.uniform(-P["tilt_db_dec"], P["tilt_db_dec"]) * (LOGF - 3.0))[None, :]
    nseg = 30 * C.N_MIN                                    # 30 two-second segments per minute
    off = int(rng.uniform(-0.7 * L, nseg - 0.3 * L))                  # may sit partly outside the window
    grid = np.zeros((nseg, C.N_BAND))
    lo, hi = max(0, off), min(nseg, off + L)
    grid[lo:hi] = Ps[lo - off:hi - off]
    E = grid.reshape(C.N_MIN, 30, C.N_BAND).mean(axis=1)              # minute average, linear energy
    E = E * C.db2e(rng.normal(0, P["jitter_db"], E.shape))
    peak = E.sum(axis=1).max()
    snr = rng.uniform(*P["snr_db"])
    if peak <= 0:
        return np.zeros((C.N_MIN, C.N_BAND)), 0, snr
    E *= bg_med_bb_e * C.db2e(snr) / peak
    return E, int(LIB["kind"][i]), snr


def simulate(Xbg, site_id, seed=0):
    rng = np.random.default_rng(seed)
    miss_rate = missing_minute_rates()
    n = len(Xbg)
    X = np.empty_like(Xbg)
    y = np.zeros(n)
    ptype = np.zeros(n, np.int8)
    snr = np.full(n, np.nan)
    npass = np.zeros(n, np.int8)
    for i in range(n):
        Ebg = C.db2e(Xbg[i])
        bb_e = np.nansum(Ebg, axis=1)
        med = np.nanmedian(bb_e)
        Eadd = np.zeros_like(Ebg)
        if rng.random() >= P["p_none"]:
            n_p = 2 if rng.random() < P["p_second"] else 1
            for k in range(n_p):
                use_real = LIB is not None and rng.random() < P["p_real"]
                E, t, s = real_passage(rng, med) if use_real else passage(rng, med)
                Eadd += E
                if k == 0:
                    ptype[i], snr[i] = t, s
            npass[i] = n_p
        Etot = Ebg + Eadd
        x = np.round(C.e2db(Etot), 1).astype(np.float32)
        blank = rng.random(C.N_MIN) < miss_rate                       # whole-minute blanks (generic augmentation)
        x[blank] = np.nan
        obs = np.isfinite(x)
        denom = np.where(obs, Etot, 0.0).sum()
        y[i] = np.where(obs, Eadd, 0.0).sum() / denom if denom > 0 else np.nan
        X[i] = x
    return X, y, ptype, snr, npass


def main():
    global LIB
    C.OUT_DIR.mkdir(exist_ok=True)
    if P["p_real"] > 0:
        z = np.load(C.BASE_OUT / "vtuad_passages.npz")
        LIB = {"P": [z[f"p{i}"] for i in range(len(z["kind"]))], "kind": z["kind"]}
        print(f"real passage library: {len(LIB['P'])} passages, used for {P['p_real']:.0%} of additions")
    d = np.load(C.BASE_OUT / "windows.npz")
    X, site = d["X"], d["site_id"]
    keep = screen_artifacts(X, P["artifact_db"])
    print(f"artifact screen: {len(X)} -> {keep.sum()} windows")
    X, site, rec, name = X[keep], site[keep], d["recorder"][keep], d["site_name"][keep]

    rng = np.random.default_rng(1)
    idx = []
    for s in np.unique(site):                                          # cap per site so Richards Bay doesn't dominate
        ii = np.flatnonzero(site == s)
        idx.append(rng.choice(ii, min(len(ii), P["site_cap"]), replace=False))
    idx = np.concatenate(idx)
    idx = np.tile(idx, P["reuse"])
    print("backgrounds used:", len(idx) // P["reuse"], "x", P["reuse"], "=", len(idx))

    Xs, y, ptype, snr, npass = simulate(X[idx], site[idx])
    good = np.isfinite(y)
    np.savez_compressed(C.OUT_DIR / "train_sim.npz", X=Xs[good], y=y[good], site=site[idx][good],
                        site_name=name[idx][good], ptype=ptype[good], snr=snr[good], npass=npass[good])
    y = y[good]
    print(f"examples: {len(y)} | target mean {y.mean():.3f} | zeros {np.mean(y == 0):.1%}")
    print("target quantiles 5/25/50/75/95:", np.round(np.quantile(y, [.05, .25, .5, .75, .95]), 3))
    print("passage type counts (0 none, 1 small, 2 large):", dict(zip(*np.unique(ptype[good], return_counts=True))))


if __name__ == "__main__":
    main()

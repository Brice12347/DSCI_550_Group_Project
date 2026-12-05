"""Step A4: build the labelled synthetic training set.

Real background window + simulated vessel passage added in LINEAR ENERGY.
target share = sum(E_add over observed cells) / sum(E_total over observed cells).
"""
import json
import os

import numpy as np

import common as C

# ---- simulator parameters: playbook values; realism.py compares against test summary statistics as a
# ---- label-free diagnostic only (the simulator is not fitted to Test.csv) ----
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
    snr_db=(float(os.environ.get("SNR_LO", -15)), float(os.environ.get("SNR_HI", 6))),   # loudest passage minute vs background median broadband minute
    artifact_db=20,         # drop backgrounds whose loudest minute is > 20 dB over the median
    p_real=float(os.environ.get("REAL_FRAC", 1.0)),   # share of passages drawn from the real VTUAD library
    stretch=(0.5, 1.5),     # time-stretch range applied to a real passage
    tilt_db_dec=4.0,        # random spectral tilt (+/- dB per decade around 1 kHz) applied to a real passage
    p_blank_minute=0.03,    # per-minute blanking probability: generic robustness augmentation, not fitted to the test
    site_cap=6000,
    reuse=2,                # each background used twice with different random additions
)
SUB = 12                    # sub-samples per minute for the envelope
SEG_PER_MIN = 30            # 2-second segments per minute in the VTUAD library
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


def _jitter_and_scale(rng, E, bg_med_bb_e):
    """Per-cell lognormal jitter, then scale so the loudest passage minute is a random SNR above the background's
    median broadband minute. Returns (E, snr), or (None, snr) if the passage has no energy in the window."""
    E = E * C.db2e(rng.normal(0, P["jitter_db"], E.shape))
    peak = E.sum(axis=1).max()
    snr = rng.uniform(*P["snr_db"])
    if peak <= 0:
        return None, snr
    E *= bg_med_bb_e * C.db2e(snr) / peak
    return E, snr


def passage(rng, bg_med_bb_e):
    """One simulated passage: returns (E_add (15,25) linear, type 1=small/2=large, snr_db)."""
    kind = "small" if rng.random() < P["p_small"] else "large"
    q = P[kind]
    fp = np.log10(rng.uniform(*q["fp"]))
    s_lo, s_hi = rng.uniform(*q["s_lo"]), rng.uniform(*q["s_hi"])
    # piecewise-linear spectrum in log-frequency around the peak (dB, 0 at the peak)
    S = np.where(C.LOGF < fp, -s_lo * (fp - C.LOGF), -s_hi * (C.LOGF - fp))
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
    E, snr = _jitter_and_scale(rng, E, bg_med_bb_e)
    if E is None:
        return np.zeros((C.N_MIN, C.N_BAND)), 0, snr
    return E, (1 if kind == "small" else 2), snr


def real_passage(rng, bg_med_bb_e, lib):
    """A real VTUAD passage (2 s band-power series) stretched, tilted, placed and minute-averaged.
    lib: dict(P=[(T,25) power arrays], kind=array of 1=small/2=large)."""
    i = rng.integers(len(lib["P"]))
    Pm = lib["P"][i].astype(np.float64)
    T = len(Pm)
    L = max(2, int(round(T * rng.uniform(*P["stretch"]))))
    ti, t_axis = np.linspace(0, T - 1, L), np.arange(T)
    Ps = np.stack([np.interp(ti, t_axis, Pm[:, b]) for b in range(C.N_BAND)], axis=1)
    Ps = Ps * C.db2e(rng.uniform(-P["tilt_db_dec"], P["tilt_db_dec"]) * (C.LOGF - 3.0))[None, :]
    nseg = SEG_PER_MIN * C.N_MIN
    off = int(rng.uniform(-0.7 * L, nseg - 0.3 * L))                  # may sit partly outside the window
    grid = np.zeros((nseg, C.N_BAND))
    lo, hi = max(0, off), min(nseg, off + L)
    grid[lo:hi] = Ps[lo - off:hi - off]
    E = grid.reshape(C.N_MIN, SEG_PER_MIN, C.N_BAND).mean(axis=1)     # minute average, linear energy
    E, snr = _jitter_and_scale(rng, E, bg_med_bb_e)
    if E is None:
        return np.zeros((C.N_MIN, C.N_BAND)), 0, snr
    return E, int(lib["kind"][i]), snr


def simulate(Xbg, seed=0, lib=None):
    """Add simulated passages to background windows Xbg (n,15,25 dB). Returns X, y(share), ptype, snr, npass."""
    rng = np.random.default_rng(seed)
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
                use_real = lib is not None and rng.random() < P["p_real"]
                E, t, s = real_passage(rng, med, lib) if use_real else passage(rng, med)
                Eadd += E
                if k == 0:
                    ptype[i], snr[i] = t, s
            npass[i] = n_p
        Etot = Ebg + Eadd
        x = np.round(C.e2db(Etot), 1).astype(np.float32)
        x[rng.random(C.N_MIN) < P["p_blank_minute"]] = np.nan         # whole-minute blanks
        obs = np.isfinite(x)
        denom = np.where(obs, Etot, 0.0).sum()
        y[i] = np.where(obs, Eadd, 0.0).sum() / denom if denom > 0 else np.nan
        X[i] = x
    return X, y, ptype, snr, npass


def main():
    C.OUT_DIR.mkdir(exist_ok=True)
    lo, hi = P["snr_db"]
    if not (lo <= hi and 0 <= P["p_real"] <= 1):
        raise SystemExit(f"bad simulator settings: SNR range {P['snr_db']}, REAL_FRAC {P['p_real']}")
    print(f"settings: RUN={C.RUN or '(default)'}  SNR {lo:g}..{hi:g} dB  real-passage share {P['p_real']:.0%}")
    lib = None
    if P["p_real"] > 0:
        lib_path = C.BASE_OUT / "vtuad_passages.npz"
        if not lib_path.exists():
            raise SystemExit(f"{lib_path} not found: run `python src/vtuad_library.py <vtuad_data folder>` first "
                             "(see README), or set REAL_FRAC=0 for formula-only passages")
        z = np.load(lib_path)
        lib = {"P": [z[f"p{i}"] for i in range(len(z["kind"]))], "kind": z["kind"]}
        print(f"real passage library: {len(lib['P'])} passages ({z['source'] if 'source' in z.files else 'unknown source'}), "
              f"used for {P['p_real']:.0%} of additions")
    with open(C.OUT_DIR / "sim_config.json", "w") as f:       # record which settings produced this train_sim.npz
        json.dump({"RUN": C.RUN, "P": P}, f, indent=1)
    d = np.load(C.WINDOWS_NPZ)
    X, site = d["X"], d["site_id"]
    keep = screen_artifacts(X, P["artifact_db"])
    print(f"artifact screen: {len(X)} -> {keep.sum()} windows")
    X, site, name = X[keep], site[keep], d["site_name"][keep]

    rng = np.random.default_rng(1)
    idx = []
    for s in np.unique(site):                                          # cap per site so Richards Bay doesn't dominate
        ii = np.flatnonzero(site == s)
        idx.append(rng.choice(ii, min(len(ii), P["site_cap"]), replace=False))
    idx = np.tile(np.concatenate(idx), P["reuse"])
    print("backgrounds used:", len(idx) // P["reuse"], "x", P["reuse"], "=", len(idx))

    Xs, y, ptype, snr, npass = simulate(X[idx], lib=lib)
    good = np.isfinite(y)
    sel = idx[good]
    y = y[good]
    np.savez_compressed(C.OUT_DIR / "train_sim.npz", X=Xs[good], y=y, site=site[sel], site_name=name[sel],
                        ptype=ptype[good], snr=snr[good], npass=npass[good])
    print(f"examples: {len(y)} | target mean {y.mean():.3f} | zeros {np.mean(y == 0):.1%}")
    print("target quantiles 5/25/50/75/95:", np.round(np.quantile(y, [.05, .25, .5, .75, .95]), 3))
    print("passage type counts (0 none, 1 small, 2 large):", dict(zip(*np.unique(ptype[good], return_counts=True))))


if __name__ == "__main__":
    main()

"""Step A5: label-free realism check, synthetic vs test windows (uses only unlabelled test statistics)."""
import numpy as np
import pandas as pd

import common as C

LOW, HIGH = C.GROUPS["low"], C.GROUPS["high"]
QS = [5, 10, 25, 50, 75, 90, 95]


def _grp_db(E, mask):
    with np.errstate(all="ignore"):
        s = np.where(np.isnan(E).all(axis=-1), np.nan, np.nansum(E[..., mask], axis=-1))
        return C.e2db(s)


def peak_excess(a):
    """Loudest minute minus the median minute, per window (dB)."""
    return np.nanmax(a, axis=1) - np.nanmedian(a, axis=1)


def stats(X):
    E = C.db2e(X)
    with np.errstate(all="ignore"):
        bb = _grp_db(E, C.GROUPS["broadband"])
        lo, hi = _grp_db(E, LOW), _grp_db(E, HIGH)
        bg = np.nanpercentile(X, 25, axis=1, keepdims=True)           # per-band p25 background (dB)
        Ebg = C.db2e(bg)
        obs = np.isfinite(E)
        excess = np.where(obs, np.clip(E - Ebg, 0, None), 0).sum(axis=(1, 2))
        total = np.where(obs, E, 0).sum(axis=(1, 2))
        mean_level = C.e2db(np.nanmean(np.nansum(E, axis=2), axis=1))
    return pd.DataFrame({
        "peak_broadband_excess_db": peak_excess(bb),
        "peak_low<160Hz_excess_db": peak_excess(lo),
        "peak_high>1.26kHz_excess_db": peak_excess(hi),
        "p25_excess_share": excess / total,
        "mean_level_db": mean_level,
    })


def main():
    _, Xt = C.load_test()
    with np.load(C.OUT_DIR / "train_sim.npz") as d:
        Xs = d["X"]
    rows = []
    st, ss = stats(Xt), stats(Xs)
    for col in st.columns:
        for name, d in [("test", st), ("synthetic", ss)]:
            rows.append({"stat": col, "set": name,
                         **{f"p{q}": np.nanpercentile(d[col], q) for q in QS}})
    res = pd.DataFrame(rows)
    res.to_csv(C.OUT_DIR / "realism.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(2).to_string(index=False))
    print("\nmedian gap (synthetic - test):")
    for col in st.columns:
        print(f"  {col:<30}{np.nanmedian(ss[col]) - np.nanmedian(st[col]):+.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C.FIG_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(st.columns), figsize=(16, 3.2))
    for ax, col in zip(axes, st.columns):
        a, b = st[col].dropna(), ss[col].dropna()
        lo, hi = np.percentile(np.r_[a, b], [0.5, 99.5])
        bins = np.linspace(lo, hi, 40)
        ax.hist(a, bins, density=True, alpha=.6, label="test", color="#1f77b4")
        ax.hist(b, bins, density=True, alpha=.6, label="synthetic", color="#ff7f0e")
        ax.set_title(col, fontsize=8)
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "realism.png", dpi=130)


if __name__ == "__main__":
    main()

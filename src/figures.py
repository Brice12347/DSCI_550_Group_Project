"""Step A9: figures and error analysis. Run after train.py and blend.py.

Writes PNGs to figs/ and out/error_breakdown.json. Every number comes from out/*.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402

import common as C  # noqa: E402
import features as Fe  # noqa: E402
import simulate as S  # noqa: E402

FIG = C.FIG_DIR
BLUE, ORANGE, GRAY, GREEN = "#1f77b4", "#ff7f0e", "#8c8c8c", "#2ca02c"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
LABELS = {"mean": "Mean baseline", "rule_p25": "Rule: p25 excess share", "ridge": "Ridge", "rf": "Random forest",
          "rf_km": "Random forest + k-means", "hgb": "Gradient boosting", "mlp": "MLP", "mlp_km": "MLP + k-means"}


def best_model_name():
    """The final blend (e.g. 'mlp+mlp_km') if blend.py has run, else the best single model."""
    bp = C.OUT_DIR / "blend_cv.json"
    return json.load(open(bp))["best"] if bp.exists() else pd.read_csv(C.OUT_DIR / "cv_results.csv").iloc[0]["model"]


def blend_mean(store, name):
    """Equal-weight mean of the named models' predictions in `store` (a dict / NpzFile)."""
    return np.mean([store[m] for m in name.split("+")], axis=0)


def fig_pipeline():
    steps = ["10 site\nparquet files", "15-min\nbackground\nwindows", "Simulated\nvessel passage\n(linear energy)",
             "Exact label\n(share_added\n_vessel)", "216 window\nfeatures\n+ k-means++", "Models\n(ridge, RF,\nGBM, MLP)",
             "Site-held-out CV\n+ Test.csv"]
    fig, ax = plt.subplots(figsize=(13, 2.2))
    ax.set_xlim(0, len(steps) * 1.6); ax.set_ylim(0, 1); ax.axis("off")
    for i, s in enumerate(steps):
        x = i * 1.6 + 0.05
        ax.add_patch(FancyBboxPatch((x, 0.15), 1.3, 0.7, boxstyle="round,pad=0.02", fc="#e8f1fa", ec=BLUE))
        ax.text(x + 0.65, 0.5, s, ha="center", va="center", fontsize=8.5)
        if i < len(steps) - 1:
            ax.annotate("", (x + 1.55, 0.5), (x + 1.33, 0.5), arrowprops=dict(arrowstyle="->", color=GRAY))
    fig.savefig(FIG / "pipeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_synthetic_example():
    with np.load(C.WINDOWS_NPZ) as d:
        X, site_name = d["X"], d["site_name"]
    durban = np.flatnonzero(site_name == "Durban")                  # screen only the rows we might pick
    ok = S.screen_artifacts(X[durban], S.P["artifact_db"]) & ~np.isnan(X[durban]).any(axis=(1, 2))
    rng = np.random.default_rng(7)
    Ebg = C.db2e(X[durban[ok][100]])
    med = np.median(Ebg.sum(axis=1))
    while True:
        Eadd, kind, _ = S.passage(rng, med)
        if kind == 1 and Eadd.sum() / (Eadd.sum() + Ebg.sum()) > 0.3:
            break
    Etot = Ebg + Eadd
    share = Eadd.sum() / Etot.sum()
    panels = [("Real background", Ebg), ("Added passage (small craft)", Eadd), ("Combined window", Etot)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, (t, E) in zip(axes, panels):
        v = C.e2db(E)
        v = np.where(np.isfinite(v), v, np.nan)                      # zero energy (outside the clip) -> blank
        im = ax.imshow(v.T, origin="lower", aspect="auto", cmap="Blues", extent=[0.5, 15.5, -0.5, 24.5])
        ax.set_title(t, fontsize=10); ax.set_xlabel("Minute"); ax.grid(False)
        fig.colorbar(im, ax=ax, label="dB", fraction=0.046)
    axes[0].set_ylabel("Frequency band (31.6 Hz → 7.9 kHz)")
    fig.suptitle(f"Synthetic training example: true share_added_vessel = {share:.2f}", y=1.03)
    fig.savefig(FIG / "synthetic_example.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_model_comparison():
    res = pd.read_csv(C.OUT_DIR / "cv_results.csv")
    names = [LABELS[m] for m in res.model]
    vals, errs = list(res.score_1_minus_rmse), list(res.fold_std_score)
    bj = C.OUT_DIR / "blend_cv.json"
    if bj.exists():                                                  # the blend has no fold spread: no whisker
        names.append("Best blend"); vals.append(json.load(open(bj))["best_metrics"]["score_1_minus_rmse"]); errs.append(0.0)
    order = np.argsort(vals)
    names, vals, errs = [names[i] for i in order], [vals[i] for i in order], [errs[i] for i in order]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = [GREEN if i == len(vals) - 1 else BLUE for i in range(len(vals))]
    ax.barh(names, vals, xerr=errs, color=cols, capsize=3, ecolor="#444")
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax.text(v + e + 0.006, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(min(vals) - 0.05, 1.0); ax.set_xlabel("1 − RMSE (pooled out-of-fold; whiskers = std across folds)")
    ax.set_title("Model comparison, site-held-out 5-fold CV")
    fig.savefig(FIG / "model_comparison.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_pred_vs_true(y, p, name):
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    hb = ax.hexbin(y, p, gridsize=50, bins="log", cmap="Blues", extent=(0, 1, 0, 1), mincnt=1)
    ax.plot([0, 1], [0, 1], color=ORANGE, lw=1.5, label="y = x")
    ax.set_xlabel("True share_added_vessel"); ax.set_ylabel("Predicted (out-of-fold)")
    ax.set_title(f"Predicted vs true: {name}", fontsize=10); ax.legend(loc="upper left")
    fig.colorbar(hb, label="windows (log)")
    fig.savefig(FIG / "pred_vs_true.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def error_breakdown(o, y, p):
    def rm(m):
        return float(np.sqrt(np.mean((y[m] - p[m]) ** 2)))

    ptype, snr, site_name = o["ptype"], o["snr"], o["site_name"]
    sites = sorted(set(site_name))
    out = {"overall_rmse": float(np.sqrt(np.mean((y - p) ** 2)))}
    out["by_passage_type"] = {n: rm(ptype == k) for k, n in [(0, "background only (zero label)"),
                                                             (1, "small craft"), (2, "large ship")]}
    bins = [-8, -4, 0, 4, 8, 12, 18.01]                              # last edge just above the simulator's max SNR
    out["by_snr_bin"] = {f"{bins[i]:g} to {bins[i + 1]:.0f} dB": rm((snr >= bins[i]) & (snr < bins[i + 1]))
                         for i in range(len(bins) - 1)}
    out["by_site"] = {s: rm(site_name == s) for s in sites}
    out["by_site_n"] = {s: int((site_name == s).sum()) for s in sites}
    json.dump(out, open(C.OUT_DIR / "error_breakdown.json", "w"), indent=1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1, 1.2, 1.6]})
    for ax, key, title, rot in [(axes[0], "by_passage_type", "By passage type", 15),
                                (axes[1], "by_snr_bin", "By passage SNR", 25),
                                (axes[2], "by_site", "By held-out site", 40)]:
        d = out[key]
        ax.bar(list(d), list(d.values()), color=BLUE)
        ax.axhline(out["overall_rmse"], color=ORANGE, ls="--", label="overall")
        ax.set_title(title); ax.set_ylabel("RMSE")
        plt.setp(ax.get_xticklabels(), rotation=rot, ha="right")
    axes[0].legend()
    fig.tight_layout(); fig.savefig(FIG / "error_breakdown.png", dpi=150); plt.close(fig)
    return out


def fig_importance(y):
    with np.load(C.OUT_DIR / "base_features.npz") as z:
        Fb = z["train"]
    rf = RandomForestRegressor(100, min_samples_leaf=3, max_features=0.33, max_samples=0.6, n_jobs=-1,
                               random_state=0).fit(Fb, y)
    names = Fe.feature_names()
    order = np.argsort(rf.feature_importances_)[::-1][:15]           # most important first
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([names[i] for i in order[::-1]], rf.feature_importances_[order[::-1]], color=BLUE)
    ax.set_xlabel("Random-forest importance (impurity)"); ax.set_title("Top 15 features")
    fig.savefig(FIG / "feature_importance.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    return [names[i] for i in order]


def fig_test_distribution(y, name):
    with np.load(C.OUT_DIR / "test_preds.npz", allow_pickle=True) as t:
        p = blend_mean(t, name)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bins = np.linspace(0, 1, 41)
    ax.hist(y, bins, density=True, alpha=.55, color=ORANGE, label=f"synthetic target (mean {y.mean():.2f})")
    ax.hist(p, bins, density=True, alpha=.55, color=BLUE, label=f"test prediction (mean {p.mean():.2f})")
    ax.set_xlabel("share_added_vessel"); ax.set_ylabel("density"); ax.legend()
    ax.set_title("Test predictions vs synthetic training targets")
    fig.savefig(FIG / "test_prediction_distribution.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    return float(p.mean())


def main():
    FIG.mkdir(exist_ok=True)
    o = np.load(C.OUT_DIR / "oof.npz")
    y, name = o["y"], best_model_name()
    p = blend_mean(o, name)                                          # OOF predictions are already clipped to [0, 1]
    print("best model for error analysis:", name)
    fig_pipeline(); fig_synthetic_example(); fig_model_comparison()
    fig_pred_vs_true(y, p, name)
    eb = error_breakdown(o, y, p)
    top = fig_importance(y)
    test_mean = fig_test_distribution(y, name)
    print(json.dumps(eb, indent=1))
    print("top features:", top[:8])
    print(f"test prediction mean {test_mean:.3f} vs synthetic target mean {y.mean():.3f}")


if __name__ == "__main__":
    main()

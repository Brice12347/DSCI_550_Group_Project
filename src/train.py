"""Step A8: 5-fold GroupKFold (by site) CV, final fit, and one submission per model."""
import json
import sys

import joblib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import features as Fe  # noqa: E402

SEED = 0
P25_COL = Fe.feature_names().index("excess share over p25 background, broadband")


class RuleP25:
    """No-training rule: predicted share = excess energy share over a per-band p25 background."""
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[:, P25_COL]


MODELS = {   # name -> (factory, uses k-means features)
    "mean": (lambda: DummyRegressor(strategy="mean"), False),
    "rule_p25": (RuleP25, False),
    "ridge": (lambda: make_pipeline(StandardScaler(), Ridge(alpha=10)), False),
    "rf": (lambda: RandomForestRegressor(200, min_samples_leaf=3, max_features=0.33, max_samples=0.6,
                                         n_jobs=-1, random_state=SEED), False),
    "rf_km": (lambda: RandomForestRegressor(200, min_samples_leaf=3, max_features=0.33, max_samples=0.6,
                                            n_jobs=-1, random_state=SEED), True),
    "hgb": (lambda: HistGradientBoostingRegressor(learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                                  early_stopping=True, max_iter=600, random_state=SEED), False),
    "mlp": (lambda: make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(256, 128, 64), alpha=1e-4, batch_size=256, early_stopping=True, random_state=SEED)), False),
    "mlp_km": (lambda: make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(256, 128, 64), alpha=1e-4, batch_size=256, early_stopping=True, random_state=SEED)), True),
}


def metrics(y, p):
    p = np.clip(p, 0, 1)
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    try:
        auc = float(roc_auc_score(y > 0, p))
    except ValueError:
        auc = float("nan")
    return {"score_1_minus_rmse": 1 - rmse, "rmse": rmse, "mae": float(mean_absolute_error(y, p)), "auc": auc}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    C.OUT_DIR.mkdir(exist_ok=True)
    (C.SUB_DIR).mkdir(exist_ok=True)
    d = np.load(C.OUT_DIR / "train_sim.npz")
    X, y, site = d["X"], d["y"], d["site"]
    ids, Xt = C.load_test()

    cache = C.OUT_DIR / "base_features.npz"
    if cache.exists():
        Fb, Fb_t = np.load(cache)["train"], np.load(cache)["test"]
    else:
        t = time.time()
        Fb, Fb_t = Fe.base_features(X), Fe.base_features(Xt)
        np.savez_compressed(cache, train=Fb, test=Fb_t)
        log(f"base features {Fb.shape} in {time.time() - t:.0f}s")

    oof = {m: np.zeros(len(y)) for m in MODELS}
    rows = []
    for fold, (tr, va) in enumerate(GroupKFold(5).split(Fb, y, groups=site)):
        held = sorted(set(d["site_name"][va]))
        log(f"fold {fold}: train {len(tr)} / val {len(va)} | held-out sites {held}")
        kf = Fe.KMeansFeatures(seed=SEED).fit(X[tr])                # refit inside the fold: no leakage
        Ktr, Kva = kf.transform(X[tr]), kf.transform(X[va])
        for name, (make, use_km) in MODELS.items():
            A, B = (np.hstack([Fb[tr], Ktr]), np.hstack([Fb[va], Kva])) if use_km else (Fb[tr], Fb[va])
            t0 = time.time(); m = make().fit(A, y[tr]); fit_s = time.time() - t0
            t0 = time.time(); p = np.clip(m.predict(B), 0, 1); pred_s = time.time() - t0
            oof[name][va] = p
            rows.append({"model": name, "fold": fold, "held_out": "+".join(held), **metrics(y[va], p),
                         "fit_s": fit_s, "predict_s": pred_s})
            log(f"  {name:<9} 1-RMSE {rows[-1]['score_1_minus_rmse']:.4f}  fit {fit_s:.0f}s")
    folds = pd.DataFrame(rows)
    folds.to_csv(C.OUT_DIR / "cv_folds.csv", index=False)

    res = []
    for name in MODELS:
        f = folds[folds.model == name]
        res.append({"model": name, **metrics(y, oof[name]),
                    "fold_std_score": f.score_1_minus_rmse.std(), "fit_s_per_fold": f.fit_s.mean(),
                    "predict_s_per_fold": f.predict_s.mean()})
    res = pd.DataFrame(res).sort_values("score_1_minus_rmse", ascending=False)
    res.to_csv(C.OUT_DIR / "cv_results.csv", index=False)
    np.savez_compressed(C.OUT_DIR / "oof.npz", y=y, site=site, site_name=d["site_name"], ptype=d["ptype"],
                        snr=d["snr"], **oof)
    log("pooled OOF results:\n" + res.round(4).to_string(index=False))

    # ---- final fit on all synthetic data, predict Test.csv, write one submission per model ----
    kf = Fe.KMeansFeatures(seed=SEED).fit(X)
    K_all, K_t = kf.transform(X), kf.transform(Xt)
    sample = pd.read_csv(C.DATA_DIR / "sample_submission.csv", dtype={"ID": str})
    test_preds, final_times = {}, {}
    (C.MODELS_DIR).mkdir(exist_ok=True)
    joblib.dump(kf, C.MODELS_DIR / "kmeans.joblib")             # needed by predict.py for *_km models
    for name, (make, use_km) in MODELS.items():
        A, B = (np.hstack([Fb, K_all]), np.hstack([Fb_t, K_t])) if use_km else (Fb, Fb_t)
        t0 = time.time(); m = make().fit(A, y); final_times[name] = time.time() - t0
        if name not in ("rf", "rf_km"):                              # forests are hundreds of MB; not in the blend
            joblib.dump(m, C.MODELS_DIR / f"{name}.joblib")
        p = np.clip(m.predict(B), 0, 1)
        test_preds[name] = p
        sub = sample[["ID"]].merge(pd.DataFrame({"ID": ids, "share_added_vessel": p}), on="ID", how="left")
        sub["score_added_vessel"] = sub["share_added_vessel"]
        assert len(sub) == 1500 and sub.notna().all().all() and sub[["share_added_vessel", "score_added_vessel"]].apply(lambda c: c.between(0, 1)).all().all()
        sub.to_csv(C.SUB_DIR / f"sub_{name}.csv", index=False)
        log(f"final {name:<9} fit {final_times[name]:.0f}s  test mean {p.mean():.3f}")
    np.savez_compressed(C.OUT_DIR / "test_preds.npz", ids=ids, **test_preds)
    json.dump(final_times, open(C.OUT_DIR / "final_fit_seconds.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()

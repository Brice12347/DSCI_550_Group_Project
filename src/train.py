"""Step A8: 5-fold GroupKFold (by site) CV, final fit, and one submission per model."""
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common as C
import features as Fe

SEED = 0


class RuleP25:
    """No-training rule: predicted share = excess energy share over a per-band p25 background."""
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[:, Fe.P25_COL]


def _rf():
    return RandomForestRegressor(200, min_samples_leaf=3, max_features=0.33, max_samples=0.6,
                                 n_jobs=-1, random_state=SEED)


def _mlp():
    return make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(256, 128, 64), alpha=1e-4, batch_size=256, early_stopping=True, random_state=SEED))


MODELS = {   # name -> (factory, uses k-means features)
    "mean": (lambda: DummyRegressor(strategy="mean"), False),
    "rule_p25": (RuleP25, False),
    "ridge": (lambda: make_pipeline(StandardScaler(), Ridge(alpha=10)), False),
    "rf": (_rf, False),
    "rf_km": (_rf, True),
    "hgb": (lambda: HistGradientBoostingRegressor(learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                                  early_stopping=True, max_iter=600, random_state=SEED), False),
    "mlp": (_mlp, False),
    "mlp_km": (_mlp, True),
}
UPLOAD = ("mlp",)   # per-model files uploaded to Zindi live in submissions/; all others in submissions/all_models/
NOT_SAVED = ("rf", "rf_km")   # forests are hundreds of MB: scored and submitted, but no weights saved (not for predict.py)


def cache_key(X, Xt):
    """Fingerprint of everything the cached features depend on: features.py and the train/test windows."""
    h = hashlib.sha1(Path(Fe.__file__).read_bytes())
    for a in (X, Xt):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def main():
    C.OUT_DIR.mkdir(exist_ok=True)
    (C.SUB_DIR / "all_models").mkdir(parents=True, exist_ok=True)
    C.MODELS_DIR.mkdir(exist_ok=True)
    with np.load(C.OUT_DIR / "train_sim.npz") as d:
        X, y, site, site_name, ptype, snr = (d[k] for k in ("X", "y", "site", "site_name", "ptype", "snr"))
    ids, Xt = C.load_test()

    cache, key, Fb = C.OUT_DIR / "base_features.npz", cache_key(X, Xt), None
    if cache.exists():                                  # reused only if features.py and the data are unchanged
        with np.load(cache) as z:
            if "key" in z.files and str(z["key"]) == key:
                Fb, Fb_t = z["train"], z["test"]
    if Fb is None:
        t = time.time()
        Fb, Fb_t = Fe.base_features(X), Fe.base_features(Xt)
        np.savez_compressed(cache, train=Fb, test=Fb_t, key=key)
        log(f"base features {Fb.shape} in {time.time() - t:.0f}s")

    oof = {m: np.zeros(len(y)) for m in MODELS}
    rows = []
    for fold, (tr, va) in enumerate(GroupKFold(5).split(Fb, y, groups=site)):
        held = sorted(set(site_name[va]))
        log(f"fold {fold}: train {len(tr)} / val {len(va)} | held-out sites {held}")
        kf = Fe.KMeansFeatures(seed=SEED).fit(X[tr])                # refit inside the fold: no leakage
        A_base, B_base = Fb[tr], Fb[va]
        A_km, B_km = np.hstack([A_base, kf.transform(X[tr])]), np.hstack([B_base, kf.transform(X[va])])
        for name, (make, use_km) in MODELS.items():
            A, B = (A_km, B_km) if use_km else (A_base, B_base)
            t0 = time.time(); m = make().fit(A, y[tr]); fit_s = time.time() - t0
            t0 = time.time(); p = np.clip(m.predict(B), 0, 1); pred_s = time.time() - t0
            del m
            oof[name][va] = p
            scores = C.metrics(y[va], p)
            rows.append({"model": name, "fold": fold, "held_out": "+".join(held), **scores,
                         "fit_s": fit_s, "predict_s": pred_s})
            log(f"  {name:<9} 1-RMSE {scores['score_1_minus_rmse']:.4f}  fit {fit_s:.0f}s")
    folds = pd.DataFrame(rows)
    folds.to_csv(C.OUT_DIR / "cv_folds.csv", index=False)

    res = []
    for name in MODELS:
        f = folds[folds.model == name]
        res.append({"model": name, **C.metrics(y, oof[name]),
                    "fold_std_score": f.score_1_minus_rmse.std(), "fit_s_per_fold": f.fit_s.mean(),
                    "predict_s_per_fold": f.predict_s.mean()})
    res = pd.DataFrame(res).sort_values("score_1_minus_rmse", ascending=False)
    res.to_csv(C.OUT_DIR / "cv_results.csv", index=False)
    np.savez_compressed(C.OUT_DIR / "oof.npz", y=y, site=site, site_name=site_name, ptype=ptype, snr=snr, **oof)
    log("pooled OOF results:\n" + res.round(4).to_string(index=False))

    # ---- final fit on all synthetic data, predict Test.csv, write one submission per model ----
    kf = Fe.KMeansFeatures(seed=SEED).fit(X)
    A_km, B_km = np.hstack([Fb, kf.transform(X)]), np.hstack([Fb_t, kf.transform(Xt)])
    joblib.dump(kf, C.MODELS_DIR / "kmeans.joblib")             # needed by predict.py for *_km models
    test_preds, final_times = {}, {}
    for name, (make, use_km) in MODELS.items():
        A, B = (A_km, B_km) if use_km else (Fb, Fb_t)
        t0 = time.time(); m = make().fit(A, y); final_times[name] = time.time() - t0
        if name not in NOT_SAVED:
            joblib.dump(m, C.MODELS_DIR / f"{name}.joblib")
        p = test_preds[name] = np.clip(m.predict(B), 0, 1)
        del m
        C.write_submission(ids, p, (C.SUB_DIR if name in UPLOAD else C.SUB_DIR / "all_models") / f"sub_{name}.csv")
        log(f"final {name:<9} fit {final_times[name]:.0f}s  test mean {p.mean():.3f}")
    np.savez_compressed(C.OUT_DIR / "test_preds.npz", ids=ids, **test_preds)
    json.dump(final_times, open(C.OUT_DIR / "final_fit_seconds.json", "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()

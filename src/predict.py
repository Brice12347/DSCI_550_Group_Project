"""Inference only: Test.csv -> submission, using the saved weights in models/ (no training, no fitting on test).

Usage: python src/predict.py [--model mlp+mlp_km] [--out submissions/sub_from_weights.csv]
Default model is the best blend recorded in out/blend_cv.json. Only fixed per-window transformations
(features.py) are applied to the test windows.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import features as Fe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(C.SUB_DIR / "sub_from_weights.csv"))
    a = ap.parse_args()
    name = a.model or json.load(open(C.OUT_DIR / "blend_cv.json"))["best"]
    parts = name.split("+")

    t0 = time.time()
    ids, Xt = C.load_test()
    Fb = Fe.base_features(Xt)
    kf = joblib.load(C.MODELS_DIR / "kmeans.joblib") if any(p.endswith("_km") for p in parts) else None
    K = kf.transform(Xt) if kf is not None else None
    preds = []
    for p in parts:
        m = joblib.load(C.MODELS_DIR / f"{p}.joblib")
        A = np.hstack([Fb, K]) if p.endswith("_km") else Fb
        preds.append(np.clip(m.predict(A), 0, 1))
    share = np.clip(np.mean(preds, axis=0), 0, 1)

    sample = pd.read_csv(C.DATA_DIR / "sample_submission.csv", dtype={"ID": str})
    sub = sample[["ID"]].merge(pd.DataFrame({"ID": ids, "share_added_vessel": share}), on="ID", how="left")
    sub["score_added_vessel"] = sub["share_added_vessel"]
    vals = sub[["share_added_vessel", "score_added_vessel"]].to_numpy()
    assert len(sub) == 1500 and np.isfinite(vals).all() and ((vals >= 0) & (vals <= 1)).all()
    sub.to_csv(a.out, index=False)
    print(f"wrote {a.out} ({name}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

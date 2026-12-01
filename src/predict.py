"""Inference only: Test.csv -> submission, using the saved weights in models/ (no training, no fitting on test).

Usage: python src/predict.py [--model mlp+mlp_km] [--out submissions/all_models/sub_from_weights.csv]
Default model is the best blend recorded in out/blend_cv.json. Only fixed per-window transformations
(features.py) are applied to the test windows. Random-forest weights are not saved, so blends containing
rf / rf_km cannot be reproduced here.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np

import common as C
import features as Fe
from train import MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(C.SUB_DIR / "all_models" / "sub_from_weights.csv"))
    a = ap.parse_args()
    name = a.model or json.load(open(C.OUT_DIR / "blend_cv.json"))["best"]
    parts = name.split("+")

    t0 = time.time()
    ids, Xt = C.load_test()
    Fb = Fe.base_features(Xt)
    K = joblib.load(C.MODELS_DIR / "kmeans.joblib").transform(Xt) if any(MODELS[p][1] for p in parts) else None
    preds = []
    for p in parts:
        m = joblib.load(C.MODELS_DIR / f"{p}.joblib")
        preds.append(np.clip(m.predict(np.hstack([Fb, K]) if MODELS[p][1] else Fb), 0, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    C.write_submission(ids, np.mean(preds, axis=0), a.out)
    print(f"wrote {a.out} ({name}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

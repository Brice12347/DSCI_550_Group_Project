"""Equal-weight blends evaluated on the pooled out-of-fold predictions; best one saved as sub_final_blend.csv.

The best blend is chosen on the same OOF predictions it is scored on, so its CV score is slightly optimistic.
Only models whose weights train.py saves are candidates (rf / rf_km are not saved), so predict.py can always
rebuild the chosen blend from models/.
"""
import itertools
import json

import numpy as np

import common as C
from train import NOT_SAVED

CANDIDATES = [m for m in ("ridge", "rf", "rf_km", "hgb", "mlp", "mlp_km") if m not in NOT_SAVED]
TOP = 10


def main():
    with np.load(C.OUT_DIR / "oof.npz") as o:
        y = o["y"]
        oof = {m: o[m] for m in CANDIDATES}               # read each array once, not per combination
    with np.load(C.OUT_DIR / "test_preds.npz", allow_pickle=True) as t:
        ids, test = t["ids"], {m: t[m] for m in CANDIDATES}

    results = {}
    for r in (2, 3, 4):
        for combo in itertools.combinations(CANDIDATES, r):
            results["+".join(combo)] = C.metrics(y, np.mean([oof[m] for m in combo], axis=0))
    ranked = sorted(results.items(), key=lambda kv: -kv[1]["score_1_minus_rmse"])
    for name, m in ranked[:TOP]:
        print(f"{m['score_1_minus_rmse']:.4f}  {name}")
    best = ranked[0][0]
    json.dump({"best": best, "best_metrics": results[best], "top10": dict(ranked[:TOP])},
              open(C.OUT_DIR / "blend_cv.json", "w"), indent=1)

    share = C.blend_mean(test, best)
    C.write_submission(ids, share, C.SUB_DIR / "sub_final_blend.csv")
    print(f"saved {C.SUB_DIR.name}/sub_final_blend.csv  (blend: {best})")


if __name__ == "__main__":
    main()

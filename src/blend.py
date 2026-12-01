"""Equal-weight blends evaluated on the pooled out-of-fold predictions; best one saved as sub_final_blend.csv.

The best blend is chosen on the same OOF predictions it is scored on, so its CV score is slightly optimistic.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from train import metrics  # noqa: E402

CANDIDATES = ["ridge", "rf", "rf_km", "hgb", "mlp", "mlp_km"]


def main():
    o = np.load(C.OUT_DIR / "oof.npz")
    t = np.load(C.OUT_DIR / "test_preds.npz", allow_pickle=True)
    y = o["y"]
    results = {}
    for r in (2, 3, 4):
        for combo in itertools.combinations(CANDIDATES, r):
            p = np.mean([o[m] for m in combo], axis=0)
            results["+".join(combo)] = metrics(y, p)
    ranked = sorted(results.items(), key=lambda kv: -kv[1]["score_1_minus_rmse"])
    for name, m in ranked[:8]:
        print(f"{m['score_1_minus_rmse']:.4f}  {name}")
    best = ranked[0][0]
    json.dump({"best": best, "best_metrics": results[best], "top10": dict(ranked[:10])},
              open(C.OUT_DIR / "blend_cv.json", "w"), indent=1)

    p = np.clip(np.mean([t[m] for m in best.split("+")], axis=0), 0, 1)
    sample = pd.read_csv(C.DATA_DIR / "sample_submission.csv", dtype={"ID": str})
    sub = sample[["ID"]].merge(pd.DataFrame({"ID": t["ids"], "share_added_vessel": p}), on="ID", how="left")
    sub["score_added_vessel"] = sub["share_added_vessel"]
    assert len(sub) == 1500 and sub.notna().all().all() and sub.iloc[:, 1:].apply(lambda c: c.between(0, 1)).all().all()
    sub.to_csv(C.SUB_DIR / "sub_final_blend.csv", index=False)
    print("saved submissions/sub_final_blend.csv  (blend:", best, ")")


if __name__ == "__main__":
    main()

"""Step A3: cut background windows from every site and save out/windows.npz."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def main():
    C.OUT_DIR.mkdir(exist_ok=True)
    parts = []
    print(f"{'site':<18}{'rows':>9}{'windows':>9}{'with NaN min':>14}")
    for f in C.site_files():
        df = C.load_site(f)
        w = C.cut_windows(df)
        name = df["site_name"].iloc[0]
        if w is None:
            print(f"{name:<18}{len(df):>9}{0:>9}")
            continue
        w["site_name"] = np.full(len(w["X"]), name)
        n_nan = int(np.isnan(w["X"]).any(axis=(1, 2)).sum())
        print(f"{name:<18}{len(df):>9}{len(w['X']):>9}{n_nan:>14}")
        parts.append(w)
    allw = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(C.OUT_DIR / "windows.npz", **allw)
    print("total windows:", len(allw["X"]), "| shape", allw["X"].shape)


if __name__ == "__main__":
    main()

"""Build a library of real vessel-passage band-power time series from VTUAD audio (optional experiment).

Source: VTUAD v1.3.x, Zenodo doi:10.5281/zenodo.23037895, CC BY 4.0 (Ocean Networks Canada hydrophone data).
Files used: vtuad_wav_{pilotvessel,rescue,sailing,tanker}.zip + metadata.csv (downloaded separately; not in repo).

Conversion follows the organisers' starter-notebook method: non-overlapping 2 s segments, mean removed, Hann
periodogram, power integrated over each of the 25 deci-decade bands. We KEEP the 2 s resolution (30 segments per
minute) so the simulator can place, stretch and minute-average a passage itself. Units are uncalibrated digital
power; absolute level is discarded later by SNR scaling.

Usage: python src/vtuad_library.py /path/to/vtuad_data
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import periodogram

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SEG_S = 2
CLASSES = {"pilotvessel": 1, "rescue": 1, "sailing": 1, "tanker": 2}      # 1 = small craft, 2 = large ship
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(C.N_BAND))


def segment_band_power(x, fs):
    """1-D audio -> (n_segments, 25) mean-square band power per 2 s segment."""
    n = int(SEG_S * fs)
    k = len(x) // n
    seg = np.asarray(x[: k * n], np.float64).reshape(k, n)
    f, psd = periodogram(seg, fs=fs, window="hann", detrend="constant", scaling="density", axis=1)
    df = f[1] - f[0]
    out = np.full((k, C.N_BAND), np.nan)
    for b, c in enumerate(CENTRES):
        lo, hi = c / 10 ** 0.05, c * 10 ** 0.05
        sel = (f >= lo) & (f < hi)
        if hi <= fs / 2 and sel.any():
            out[:, b] = psd[:, sel].sum(axis=1) * df
    return out


def main(data_dir):
    data_dir = Path(data_dir)
    passages, kinds, names = [], [], []
    for cls, kind in CLASSES.items():
        with zipfile.ZipFile(data_dir / f"vtuad_wav_{cls}.zip") as z:
            for info in z.infolist():
                fs, x = wavfile.read(io.BytesIO(z.read(info)))
                if x.ndim > 1:
                    x = x[:, 0]
                x = x.astype(np.float64)
                P = segment_band_power(x, fs)
                ok = np.isfinite(P).all() and (P > 0).all()
                print(f"{cls:<12}{info.filename:<10} fs={fs} dtype={x.dtype} {len(x) / fs / 60:5.1f} min "
                      f"segments={len(P)} finite_positive={ok}")
                if ok:
                    passages.append(P.astype(np.float32)); kinds.append(kind); names.append(f"{cls}/{info.filename}")
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.ROOT / "out" / "vtuad_passages.npz", kind=np.array(kinds), names=np.array(names),
                        **{f"p{i}": p for i, p in enumerate(passages)})
    print(f"saved {len(passages)} passages ({sum(len(p) for p in passages) * SEG_S / 60:.0f} min)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "Downloads" / "vtuad_data")

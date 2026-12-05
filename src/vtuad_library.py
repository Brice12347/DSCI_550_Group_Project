"""Build a library of real vessel-passage band-power time series from VTUAD audio (optional experiment).

Source: VTUAD v1.3.x, Zenodo doi:10.5281/zenodo.23037895, CC BY 4.0 (Ocean Networks Canada hydrophone data).
Files used: metadata.csv plus EITHER vtuad_strict_wav_vessel.zip (all 509 vessel clips; join the .partNN files with
`cat`) OR, as a smaller fallback, vtuad_wav_{pilotvessel,rescue,sailing,tanker}.zip. Downloaded separately; not in repo.

Conversion follows the organisers' starter-notebook method: non-overlapping 2 s segments, mean removed, Hann
periodogram, power integrated over each of the 25 deci-decade bands. We KEEP the 2 s resolution (30 segments per
minute) so the simulator can place, stretch and minute-average a passage itself. Units are uncalibrated digital
power; absolute level is discarded later by SNR scaling.

Usage: python src/vtuad_library.py /path/to/vtuad_data
"""
import csv
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import periodogram

import common as C

SEG_S = 2
CLASSES = {"pilotvessel": 1, "rescue": 1, "sailing": 1, "tanker": 2}      # fallback zips: 1 = small craft, 2 = large ship
LARGE = {"cargo", "tanker", "dredger", "passengership"}                    # full set: these labels = large ship (2)
SMALL = {"tug", "fishing", "pleasurecraft", "sailing", "rescue", "pilotvessel", "other"}   # these labels = small craft (1)
KNOWN = LARGE | SMALL                                                      # other labels (e.g. background) are skipped
FULL_ZIP = "vtuad_strict_wav_vessel.zip"
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(C.N_BAND))   # exact band centres (C.FREQ holds the rounded nominal labels)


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


def _convert(args):
    """Worker: read one wav from a zip, return (name, kind, band-power series or None)."""
    zip_path, member, name, kind = args
    with zipfile.ZipFile(zip_path) as z:
        fs, x = wavfile.read(io.BytesIO(z.read(member)))
    if x.ndim > 1:
        x = x[:, 0]
    P = segment_band_power(x, fs)
    ok = len(P) > 0 and np.isfinite(P).all() and (P > 0).all()
    return name, kind, (P.astype(np.float32) if ok else None), len(x) / fs / 60


def _jobs(data_dir):
    full = data_dir / FULL_ZIP
    if not full.exists():                                       # fallback: the four small per-class zips
        print(f"WARNING: {full} not found; falling back to the 4 small class zips (17 clips)", flush=True)
        for cls, kind in CLASSES.items():
            zp = data_dir / f"vtuad_wav_{cls}.zip"
            with zipfile.ZipFile(zp) as z:
                for info in z.infolist():
                    yield zp, info.filename, f"{cls}/{info.filename}", kind
        return
    with open(data_dir / "metadata.csv", newline="") as f:
        meta = {Path(r["path"]).name: r["label"] for r in csv.DictReader(f) if r["path"].startswith("./vessel/")}
    with zipfile.ZipFile(full) as z:
        for member in z.namelist():
            label = meta.get(Path(member).name)
            if label in KNOWN:
                yield full, member, f"{label}/{Path(member).name}", 2 if label in LARGE else 1


def main(data_dir):
    data_dir = Path(data_dir)
    passages, kinds, names, dropped = [], [], [], 0
    source = "full strict zip" if (data_dir / FULL_ZIP).exists() else "fallback: 4 small class zips"
    with ProcessPoolExecutor() as ex:
        for name, kind, P, minutes in ex.map(_convert, list(_jobs(data_dir))):
            print(f"{name:<24} kind={kind} {minutes:5.1f} min usable={P is not None}", flush=True)
            if P is not None:
                passages.append(P); kinds.append(kind); names.append(name)
            else:
                dropped += 1                                    # non-finite/zero power or too short
    C.BASE_OUT.mkdir(exist_ok=True)
    np.savez_compressed(C.BASE_OUT / "vtuad_passages.npz", kind=np.array(kinds), names=np.array(names), source=source,
                        **{f"p{i}": p for i, p in enumerate(passages)})
    print(f"source: {source}; dropped {dropped} unusable clips")
    print(f"saved {len(passages)} passages ({sum(len(p) for p in passages) * SEG_S / 60:.0f} min, "
          f"{sum(k == 2 for k in kinds)} large / {sum(k == 1 for k in kinds)} small)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "Downloads" / "vtuad_data")

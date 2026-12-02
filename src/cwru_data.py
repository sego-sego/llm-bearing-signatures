"""CWRU 12 kHz drive-end data, 1-s segments.

Expected layout (as in github.com/XiongMeijing/CWRU-1/Data):
  <data_dir>/Normal/Normal_{0..3}.mat     (sampled at 48 kHz -> decimated by 4)
  <data_dir>/12k_DE/{IR,B}{007,014,021}_{0..3}.mat, OR{007,014,021}@{3,6,12}_{0..3}.mat
The 0.028" faults are excluded (no outer-race records, different test campaign).
Segments are cached to <cache_dir>/cwru_segments.npz on first use.
"""
import os, re
import numpy as np

FS, SEG = 12000, 12000
GEOM = {"n": 9, "d": 0.3126, "D": 1.537, "alpha_deg": 0.0}          # SKF 6205-2RS JEM
GEOM_PLACEBO = {"n": 12, "d": 0.25, "D": 1.20, "alpha_deg": 0.0}     # deliberately wrong bearing
NOMINAL_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}


def _load(path):
    import scipy.io as sio
    m = sio.loadmat(path)
    x = m[[k for k in m if k.endswith("DE_time")][0]].ravel().astype(float)
    r = [k for k in m if k.endswith("RPM")]
    return x, (float(np.ravel(m[r[0]])[0]) if r else None)


def segments(data_dir, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, "cwru_segments.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        meta = {k: z["m_" + k] for k in ("file", "cls", "size", "pos", "load", "rpm")}
        return z["X"], meta
    from scipy.signal import decimate
    X, meta = [], {k: [] for k in ("file", "cls", "size", "pos", "load", "rpm")}

    def add(x, fn, cls, size, pos, load, rpm):
        for j in range(len(x) // SEG):
            X.append(x[j * SEG:(j + 1) * SEG])
            for k, v in zip(meta, (fn, cls, size, pos, load, rpm)):
                meta[k].append(v)
    for fn in sorted(os.listdir(os.path.join(data_dir, "Normal"))):
        x, rpm = _load(os.path.join(data_dir, "Normal", fn))
        load = int(re.search(r"_(\d)\.mat", fn).group(1))
        add(decimate(x, 4, ftype="fir", zero_phase=True), fn, "N", 0, "", load, rpm or NOMINAL_RPM[load])
    for fn in sorted(os.listdir(os.path.join(data_dir, "12k_DE"))):
        m = re.match(r"(IR|OR|B)(\d{3})(@\d+)?_(\d)\.mat", fn)
        if not m or m.group(2) == "028":
            continue
        x, rpm = _load(os.path.join(data_dir, "12k_DE", fn))
        load = int(m.group(4))
        add(x, fn, m.group(1), int(m.group(2)), (m.group(3) or "").strip("@"), load, rpm or NOMINAL_RPM[load])
    X = np.array(X)
    meta = {k: np.array(v) for k, v in meta.items()}
    np.savez_compressed(cache, X=X, **{"m_" + k: v for k, v in meta.items()})
    return X, meta

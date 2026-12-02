"""Neutral signal-processing toolbox offered to the compiler in the toolbox arm.

Purpose: separate *what* the rules prescribe (the diagnostic knowledge) from *how well* a
model can implement standard operations. The toolbox therefore contains generic, correctly
implemented building blocks, including ones that serve competing strategies (no filtering,
a band chosen by the caller anywhere in the spectrum, a band chosen by energy, a band chosen
by spectral kurtosis). It contains no fault frequencies, no thresholds and no decision logic.

All functions accept 1-D numpy arrays, never raise on finite input of length >= 4096 and
return finite values.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert

_EPS = 1e-15


# ----------------------------------------------------------------- filters
def _clip_band(fs, lo, hi):
    nyq = fs / 2.0
    lo = float(min(max(lo, 1.0), nyq * 0.98))
    hi = float(min(max(hi, lo * 1.05 + 1.0), nyq * 0.99))
    return lo, hi


def bandpass(x, fs, lo, hi, order=4):
    """Zero-phase Butterworth band-pass between lo and hi (Hz); edges are clipped to (0, fs/2)."""
    lo, hi = _clip_band(fs, lo, hi)
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(x, float))


def highpass(x, fs, fc, order=4):
    """Zero-phase Butterworth high-pass with cut-off fc (Hz)."""
    fc = float(min(max(fc, 1.0), fs / 2.0 * 0.98))
    sos = butter(order, fc, btype="high", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(x, float))


def lowpass(x, fs, fc, order=4):
    """Zero-phase Butterworth low-pass with cut-off fc (Hz)."""
    fc = float(min(max(fc, 1.0), fs / 2.0 * 0.98))
    sos = butter(order, fc, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(x, float))


def cepstral_prewhiten(x):
    """Cepstral pre-whitening: inverse FFT of X/|X| (flattens the spectrum, removes
    deterministic tonal components, keeps impulsive content)."""
    X = np.fft.fft(np.asarray(x, float) - np.mean(x))
    return np.real(np.fft.ifft(X / (np.abs(X) + _EPS)))


# ----------------------------------------------------------------- spectra
def spectrum(x, fs):
    """One-sided amplitude spectrum with a Hann window. Returns (f, A)."""
    x = np.asarray(x, float) - np.mean(x)
    A = np.abs(np.fft.rfft(x * np.hanning(len(x)))) * 2.0 / len(x)
    return np.fft.rfftfreq(len(x), 1.0 / fs), A


def envelope(x, fs, band=None):
    """Squared envelope |analytic signal|^2 (mean removed). If band=(lo, hi) is given, the
    signal is band-pass filtered first; band=None uses the whole signal."""
    y = np.asarray(x, float) - np.mean(x)
    if band is not None:
        y = bandpass(y, fs, band[0], band[1])
    e = np.abs(hilbert(y)) ** 2
    return e - np.mean(e)


def envelope_spectrum(x, fs, band=None, prewhiten=False):
    """Spectrum of the squared envelope. Optional cepstral pre-whitening before filtering.
    Returns (f, S)."""
    y = cepstral_prewhiten(x) if prewhiten else np.asarray(x, float)
    return spectrum(envelope(y, fs, band), fs)


def cepstrum(x):
    """Real cepstrum. Returns (quefrency in samples, c)."""
    X = np.fft.rfft(np.asarray(x, float) - np.mean(x))
    c = np.fft.irfft(np.log(np.abs(X) + _EPS))
    return np.arange(len(c)), c


# ----------------------------------------------------------------- band selection
def kurtogram_band(x, fs, max_level=5, min_width=None):
    """Band with the largest spectral kurtosis, searched over a dyadic filter bank
    (levels 1..max_level, i.e. bands of width fs/2 / 2^level). Spectral kurtosis of a band is
    the kurtosis of its complex envelope, E|c|^4 / (E|c|^2)^2 - 2.
    min_width (Hz), if given, excludes bands narrower than that. Note: the envelope of a band
    of width W contains modulation frequencies up to about W/2 only.
    Returns (lo, hi, sk)."""
    x = np.asarray(x, float) - np.mean(x)
    nyq = fs / 2.0
    best = (nyq / 2.0, nyq * 0.99, -np.inf)
    for level in range(1, max_level + 1):
        w = nyq / 2 ** level
        if min_width is not None and w < min_width:
            break
        for i in range(2 ** level):
            lo, hi = i * w, (i + 1) * w
            if hi <= 2.0:
                continue
            c = hilbert(bandpass(x, fs, max(lo, 1.0), hi))
            p2 = np.mean(np.abs(c) ** 2)
            sk = np.mean(np.abs(c) ** 4) / (p2 ** 2 + _EPS) - 2.0
            if np.isfinite(sk) and sk > best[2]:
                best = (max(lo, 1.0), hi, float(sk))
    return best


def max_energy_band(x, fs, width, f_min=0.0):
    """Band [lo, lo+width] above f_min that contains the most spectral energy.
    Returns (lo, hi)."""
    f, A = spectrum(x, fs)
    df = f[1] - f[0]
    n = max(1, int(round(width / df)))
    e = np.convolve(A ** 2, np.ones(n), mode="valid")
    start = int(np.searchsorted(f, f_min))
    if start >= len(e):
        start = 0
    k = start + int(np.argmax(e[start:]))
    return float(f[k]), float(f[k] + width)


# ----------------------------------------------------------------- line measurements
def line_amplitude(f, S, f0, tol=0.02):
    """Largest value of S within f0*(1 +- tol). Returns (amplitude, frequency found)."""
    f0 = float(f0)
    m = (f >= f0 * (1 - tol)) & (f <= f0 * (1 + tol))
    if f0 <= 0 or not np.any(m):
        return 0.0, f0
    k = int(np.argmax(np.where(m, S, -np.inf)))
    return float(S[k]), float(f[k])


def line_snr(f, S, f0, tol=0.02, bg_hz=8.0):
    """Prominence of a line: largest value within f0*(1 +- tol) divided by the median of S in
    a local background band of +- bg_hz around it (the search window excluded).
    Returns (ratio >= 0, frequency found)."""
    f0 = float(f0)
    a, fk = line_amplitude(f, S, f0, tol)
    half = f0 * tol
    bg = (np.abs(f - f0) <= bg_hz + half) & (np.abs(f - f0) > half)
    ref = float(np.median(S[bg])) if np.any(bg) else float(np.median(S))
    return float(a / (ref + _EPS)), fk


def harmonic_snr(f, S, f0, n_harm=3, tol=0.02, bg_hz=8.0):
    """Mean log line-prominence of harmonics k*f0, k = 1..n_harm (natural log)."""
    vals = [np.log(max(line_snr(f, S, k * f0, tol, bg_hz)[0], 1e-12)) for k in range(1, n_harm + 1)]
    return float(np.mean(vals))


def sideband_snr(f, S, fc, spacing, n_harm=3, tol_hz=1.0, bg_hz=4.0):
    """Mean log prominence of sidebands at k*fc +- spacing, k = 1..n_harm, each located
    around the line actually found near k*fc (tolerance 2 %); tol_hz is the search
    half-width for each sideband."""
    vals = []
    for k in range(1, n_harm + 1):
        _, fk = line_snr(f, S, k * fc)
        for s in (-spacing, spacing):
            t = fk + s
            if t <= 0:
                continue
            r, _ = line_snr(f, S, t, tol=tol_hz / max(t, 1e-9), bg_hz=bg_hz)
            vals.append(np.log(max(r, 1e-12)))
    return float(np.mean(vals)) if vals else 0.0


# ----------------------------------------------------------------- time-domain statistics
def rms(x):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(np.asarray(x, float)))))


def kurtosis(x):
    """Pearson kurtosis (3 for a Gaussian)."""
    x = np.asarray(x, float) - np.mean(x)
    return float(np.mean(x ** 4) / (np.mean(x ** 2) ** 2 + _EPS))


def crest_factor(x):
    """Peak absolute value divided by RMS."""
    x = np.asarray(x, float)
    return float(np.max(np.abs(x)) / (rms(x) + _EPS))


__all__ = ["bandpass", "highpass", "lowpass", "cepstral_prewhiten", "spectrum", "envelope",
           "envelope_spectrum", "cepstrum", "kurtogram_band", "max_energy_band", "line_amplitude",
           "line_snr", "harmonic_snr", "sideband_snr", "rms", "kurtosis", "crest_factor"]

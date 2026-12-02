import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    env_band_width = 3 * (3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"])
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=env_band_width)
    env_band = (lo, hi)
    env_spectrum = tb.envelope_spectrum(x, fs, band=env_band, prewhiten=True)
    f, S = env_spectrum

    # rule R1
    or_harmonic_snr = tb.harmonic_snr(f, S, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    or_sideband_snr = tb.sideband_snr(f, S, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    or_score = or_harmonic_snr + or_sideband_snr if np.isfinite(or_harmonic_snr) and np.isfinite(or_sideband_snr) else -np.inf

    # rule R2
    ir_harmonic_snr = tb.harmonic_snr(f, S, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    ir_sideband_snr = tb.sideband_snr(f, S, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    ir_score = ir_harmonic_snr + ir_sideband_snr if np.isfinite(ir_harmonic_snr) and np.isfinite(ir_sideband_snr) else -np.inf

    # rule R3
    b_harmonic_snr = tb.harmonic_snr(f, S, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    b_sideband_snr = tb.sideband_snr(f, S, ff["BSF"], spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    b_score = b_harmonic_snr + b_sideband_snr if np.isfinite(b_harmonic_snr) and np.isfinite(b_sideband_snr) else -np.inf

    return {"OR": or_score, "IR": ir_score, "B": b_score}

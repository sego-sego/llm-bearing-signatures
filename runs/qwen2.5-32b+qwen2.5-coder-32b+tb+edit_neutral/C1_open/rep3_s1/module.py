import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    env_spectrum, _ = tb.envelope_spectrum(x, fs, prewhiten=True)
    lo, hi, _ = tb.kurtogram_band(x, fs, min_width=1.0)
    env = tb.envelope(x, fs, band=(lo, hi))

    # rule R1
    f0 = ff["BPFO"]
    or_harmonic_snr = tb.harmonic_snr(env_spectrum[0], env_spectrum[1], f0, tol=0.02)
    or_sideband_snr = tb.sideband_snr(env_spectrum[0], env_spectrum[1], f0, ff["fr"], tol_hz=1.0)

    # rule R2
    f0 = ff["BPFI"]
    ir_harmonic_snr = tb.harmonic_snr(env_spectrum[0], env_spectrum[1], f0, tol=0.02)
    ir_sideband_snr = tb.sideband_snr(env_spectrum[0], env_spectrum[1], f0, ff["fr"], tol_hz=1.0)

    # rule R3
    f0 = ff["BSF"]
    b_harmonic_snr = tb.harmonic_snr(env_spectrum[0], env_spectrum[1], f0, tol=0.02)
    b_sideband_snr = tb.sideband_snr(env_spectrum[0], env_spectrum[1], f0, ff["FTF"], tol_hz=1.0)

    # Calculate scores
    OR_score = (or_harmonic_snr + or_sideband_snr) / 2 if or_harmonic_snr is not None and or_sideband_snr is not None else 0.0
    IR_score = (ir_harmonic_snr + ir_sideband_snr) / 2 if ir_harmonic_snr is not None and ir_sideband_snr is not None else 0.0
    B_score = (b_harmonic_snr + b_sideband_snr) / 2 if b_harmonic_snr is not None and b_sideband_snr is not None else 0.0

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

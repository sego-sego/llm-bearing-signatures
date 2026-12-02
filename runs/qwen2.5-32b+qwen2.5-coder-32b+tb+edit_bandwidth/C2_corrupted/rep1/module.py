import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Demodulate the signal using a high-frequency resonance near the accelerometer's natural resonance
    # Generate the envelope spectrum using the Hilbert transform
    # Apply spectral kurtosis analysis to identify appropriate frequency bands for demodulation
    # Constraint on the demodulation band: its width must be at least three times the highest envelope frequency that the rules analyse
    max_bpfo_bpfi = max(ff["BPFO"], ff["BPFI"])
    max_bsf = 2 * ff["BSF"]
    required_bandwidth = 3 * (3 * max(max_bpfo_bpfi, max_bsf) + ff["fr"])
    lo, hi, sk = tb.kurtogram_band(x, fs, min_width=required_bandwidth)
    env_spec = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)
    f, S = env_spec

    # rule R1
    OR_score = tb.harmonic_snr(f, S, ff["BPFO"], tol=0.02) + tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], tol_hz=1.0, bg_hz=4.0)
    OR_score = np.nan_to_num(OR_score, nan=0.0)

    # rule R2
    IR_score = tb.harmonic_snr(f, S, ff["BPFI"], tol=0.02) + tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], tol_hz=1.0, bg_hz=4.0)
    IR_score = np.nan_to_num(IR_score, nan=0.0)

    # rule R3
    B_score = tb.harmonic_snr(f, S, ff["BSF"], tol=0.02) + tb.sideband_snr(f, S, ff["BSF"], ff["FTF"], tol_hz=1.0, bg_hz=4.0)
    B_score = np.nan_to_num(B_score, nan=0.0)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

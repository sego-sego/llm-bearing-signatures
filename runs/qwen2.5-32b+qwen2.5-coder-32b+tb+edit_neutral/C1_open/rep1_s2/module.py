import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Demodulate the signal using a high-frequency resonance near the accelerometer's natural resonance
    # Generate the envelope spectrum using the Hilbert transform
    # Apply spectral kurtosis to identify appropriate frequency bands for demodulation
    # Documentation requirement: not implemented here, but required per rule

    # rule R1
    f, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)
    OR_score = tb.harmonic_snr(f, S_env, ff["BPFO"], tol=0.02) + tb.sideband_snr(f, S_env, ff["BPFO"], ff["fr"], tol_hz=0.02 * ff["BPFO"])

    # rule R2
    IR_score = tb.harmonic_snr(f, S_env, ff["BPFI"], tol=0.02) + tb.sideband_snr(f, S_env, ff["BPFI"], ff["fr"], tol_hz=0.02 * ff["BPFI"])

    # rule R3
    B_score = tb.harmonic_snr(f, S_env, ff["BSF"], n_harm=3, tol=0.02) + tb.harmonic_snr(f, S_env, 2*ff["BSF"], n_harm=1, tol=0.02) + tb.sideband_snr(f, S_env, ff["BSF"], ff["FTF"], tol_hz=0.02 * ff["BSF"])

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

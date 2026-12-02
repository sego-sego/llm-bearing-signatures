import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Demodulate the signal using a high-frequency resonance near the accelerometer's natural resonance
    # Generate the envelope spectrum using the Hilbert transform
    # Apply spectral kurtosis to identify appropriate frequency bands for demodulation
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=3 * (3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]))
    
    # Constraint on the demodulation band
    f, S = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)
    
    # rule R1
    OR_harmonic_snr = tb.harmonic_snr(f, S, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    OR_sideband_snr = tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = OR_harmonic_snr + OR_sideband_snr  # rule R1
    
    # rule R2
    IR_harmonic_snr = tb.harmonic_snr(f, S, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    IR_sideband_snr = tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = IR_harmonic_snr + IR_sideband_snr  # rule R2
    
    # rule R3
    B_harmonic_snr = tb.harmonic_snr(f, S, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    B_2BSF_snr = tb.line_snr(f, S, 2*ff["BSF"], tol=0.02, bg_hz=8.0)[0]
    B_sideband_snr = tb.sideband_snr(f, S, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = B_harmonic_snr + B_2BSF_snr + B_sideband_snr  # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

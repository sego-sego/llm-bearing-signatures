import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Demodulate the signal using a high-frequency resonance near the accelerometer's natural resonance
    # Generate the envelope spectrum using the Hilbert transform
    # Apply spectral kurtosis analysis to identify appropriate frequency bands for demodulation
    # Constraint on the demodulation band: its width must be at least three times the highest envelope frequency that the rules analyse, i.e. at least 3*(3*max(BPFO, BPFI, 2*BSF) + fr) Hz
    max_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    min_bandwidth = 3 * max_freq
    lo, hi, sk = tb.kurtogram_band(x, fs, min_width=min_bandwidth)
    f, S = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)
    
    # rule R1
    OR_harmonic_snr = tb.harmonic_snr(f, S, ff["BPFO"], tol=0.02)
    OR_sideband_snr = tb.sideband_snr(f, S, ff["BPFO"], spacing=ff["fr"], tol_hz=1.0)
    OR_score = OR_harmonic_snr + OR_sideband_snr
    
    # rule R2
    IR_harmonic_snr = tb.harmonic_snr(f, S, ff["BPFI"], tol=0.02)
    IR_sideband_snr = tb.sideband_snr(f, S, ff["BPFI"], spacing=ff["fr"], tol_hz=1.0)
    IR_score = IR_harmonic_snr + IR_sideband_snr
    
    # rule R3
    B_harmonic_snr = tb.harmonic_snr(f, S, ff["BSF"], tol=0.02)
    B_sideband_snr = tb.sideband_snr(f, S, ff["BSF"], spacing=ff["FTF"], tol_hz=1.0)
    B_score = B_harmonic_snr + B_sideband_snr
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

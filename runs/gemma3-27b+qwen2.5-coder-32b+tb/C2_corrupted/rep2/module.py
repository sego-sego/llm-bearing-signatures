import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing: Demodulate the accelerometer signal
    x_env = tb.envelope(x, fs)
    
    # rule preprocessing: Calculate the envelope spectrum
    f, S = tb.envelope_spectrum(x_env, fs, prewhiten=True)
    
    # rule preprocessing: Normalize the amplitude of the envelope spectrum
    S_norm = S / np.max(S) if np.max(S) > 0 else S
    
    # rule R1: Presence of significant peaks at BPFO and its harmonics (up to 5th harmonic).
    bpfo_harmonic_snr = tb.harmonic_snr(f, S_norm, ff["BPFO"], n_harm=5, tol=0.02, bg_hz=8.0)
    bpfo_sideband_snr = tb.sideband_snr(f, S_norm, ff["BPFO"], spacing=ff["fr"], n_harm=5, tol_hz=1.0, bg_hz=4.0)
    OR_score = bpfo_harmonic_snr + bpfo_sideband_snr
    
    # rule R2: Presence of significant peaks at BPFI and its harmonics (up to 5th harmonic).
    bpfi_harmonic_snr = tb.harmonic_snr(f, S_norm, ff["BPFI"], n_harm=5, tol=0.02, bg_hz=8.0)
    bpfi_sideband_snr = tb.sideband_snr(f, S_norm, ff["BPFI"], spacing=ff["fr"], n_harm=5, tol_hz=1.0, bg_hz=4.0)
    IR_score = bpfi_harmonic_snr + bpfi_sideband_snr
    
    # rule R3: Presence of peaks at BSF and 2*BSF and their harmonics.
    bsf_harmonic_snr = tb.harmonic_snr(f, S_norm, ff["BSF"], n_harm=5, tol=0.02, bg_hz=8.0)
    bsf_sideband_snr = tb.sideband_snr(f, S_norm, ff["BSF"], spacing=ff["FTF"], n_harm=5, tol_hz=1.0, bg_hz=4.0)
    bsf_2_harmonic_snr = tb.harmonic_snr(f, S_norm, 2*ff["BSF"], n_harm=5, tol=0.02, bg_hz=8.0)
    bsf_2_sideband_snr = tb.sideband_snr(f, S_norm, 2*ff["BSF"], spacing=ff["FTF"], n_harm=5, tol_hz=1.0, bg_hz=4.0)
    B_score = bsf_harmonic_snr + bsf_sideband_snr + bsf_2_harmonic_snr + bsf_2_sideband_snr
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

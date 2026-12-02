import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Bandpass filter the accelerometer signal
    x_filtered = tb.bandpass(x, fs, 10, fs/2 - 10)  # rule preprocessing step 1
    
    # Calculate the envelope spectrum
    f, S = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)  # rule preprocessing step 2
    
    # Normalize the envelope spectrum amplitudes
    S /= np.max(S)  # rule preprocessing step 3
    
    # rule R1
    OR_score = tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], n_harm=5, tol_hz=0.02 * ff["BPFO"], bg_hz=8.0)  # rule R1
    
    # rule R2
    IR_score = tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], n_harm=5, tol_hz=0.02 * ff["BPFI"], bg_hz=8.0)  # rule R2
    
    # rule R3
    B1_score = tb.sideband_snr(f, S, ff["BSF"], ff["FTF"], n_harm=5, tol_hz=0.02 * ff["BSF"], bg_hz=8.0)  # rule R3
    
    # rule R4
    B2_score, _ = tb.line_snr(f, S, 2 * ff["BSF"], tol=0.02, bg_hz=8.0)  # rule R4
    
    # Combine scores for ball faults
    B_score = B1_score + B2_score
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

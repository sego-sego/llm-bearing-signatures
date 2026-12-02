import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_filtered = tb.bandpass(x, fs, 10, fs/2 - 10)  # Apply high-frequency resonance band-pass filtering
    envelope = tb.envelope(x_filtered, fs)  # Perform envelope detection using high-frequency carrier signal
    f, S = tb.envelope_spectrum(envelope, fs, prewhiten=True)  # Calculate envelope spectrum with prewhitening
    
    # rule R1
    BPFO = ff["BPFO"]
    OR_score = tb.sideband_snr(f, S, BPFO, ff["fr"], n_harm=3, tol_hz=int(0.02 * BPFO), bg_hz=4.0)  # Outer race fault score
    
    # rule R2
    BPFI = ff["BPFI"]
    IR_score = tb.sideband_snr(f, S, BPFI, ff["fr"], n_harm=3, tol_hz=int(0.02 * BPFI), bg_hz=4.0)  # Inner race fault score
    
    # rule R3
    BSF = ff["BSF"]
    B_score = tb.sideband_snr(f, S, 2*BSF, ff["FTF"], n_harm=3, tol_hz=int(0.02 * 2*BSF), bg_hz=4.0)  # Ball fault score
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

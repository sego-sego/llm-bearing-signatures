import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing step 1
    x_filtered = tb.bandpass(x, fs, 100, 5000)  # Typical high-frequency resonance range
    
    # rule preprocessing step 2
    env_spectrum = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)
    f, S = env_spectrum
    
    # rule R1
    BPFO = ff["BPFO"]
    OR_score = tb.sideband_snr(f, S, BPFO, ff["fr"], n_harm=3, tol_hz=BPFO*0.02, bg_hz=8.0)
    
    # rule R2
    BPFI = ff["BPFI"]
    IR_score = tb.sideband_snr(f, S, BPFI, ff["fr"], n_harm=3, tol_hz=BPFI*0.02, bg_hz=8.0)
    
    # rule R3
    BSF = ff["BSF"]
    B_score = tb.sideband_snr(f, S, 2*BSF, ff["FTF"], n_harm=3, tol_hz=2*BSF*0.02, bg_hz=8.0)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

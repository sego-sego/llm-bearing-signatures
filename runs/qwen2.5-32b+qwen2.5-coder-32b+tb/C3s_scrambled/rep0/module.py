import numpy as np
import scipy.signal as signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    lo = min(ff["BPFO"], ff["BPFI"], ff["BSF"], ff["FTF"]) - 2 * ff["fr"]
    hi = max(ff["BPFO"], ff["BPFI"], ff["BSF"], ff["FTF"]) + 2 * ff["fr"]
    x_filtered = tb.bandpass(x, fs, lo, hi)
    f, S = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)
    
    # rule R1
    OR_score = tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFO"], bg_hz=8.0)
    
    # rule R2
    IR_score = tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFI"], bg_hz=8.0)
    
    # rule R3
    B_score = tb.sideband_snr(f, S, ff["BSF"], ff["FTF"], n_harm=2, tol_hz=0.02 * ff["BSF"], bg_hz=8.0)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

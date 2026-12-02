import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing: band-pass filtering using spectral kurtosis
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=2.0)
    x_bp = tb.bandpass(x, fs, lo, hi, order=4)
    
    # rule preprocessing: envelope spectrum using Hilbert transform
    f, S = tb.envelope_spectrum(x_bp, fs, prewhiten=True)
    
    # rule R1: harmonics k*BPFO, k=1..3, sidebands spaced by fr
    fr = ff["fr"]
    BPFO = ff["BPFO"]
    OR_score = tb.sideband_snr(f, S, BPFO, fr, n_harm=3, tol_hz=0.02*BPFO, bg_hz=8.0)
    OR_score = np.exp(OR_score) if OR_score > 0 else 0.0
    
    # rule R2: harmonics k*BPFI, k=1..3, sidebands spaced by fr
    BPFI = ff["BPFI"]
    IR_score = tb.sideband_snr(f, S, BPFI, fr, n_harm=3, tol_hz=0.02*BPFI, bg_hz=8.0)
    IR_score = np.exp(IR_score) if IR_score > 0 else 0.0
    
    # rule R3: harmonics k*BSF, k=1..3, sidebands spaced by FTF
    FTF = ff["FTF"]
    BSF = ff["BSF"]
    B_score = tb.sideband_snr(f, S, BSF, FTF, n_harm=3, tol_hz=0.02*BSF, bg_hz=8.0)
    B_score = np.exp(B_score) if B_score > 0 else 0.0
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

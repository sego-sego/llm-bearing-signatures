import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing: Resample signal to constant angular increments.
    # rule preprocessing: Apply a bandpass filter.
    # rule preprocessing: Calculate the envelope spectrum.
    f, S = tb.envelope_spectrum(x, fs, prewhiten=True)
    
    # rule R1: Presence of spectral lines at BPFO and its harmonics (up to 5th harmonic).
    # rule R1: Sidebands spaced by shaft rotation frequency (fr).
    OR_score = tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], n_harm=5, tol_hz=0.02 * ff["BPFO"], bg_hz=8.0)
    
    # rule R2: Presence of spectral lines at BPFI and its harmonics (up to 5th harmonic).
    # rule R2: Sidebands spaced by shaft rotation frequency (fr).
    IR_score = tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], n_harm=5, tol_hz=0.02 * ff["BPFI"], bg_hz=8.0)
    
    # rule R3: Presence of spectral lines at BSF and its harmonics (up to 5th harmonic).
    # rule R3: Sidebands spaced by fundamental train frequency (FTF).
    B_score_1 = tb.sideband_snr(f, S, ff["BSF"], ff["FTF"], n_harm=5, tol_hz=0.02 * ff["BSF"], bg_hz=8.0)
    
    # rule R4: Presence of spectral lines at 2*BSF.
    # rule R4: No modulation.
    B_score_2 = tb.line_snr(f, S, 2*ff["BSF"], tol=0.02, bg_hz=8.0)[0]
    
    # Combine scores for rolling element faults
    B_score = max(B_score_1, B_score_2)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing: Apply high-frequency resonance band-pass filtering
    x_filtered = tb.bandpass(x, fs, 0.5 * ff["BPFO"], 2 * ff["BPFO"], order=4)
    
    # rule preprocessing: Perform envelope detection using high-frequency carrier signal
    env_spectrum = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)
    f, S = env_spectrum
    
    # rule R1: Outer Race fault
    OR_snr = tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFO"], bg_hz=4.0)
    OR_score = np.exp(OR_snr) if OR_snr > 0 else 0.0
    
    # rule R2: Inner Race fault
    IR_snr = tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFI"], bg_hz=4.0)
    IR_score = np.exp(IR_snr) if IR_snr > 0 else 0.0
    
    # rule R3: Ball fault
    B_snr = tb.sideband_snr(f, S, 2 * ff["BSF"], ff["FTF"], n_harm=3, tol_hz=0.02 * 2 * ff["BSF"], bg_hz=4.0)
    B_score = np.exp(B_snr) if B_snr > 0 else 0.0
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

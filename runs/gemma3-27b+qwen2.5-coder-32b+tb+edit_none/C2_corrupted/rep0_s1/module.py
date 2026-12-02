import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to constant angular increments (not implemented, assume constant speed)
    # Demodulate high-frequency resonance
    # Compute envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)
    
    # rule R1
    f0 = ff["BPFO"]
    n_harm = 5
    tol = 0.02
    bg_hz = 8.0
    snr_BPFO = tb.harmonic_snr(f_env, S_env, f0, n_harm=n_harm, tol=tol, bg_hz=bg_hz)
    OR_score = max(0, snr_BPFO - np.log(3))
    
    # rule R2
    f0 = ff["BPFI"]
    snr_BPFI = tb.harmonic_snr(f_env, S_env, f0, n_harm=n_harm, tol=tol, bg_hz=bg_hz)
    IR_score = max(0, snr_BPFI - np.log(3))
    
    # rule R3
    f0 = ff["BSF"]
    n_harm = 4
    spacing = ff["FTF"]
    snr_BSF = tb.sideband_snr(f_env, S_env, f0, spacing, n_harm=n_harm, tol_hz=fs/len(x), bg_hz=bg_hz)
    B_score = max(0, snr_BSF - np.log(2.5))
    
    # rule R4
    f0 = ff["fr"]
    spacing = ff["BPFO"]
    f, S = tb.spectrum(x, fs)
    snr_sidebands = tb.sideband_snr(f, S, f0, spacing, n_harm=n_harm, tol_hz=fs/len(x), bg_hz=bg_hz)
    OR_score += max(0, snr_sidebands - np.log(2))
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

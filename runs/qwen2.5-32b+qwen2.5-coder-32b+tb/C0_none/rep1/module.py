import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing: Band-pass filter around characteristic frequencies
    f0 = max(ff.values())
    lo, hi = f0 / 2, 3 * f0
    x_filtered = tb.bandpass(x, fs, lo, hi)
    
    # Preprocessing: Envelope detection
    env = tb.envelope(x_filtered, fs)
    
    # Rule R1: Outer Race (OR) fault evidence
    f_env, S_env = tb.envelope_spectrum(env, fs, prewhiten=True)
    BPFO = ff["BPFO"]
    OR_score = tb.sideband_snr(f_env, S_env, BPFO, ff["fr"], n_harm=3, tol_hz=0.02 * BPFO, bg_hz=8.0)
    OR_score = np.exp(OR_score) - 1 if np.isfinite(OR_score) else 0
    
    # Rule R2: Inner Race (IR) fault evidence
    BPFI = ff["BPFI"]
    IR_score = tb.sideband_snr(f_env, S_env, BPFI, ff["fr"], n_harm=3, tol_hz=0.02 * BPFI, bg_hz=8.0)
    IR_score = np.exp(IR_score) - 1 if np.isfinite(IR_score) else 0
    
    # Rule R3: Ball fault evidence in spectrum
    f_spec, S_spec = tb.spectrum(x_filtered, fs)
    BSF = ff["BSF"]
    BSF_score = tb.harmonic_snr(f_spec, S_spec, BSF, n_harm=3, tol=0.01, bg_hz=4.0)
    BSF_score = np.exp(BSF_score) - 1 if np.isfinite(BSF_score) else 0
    
    # Rule R4: Ball fault evidence in cepstrum
    ceps = tb.cepstrum(tb.cepstral_prewhiten(x_filtered))[1]
    BSF_double = 2 * BSF
    BSF_double_score = tb.line_snr(np.arange(len(ceps)), ceps, BSF_double / fs, tol=0.01, bg_hz=4.0)
    BSF_double_score = BSF_double_score[0] if np.isfinite(BSF_double_score[0]) else 0
    
    # Aggregate scores for Ball faults
    B_score = max(BSF_score, BSF_double_score)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

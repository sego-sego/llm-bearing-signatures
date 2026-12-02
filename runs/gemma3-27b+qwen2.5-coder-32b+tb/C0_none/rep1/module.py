import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_filtered = tb.bandpass(x, fs, 10, fs/2)  # rule preprocessing: Filter signal
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)  # rule preprocessing: Compute envelope spectrum
    
    # rule R1
    bpfo = ff["BPFO"]
    bpfo_idx = np.argmin(np.abs(f_env - bpfo))
    max_env = np.max(S_env[np.isin(f_env, np.arange(bpfo, fs/2, bpfo), invert=True)])
    amp_1x_bpfo = S_env[bpfo_idx]
    score_or_env = amp_1x_bpfo / max_env if max_env > 0 else 0  # rule R1
    
    # rule R2
    fr = ff["fr"]
    sidebands = [fr + bpfo, fr - bpfo, fr + 2*bpfo, fr - 2*bpfo]
    sidebands_indices = [np.argmin(np.abs(f_env - sb)) for sb in sidebands]
    avg_bg = np.median(S_env)
    score_or_sidebands = np.mean([S_env[i] / avg_bg for i in sidebands_indices]) if avg_bg > 0 else 0  # rule R2
    
    # rule R3
    bpfi = ff["BPFI"]
    bpfi_idx = np.argmin(np.abs(f_env - bpfi))
    max_env = np.max(S_env[np.isin(f_env, np.arange(bpfi, fs/2, bpfi), invert=True)])
    amp_1x_bpfi = S_env[bpfi_idx]
    score_ir_env = amp_1x_bpfi / max_env if max_env > 0 else 0  # rule R3
    
    # rule R4
    sidebands = [fr + bpfi, fr - bpfi, fr + 2*bpfi, fr - 2*bpfi]
    sidebands_indices = [np.argmin(np.abs(f_env - sb)) for sb in sidebands]
    avg_bg = np.median(S_env)
    score_ir_sidebands = np.mean([S_env[i] / avg_bg for i in sidebands_indices]) if avg_bg > 0 else 0  # rule R4
    
    # rule R5
    bsf = ff["BSF"]
    bsf_idx = np.argmin(np.abs(f_env - bsf))
    max_env = np.max(S_env[np.isin(f_env, np.arange(bsf, fs/2, bsf), invert=True)])
    amp_1x_bsf = S_env[bsf_idx]
    score_b_env = amp_1x_bsf / max_env if max_env > 0 else 0  # rule R5
    
    # rule R6
    f, S = tb.spectrum(x_filtered, fs)
    bsf_2x = 2 * ff["BSF"]
    bsf_2x_idx = np.argmin(np.abs(f - bsf_2x))
    avg_bg = np.median(S)
    score_b_2x = S[bsf_2x_idx] / avg_bg if avg_bg > 0 else 0  # rule R6
    
    return {"OR": score_or_env + score_or_sidebands, "IR": score_ir_env + score_ir_sidebands, "B": score_b_env + score_b_2x}

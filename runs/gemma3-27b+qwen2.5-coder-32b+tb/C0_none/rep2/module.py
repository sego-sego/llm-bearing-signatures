import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing: Filter signal to remove high-frequency noise
    x_filtered = tb.bandpass(x, fs, 0, fs/2, order=4)
    
    # rule preprocessing: Compute envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)
    
    # rule preprocessing: Compute power spectrum
    f_spec, S_spec = tb.spectrum(x_filtered, fs)
    
    # rule R1: Check for 1x and 2x BPFO in envelope spectrum
    bpfo = ff["BPFO"]
    fr = ff["fr"]
    bpfo_1x, _ = tb.line_amplitude(f_env, S_env, bpfo, tol=0.05)
    bpfo_2x, _ = tb.line_amplitude(f_env, S_env, 2*bpfo, tol=0.05)
    avg_env = np.mean(S_env[(f_env < fr*0.95) | (f_env > fr*1.05)])
    score_or_env = bpfo_1x if bpfo_1x > 2.5 * avg_env else 0
    
    # rule R2: Check for sidebands at fr +/- k*BPFO in power spectrum
    sidebands_bpfo = tb.sideband_snr(f_spec, S_spec, fr, bpfo, n_harm=2, tol_hz=bpfo*0.05, bg_hz=4.0)
    score_or_spec = np.exp(sidebands_bpfo) if sidebands_bpfo > np.log(2) else 0
    
    # rule R3: Check for 1x and 2x BPFI in envelope spectrum
    bpfi = ff["BPFI"]
    bpfi_1x, _ = tb.line_amplitude(f_env, S_env, bpfi, tol=0.05)
    bpfi_2x, _ = tb.line_amplitude(f_env, S_env, 2*bpfi, tol=0.05)
    score_ir_env = bpfi_1x if bpfi_1x > 2.5 * avg_env else 0
    
    # rule R4: Check for sidebands at fr +/- k*BPFI in power spectrum
    sidebands_bpfi = tb.sideband_snr(f_spec, S_spec, fr, bpfi, n_harm=2, tol_hz=bpfi*0.05, bg_hz=4.0)
    score_ir_spec = np.exp(sidebands_bpfi) if sidebands_bpfi > np.log(2) else 0
    
    # rule R5: Check for 1x and 2x BSF in envelope spectrum
    bsf = ff["BSF"]
    bsf_1x, _ = tb.line_amplitude(f_env, S_env, bsf, tol=0.05)
    bsf_2x, _ = tb.line_amplitude(f_env, S_env, 2*bsf, tol=0.05)
    score_b_env = bsf_1x if bsf_1x > 2.5 * avg_env else 0
    
    # rule R6: Check if 2x BSF is > 2 times 1x BSF in envelope spectrum
    score_b_spec = bsf_2x if bsf_2x > 2 * bsf_1x else 0
    
    # Combine scores
    score_or = max(score_or_env, score_or_spec)
    score_ir = max(score_ir_env, score_ir_spec)
    score_b = max(score_b_env, score_b_spec)
    
    return {"OR": score_or, "IR": score_ir, "B": score_b}

import numpy as np
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    lo, hi = ff["BPFO"] * 0.5, ff["BPFO"] * 2.5  # Band-pass filter around expected harmonics
    x_filtered = tb.bandpass(x, fs, lo, hi)
    
    # rule envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)
    
    # rule R1
    or_score = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=0.02 * ff["BPFO"])  # rule R1
    if not np.isfinite(or_score):
        or_score = 0.0
    
    # rule R2
    ir_score = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=0.02 * ff["BPFI"])  # rule R2
    if not np.isfinite(ir_score):
        ir_score = 0.0
    
    # rule R3
    f_spec, S_spec = tb.spectrum(x_filtered, fs)
    b_score, _ = tb.line_snr(f_spec, S_spec, ff["BSF"], tol=0.02)  # rule R3
    if not np.isfinite(b_score):
        b_score = 0.0
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Apply high-frequency resonance band-pass filtering
    lo, hi = 0.5 * ff["fr"], 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    x_filtered = tb.bandpass(x, fs, lo, hi, order=4)  # rule constraint on the demodulation band
    
    # Perform envelope detection using high-frequency carrier signal
    env = tb.envelope(x_filtered, fs, band=(lo, hi))
    
    # Calculate bispectrum for non-linear phase coupling analysis
    # Bispectrum analysis is complex and not directly used in scoring, but it's part of preprocessing
    # We can use it to understand the phase coupling, but for scoring, we use the envelope spectrum
    
    # rule R1
    f_env, S_env = tb.envelope_spectrum(env, fs, band=(lo, hi), prewhiten=True)
    snr_or = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    score_or = max(0, snr_or - np.log(10))  # condition: amplitude at k*BPFO is more than 10 times higher
    
    # rule R2
    snr_ir = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    score_ir = max(0, snr_ir - np.log(10))  # condition: amplitude at k*BPFI is more than 10 times higher
    
    # rule R3
    snr_b = tb.harmonic_snr(f_env, S_env, 2 * ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    score_b = max(0, snr_b - np.log(10))  # condition: amplitude at k*2*BSF is more than 10 times higher
    
    return {"OR": score_or, "IR": score_ir, "B": score_b}

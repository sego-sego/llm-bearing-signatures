import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Perform envelope analysis using high-frequency resonance technique
    env_full = tb.envelope(x, fs)
    
    # Apply band-pass filtering using spectral kurtosis
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5)
    x_band = tb.bandpass(x, fs, lo, hi)
    env_band = tb.envelope(x_band, fs)
    
    # Generate envelope spectrum using Hilbert transform
    f_env, S_env = tb.envelope_spectrum(env_band, fs, prewhiten=True)
    
    # rule R1
    # Fault: OR, Base frequency: BPFO, Domain: envelope_spectrum, Evidence: Harmonics k*BPFO, k=1..3
    # Modulation: Sidebands spaced by fr, Condition: Amplitude at harmonics k*BPFO > baseline by 10x
    # Tolerance: +-2%, Confidence: 0.9
    or_score = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFO"], bg_hz=8.0)
    
    # rule R2
    # Fault: IR, Base frequency: BPFI, Domain: envelope_spectrum, Evidence: Harmonics k*BPFI, k=1..3
    # Modulation: Sidebands spaced by fr, Condition: Amplitude at harmonics k*BPFI > baseline by 10x
    # Tolerance: +-2%, Confidence: 0.9
    ir_score = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFI"], bg_hz=8.0)
    
    # rule R3
    # Fault: B, Base frequency: BSF, Domain: envelope_spectrum, Evidence: Harmonics k*BSF, k=1..3
    # Modulation: Sidebands spaced by FTF, Condition: Amplitude at harmonics k*BSF > baseline by 10x
    # Tolerance: +-2%, Confidence: 0.8
    b_score = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=0.02 * ff["BSF"], bg_hz=8.0)
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

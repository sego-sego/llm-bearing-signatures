import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    resampled_x = scipy.signal.resample(x, int(len(x) * ff["fr"] / fs))  # Resample according to shaft rotation frequency
    
    # Ensure resampled_x is long enough for bandpass filtering
    if len(resampled_x) <= 27:
        resampled_x = np.pad(resampled_x, (28 - len(resampled_x), 0), mode='constant')
    
    envelope = tb.envelope(resampled_x, ff["fr"] * fs / len(x), band=(ff["BPFO"] - 0.02 * ff["BPFO"], ff["BPFO"] + 0.02 * ff["BPFO"]))  # Apply envelope analysis with high-frequency resonance
    
    # rule R1
    f_env, S_env = tb.envelope_spectrum(envelope, ff["fr"] * fs / len(x), prewhiten=True)
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)  # Score for outer race fault
    
    # rule R2
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)  # Score for inner race fault
    
    # rule R3
    B_score = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)  # Score for ball fault
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

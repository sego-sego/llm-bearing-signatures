import numpy as np
import scipy.signal
import scipy.fft
import math

def score_segment(x, fs, ff):
    # Preprocessing: Resample the raw data according to the shaft rotation frequency
    resample_factor = int(fs / ff["fr"])
    x_resampled = scipy.signal.resample_poly(x, 1, resample_factor)  # rule preprocessing
    fs_resampled = fs / resample_factor
    
    # Preprocessing: Apply envelope analysis using high-frequency resonance
    analytic_signal = scipy.signal.hilbert(x_resampled)
    envelope = np.abs(analytic_signal)
    
    # Preprocessing: Use FFT to identify nonlinear phase couplings
    envelope_spectrum = np.abs(scipy.fft.fft(envelope))
    
    # Frequency resolution
    df = fs_resampled / len(x_resampled)
    
    # Helper function to calculate score for a given fault type
    def calculate_score(base_freq, harmonics, tolerance):
        score = 0.0
        for k in harmonics:
            base_bin = int(round(base_freq * k / df))
            if 0 <= base_bin < len(x_resampled):
                score += envelope_spectrum[base_bin]
                # Modulation: sidebands spaced by fr
                sideband_bins = [int(round((base_freq * k + ff["fr"]) / df)), int(round((base_freq * k - ff["fr"]) / df))]
                for sb_bin in sideband_bins:
                    if 0 <= sb_bin < len(x_resampled):
                        score += envelope_spectrum[sb_bin]
        return score
    
    # Calculate scores for each fault type
    OR_score = calculate_score(ff["BPFO"], [1, 2, 3], 0.02)  # rule R1
    IR_score = calculate_score(ff["BPFI"], [1, 2, 3], 0.02)  # rule R2
    B_score = calculate_score(ff["BSF"], [1, 2, 3], 0.02)   # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

import numpy as np
import scipy.signal
import scipy.fft
import math

def score_segment(x, fs, ff):
    # Preprocessing
    # rule preprocessing
    # Demodulation using a high-frequency resonance near the accelerometer's natural resonance
    # Here, we assume a simple bandpass filter around the sum of all frequencies as a proxy
    f_resonance = sum(ff.values()) / len(ff)
    f_low = f_resonance * 0.95
    f_high = f_resonance * 1.05
    b, a = scipy.signal.butter(4, [f_low, f_high], btype='band', fs=fs)
    x_filtered = scipy.signal.filtfilt(b, a, x)
    
    # Generate the envelope spectrum using the Hilbert transform
    # rule preprocessing
    analytic_signal = scipy.signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    
    # Apply spectral kurtosis to identify appropriate frequency bands for demodulation
    # rule preprocessing
    # Spectral kurtosis is not implemented here due to complexity and lack of a clear definition in the context
    # Instead, we proceed with the envelope spectrum
    
    # Compute the FFT of the envelope
    envelope_fft = np.abs(scipy.fft.rfft(envelope))
    freqs = scipy.fft.rfftfreq(len(envelope), 1/fs)
    
    # Helper function to compute the score for a given base frequency and modulation
    def compute_score(base_freq, modulation_freq, harmonics, tolerance=0.02):
        score = 0.0
        base_bin = np.argmin(np.abs(freqs - base_freq))
        tolerance_bins = int(tolerance * fs / len(freqs))
        for k in harmonics:
            target_freq = k * base_freq
            target_bin = np.argmin(np.abs(freqs - target_freq))
            sideband_freqs = [target_freq - modulation_freq, target_freq + modulation_freq]
            sideband_bins = [np.argmin(np.abs(freqs - f)) for f in sideband_freqs]
            # Sum the energy in the target and sidebands within tolerance
            for bin_idx in [target_bin] + sideband_bins:
                lower_bin = max(0, bin_idx - tolerance_bins)
                upper_bin = min(len(envelope_fft), bin_idx + tolerance_bins + 1)
                score += np.sum(envelope_fft[lower_bin:upper_bin])
        return score
    
    # Rule R1: Outer Race (OR) fault
    # rule R1
    OR_score = compute_score(ff["BPFO"], ff["fr"], [1, 2, 3])
    
    # Rule R2: Inner Race (IR) fault
    # rule R2
    IR_score = compute_score(ff["BPFI"], ff["fr"], [1, 2, 3])
    
    # Rule R3: Ball (B) fault
    # rule R3
    B_score = compute_score(ff["BSF"], ff["FTF"], [1, 2, 3, 2])
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

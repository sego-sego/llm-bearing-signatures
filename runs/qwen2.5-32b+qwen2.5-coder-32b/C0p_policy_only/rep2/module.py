import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq

def score_segment(x, fs, ff):
    # rule preprocessing: Apply band-pass filter to isolate frequency band of interest
    lowcut = 0.1  # Assuming a reasonable lowcut frequency
    highcut = 2000  # Assuming a reasonable highcut frequency
    b, a = butter(4, [lowcut, highcut], btype='band', fs=fs)
    x_filtered = filtfilt(b, a, x)
    
    # rule preprocessing: Compute envelope spectrum
    analytic_signal = hilbert(x_filtered)
    amplitude_envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(rfft(amplitude_envelope))
    freqs = rfftfreq(len(x), 1/fs)
    
    # rule preprocessing: Compute time-domain statistics
    mean_amplitude = np.mean(amplitude_envelope)
    std_amplitude = np.std(amplitude_envelope)
    
    def harmonic_score(base_freq, harmonics, tolerance=0.02):
        base_bin = int(round(base_freq / (fs / len(x))))
        score = 0.0
        for k in harmonics:
            target_freq = k * base_freq
            target_bin = int(round(target_freq / (fs / len(x))))
            tolerance_bin = int(round(tolerance * len(x) * base_freq / fs))
            for bin_index in range(max(0, target_bin - tolerance_bin), min(len(freqs), target_bin + tolerance_bin + 1)):
                if envelope_spectrum[bin_index] > 2 * mean_amplitude:
                    score += envelope_spectrum[bin_index] - 2 * mean_amplitude
        return score
    
    # rule R1: Outer Race Fault
    OR_score = harmonic_score(ff["BPFO"], [1, 2, 3])
    
    # rule R2: Inner Race Fault
    IR_score = harmonic_score(ff["BPFI"], [1, 2, 3])
    
    # rule R3: Ball Fault
    B_score = harmonic_score(ff["BSF"], [1, 2, 3])
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

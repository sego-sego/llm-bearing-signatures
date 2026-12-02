import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq

def score_segment(x, fs, ff):
    # rule preprocessing
    nyquist = 0.5 * fs
    lowcut = 1.0  # Assuming a lowcut frequency of 1 Hz for preprocessing
    highcut = 1000.0  # Assuming a highcut frequency of 1000 Hz for preprocessing
    b, a = butter(4, [lowcut / nyquist, highcut / nyquist], btype='band')
    x_filtered = filtfilt(b, a, x)
    
    rms_value = np.sqrt(np.mean(x_filtered**2))  # rule preprocessing
    
    analytic_signal = np.abs(hilbert(x_filtered))
    envelope_spectrum = np.abs(rfft(analytic_signal))
    freqs = rfftfreq(len(x), 1/fs)  # rule preprocessing
    
    def score_fault(base_freq, harmonics, domain, modulation=None):
        score = 0.0
        base_bin = int(round(base_freq / (fs / len(x))))
        tolerance = 0.02 * base_freq  # rule tolerance
        
        for harmonic in harmonics:
            target_freq = harmonic * base_freq
            target_bin = int(round(target_freq / (fs / len(x))))
            lower_bin = max(0, int(round((target_freq - tolerance) / (fs / len(x)))))
            upper_bin = min(len(freqs) - 1, int(round((target_freq + tolerance) / (fs / len(x)))))
            
            if domain == "envelope_spectrum":
                amplitude = np.max(envelope_spectrum[lower_bin:upper_bin + 1])
            elif domain == "spectrum":
                spectrum = np.abs(rfft(x_filtered))
                sidebands = [int(round((ff["fr"] + k * base_freq) / (fs / len(x)))) for k in [-1, 1]]
                sidebands = [sb for sb in sidebands if 0 <= sb < len(freqs)]
                amplitude = np.max([spectrum[sb] for sb in sidebands])
            else:
                amplitude = 0.0
            
            if modulation == "fr":
                condition = amplitude > 2 * rms_value  # rule condition
            else:
                condition = amplitude > 3 * rms_value  # rule condition
            
            if condition:
                score += 1.0
        
        return score
    
    OR_score = score_fault(ff["BPFO"], [1, 2, 3], "envelope_spectrum") + \
               score_fault(ff["BPFO"], [1], "spectrum", modulation="fr")  # rule R1, R4
    IR_score = score_fault(ff["BPFI"], [1, 2, 3], "envelope_spectrum") + \
               score_fault(ff["BPFI"], [1], "spectrum", modulation="fr")  # rule R2, R5
    B_score = score_fault(ff["BSF"], [1, 2, 3, 4], "envelope_spectrum")  # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

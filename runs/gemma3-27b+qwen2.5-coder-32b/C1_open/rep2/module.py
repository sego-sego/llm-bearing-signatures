import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq

def score_segment(x, fs, ff):
    # rule preprocessing step 1
    x = np.interp(np.linspace(0, len(x) - 1, len(x)), np.arange(len(x)), x)
    
    # rule preprocessing step 2
    lowcut = ff["BPFO"] / 2
    highcut = 5 * ff["BPFO"]
    b, a = butter(4, [lowcut, highcut], btype='band', fs=fs)
    x = filtfilt(b, a, x)
    
    # rule preprocessing step 3
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_fft = rfft(envelope)
    freqs = rfftfreq(len(x), 1/fs)
    
    def score_fault(base_freq, modulation_freq=None, harmonics=5, threshold=3, tolerance=0.02):
        score = 0
        base_index = np.argmin(np.abs(freqs - base_freq))
        baseline = np.mean(np.abs(envelope_fft[:base_index]))
        for h in range(1, harmonics + 1):
            target_freq = h * base_freq
            target_index = np.argmin(np.abs(freqs - target_freq))
            if modulation_freq:
                sideband_indices = [
                    np.argmin(np.abs(freqs - (target_freq + modulation_freq))),
                    np.argmin(np.abs(freqs - (target_freq - modulation_freq)))
                ]
                sideband_amps = [envelope_fft[i] for i in sideband_indices]
                amp = max(sideband_amps)
            else:
                amp = envelope_fft[target_index]
            if amp > baseline * threshold:
                freq_tolerance = target_freq * tolerance
                freq_band_indices = np.where((freqs >= target_freq - freq_tolerance) & (freqs <= target_freq + freq_tolerance))[0]
                score += np.sum(envelope_fft[freq_band_indices]) / len(freq_band_indices)
        return score
    
    # rule R1
    OR_score = score_fault(ff["BPFO"], ff["fr"])
    # rule R2
    IR_score = score_fault(ff["BPFI"], ff["fr"])
    # rule R3
    B1_score = score_fault(ff["BSF"], ff["FTF"])
    # rule R4
    B2_score = score_fault(2 * ff["BSF"])
    
    B_score = B1_score + B2_score
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

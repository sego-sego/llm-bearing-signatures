import numpy as np
from scipy.signal import butter, filtfilt

def score_segment(x, fs, ff):
    # rule preprocessing
    nyquist = 0.5 * fs
    freqs_of_interest = [ff["BPFO"], ff["BPFI"], ff["BSF"], ff["FTF"]]
    freq_range = max(freqs_of_interest) - min(freqs_of_interest)
    low = max(0, min(freqs_of_interest) - 2 * freq_range)
    high = min(nyquist, max(freqs_of_interest) + 2 * freq_range)
    
    # Ensure low and high are valid bandpass filter frequencies
    if low >= high:
        low = max(0, min(freqs_of_interest) - freq_range)
        high = min(nyquist, max(freqs_of_interest) + freq_range)
    
    if low <= 0:
        low = 0.01
    if high >= nyquist:
        high = nyquist - 0.01
    
    low, high = low / nyquist, high / nyquist
    b, a = butter(4, [low, high], btype='band')
    x_filtered = filtfilt(b, a, x)
    
    # rule envelope spectrum
    analytic_signal = np.abs(np.fft.ifft(np.hstack([np.fft.fft(x_filtered)[:len(x)//2], np.zeros(len(x)//2)])))
    envelope = np.abs(np.fft.fft(analytic_signal))
    envelope_freqs = np.fft.fftfreq(len(envelope), 1/fs)
    envelope = envelope[:len(envelope)//2]
    envelope_freqs = envelope_freqs[:len(envelope_freqs)//2]
    
    def score_fault(base_freq, harmonics, modulation_freq):
        score = 0
        base_bin = int(round(base_freq / fs * len(envelope)))
        modulation_bin = int(round(modulation_freq / fs * len(envelope)))
        tolerance_bin = int(round(0.02 * base_bin))  # rule tolerance
        baseline = np.median(envelope)
        for k in harmonics:
            target_bin = int(round(k * base_freq / fs * len(envelope)))
            for m in [-1, 0, 1]:
                bin_index = target_bin + m * modulation_bin
                if 0 <= bin_index < len(envelope):
                    sideband_value = envelope[bin_index]
                    if sideband_value > 2 * baseline:  # rule condition
                        score += sideband_value
        return score
    
    # rule R1
    OR_score = score_fault(ff["BPFO"], [1, 2, 3], ff["fr"])
    # rule R2
    IR_score = score_fault(ff["BPFI"], [1, 2, 3], ff["fr"])
    # rule R3
    B_score = score_fault(ff["BSF"], [1, 2], ff["FTF"])
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

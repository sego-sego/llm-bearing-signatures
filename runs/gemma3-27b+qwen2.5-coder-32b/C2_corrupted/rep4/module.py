import numpy as np
import scipy.signal
import scipy.fft

def score_segment(x, fs, ff):
    """
    x  : 1-D numpy float array, one accelerometer record (about 1 s)
    fs : sampling rate, Hz (float)
    ff : dict of float, characteristic frequencies of this bearing at this speed, in Hz:
         ff["fr"]   shaft rotation frequency
         ff["FTF"]  fundamental train (cage) frequency
         ff["BPFO"] ball pass frequency, outer race
         ff["BPFI"] ball pass frequency, inner race
         ff["BSF"]  ball spin frequency
    returns dict {"OR": float, "IR": float, "B": float}
        each value is a fault-evidence score; larger means stronger evidence for that fault.
        Scores need not be calibrated: the caller standardises each score against
        healthy-machine records and declares a fault when a standardised score exceeds 3.
    """
    # rule preprocessing
    # Bandpass filter
    lowcut = 10.0  # Standard lowcut frequency, must be > 0 and < fs/2
    highcut = 1000.0  # Standard highcut frequency, must be > 0 and < fs/2
    if highcut >= fs / 2:
        highcut = fs / 2 - 1.0  # Ensure highcut is less than fs/2
    b, a = scipy.signal.butter(4, [lowcut, highcut], btype='band', fs=fs)
    filtered_x = scipy.signal.filtfilt(b, a, x)

    # Envelope detection
    analytic_signal = scipy.signal.hilbert(filtered_x)
    envelope = np.abs(analytic_signal)

    # Power spectrum of the envelope signal
    envelope_fft = scipy.fft.fft(envelope)
    envelope_psd = np.abs(envelope_fft)**2
    freqs = scipy.fft.fftfreq(len(x), 1/fs)

    # Power spectrum of the original signal (baseline)
    baseline_fft = scipy.fft.fft(x)
    baseline_psd = np.abs(baseline_fft)**2

    # rule R1
    def score_fault(base_freq, fault_key, modulation_freq):
        score = 0.0
        harmonics = [1, 2, 3]
        tolerance = 0.02 * base_freq  # +- 2%
        for k in harmonics:
            target_freq = k * base_freq
            idx = np.abs(freqs - target_freq).argmin()
            if np.abs(freqs[idx] - target_freq) <= tolerance:
                sidebands = [modulation_freq * n for n in range(-1, 2)]
                sideband_amps = [baseline_psd[np.abs(freqs - (target_freq + sb)).argmin()] for sb in sidebands]
                median_baseline = np.median(baseline_psd)
                if envelope_psd[idx] >= 3 * median_baseline:
                    score += np.sum(np.array(sideband_amps) >= 2 * np.std(baseline_psd))
        return score

    # rule R1
    OR_score = score_fault(ff["BPFO"], "OR", ff["fr"])  # rule R1
    # rule R2
    IR_score = score_fault(ff["BPFI"], "IR", ff["fr"])  # rule R2
    # rule R3
    B_score = score_fault(ff["BSF"], "B", ff["FTF"])  # rule R3

    # rule R4
    def score_sidebands(base_freq, modulation_freq):
        score = 0.0
        k_values = range(-10, 11)  # Considering sidebands from -10fr to +10fr
        tolerance = 0.02 * base_freq  # +- 2%
        std_baseline = np.std(baseline_psd)
        for k in k_values:
            target_freq = k * modulation_freq + base_freq
            idx = np.abs(freqs - target_freq).argmin()
            if np.abs(freqs[idx] - target_freq) <= tolerance:
                if envelope_psd[idx] >= 2 * std_baseline:
                    score += 1
        return score

    # rule R4
    OR_score += score_sidebands(ff["BPFO"], ff["fr"])  # rule R4

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

import numpy as np
import scipy.signal
import scipy.fft
import math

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
    # rule preprocessing: high-pass filter
    b, a = scipy.signal.butter(4, 10 / (fs / 2), 'high')
    x_filtered = scipy.signal.filtfilt(b, a, x)
    
    # rule preprocessing: RMS value
    rms_value = np.sqrt(np.mean(x_filtered**2))
    
    # rule preprocessing: envelope spectrum
    analytic_signal = scipy.signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)
    f, envelope_spectrum = scipy.signal.periodogram(envelope, fs)
    
    # rule R1: OR fault in envelope spectrum
    def score_fault_in_envelope_spectrum(base_freq, tolerance, harmonics):
        score = 0
        base_bin = int(round(base_freq * len(f) / fs))
        for h in harmonics:
            freq = h * base_freq
            freq_range = (freq * (1 - tolerance), freq * (1 + tolerance))
            bin_range = (int(round(freq_range[0] * len(f) / fs)), int(round(freq_range[1] * len(f) / fs)))
            bin_range = (max(0, bin_range[0]), min(len(f) - 1, bin_range[1]))
            if bin_range[0] < bin_range[1]:
                score += np.max(envelope_spectrum[bin_range[0]:bin_range[1] + 1])
        score /= len(harmonics)
        return score if score > 2 * rms_value else 0
    
    # rule R2: IR fault in envelope spectrum
    # rule R3: B fault in envelope spectrum
    OR_env_score = score_fault_in_envelope_spectrum(ff["BPFO"], 0.02, [1, 2, 3])
    IR_env_score = score_fault_in_envelope_spectrum(ff["BPFI"], 0.02, [1, 2, 3])
    B_env_score = score_fault_in_envelope_spectrum(ff["BSF"], 0.02, [1, 2, 3, 4])
    
    # rule R4: OR fault in spectrum
    # rule R5: IR fault in spectrum
    # rule R6: B fault in spectrum
    f, spectrum = scipy.signal.periodogram(x_filtered, fs)
    
    def score_fault_in_spectrum(base_freq, tolerance, harmonics, multiplier):
        score = 0
        base_bin = int(round(base_freq * len(f) / fs))
        for h in harmonics:
            freq = h * base_freq
            freq_range = (freq * (1 - tolerance), freq * (1 + tolerance))
            bin_range = (int(round(freq_range[0] * len(f) / fs)), int(round(freq_range[1] * len(f) / fs)))
            bin_range = (max(0, bin_range[0]), min(len(f) - 1, bin_range[1]))
            if bin_range[0] < bin_range[1]:
                score += np.sum(spectrum[bin_range[0]:bin_range[1] + 1])
        score /= len(harmonics)
        return score if score > multiplier * np.mean(spectrum) else 0
    
    OR_spec_score = score_fault_in_spectrum(ff["BPFO"], 0.05, [1, 2, 3], 1.5)
    IR_spec_score = score_fault_in_spectrum(ff["BPFI"], 0.05, [1, 2, 3], 1.5)
    B_spec_score = score_fault_in_spectrum(ff["BSF"], 0.05, [1, 2, 3, 4], 1.5)
    
    return {"OR": OR_env_score + OR_spec_score, "IR": IR_env_score + IR_spec_score, "B": B_env_score + B_spec_score}

import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import fft, fftfreq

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
    
    # Preprocessing
    lowcut = max(ff["BPFI"], ff["BPFO"], ff["BSF"]) - 10
    highcut = min(ff["BPFI"], ff["BPFO"], ff["BSF"]) + 10
    if lowcut >= highcut:
        lowcut, highcut = highcut, lowcut  # Ensure lowcut is less than highcut
    y = bandpass_filter(x, fs, lowcut, highcut)  # rule preprocessing
    envelope_spectrum = compute_envelope_spectrum(y)  # rule preprocessing
    
    # Scoring
    OR_score = score_fault(envelope_spectrum, fs, ff["BPFO"], ff["fr"], [1, 2, 3])  # rule R1
    IR_score = score_fault(envelope_spectrum, fs, ff["BPFI"], ff["fr"], [1, 2, 3])  # rule R2
    B_score = score_fault(envelope_spectrum, fs, ff["BSF"], ff["fr"], [1, 2, 3, 2])  # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

def bandpass_filter(data, fs, lowcut, highcut):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(5, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y

def compute_envelope_spectrum(data):
    analytic_signal = hilbert(data)
    envelope = np.abs(analytic_signal)
    return np.abs(fft(envelope))

def score_fault(spectrum, fs, base_freq, modulating_freq, harmonics):
    freqs = fftfreq(len(spectrum), 1/fs)
    scores = []
    for k in harmonics:
        base_idx = np.argmin(np.abs(freqs - k * base_freq))
        mod_idx = np.argmin(np.abs(freqs - modulating_freq))
        sideband_idx = np.argmin(np.abs(freqs - (k * base_freq + modulating_freq)))
        base_amp = spectrum[base_idx]
        sideband_amp = spectrum[sideband_idx]
        score = (sideband_amp - base_amp) / (base_amp + 1e-6)  # Guard against division by zero
        scores.append(score)
    return np.mean(scores)

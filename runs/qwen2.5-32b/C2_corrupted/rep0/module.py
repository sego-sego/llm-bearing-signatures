import numpy as np
from scipy.signal import hilbert, butter, filtfilt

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
    # Preprocessing: Demodulate the signal using a high-frequency carrier near the accelerometer resonance.
    x_demod = hilbert(x).imag  # rule preprocessing
    
    # Preprocessing: Apply a band-pass filter to isolate the bearing characteristic frequencies.
    lowcut, highcut = ff["BPFO"] - 0.02 * ff["BPFO"], ff["BPFI"] + 0.02 * ff["BPFI"]
    b, a = butter(3, [lowcut, highcut], btype='band', fs=fs)
    x_filtered = filtfilt(b, a, x_demod)  # rule preprocessing
    
    # Preprocessing: Calculate the envelope spectrum using the Hilbert transform.
    x_hilbert = hilbert(x_filtered)
    envelope = np.abs(x_hilbert)  # rule preprocessing
    
    # Frequency resolution is fs / len(x) Hz per FFT bin; convert between Hz and bin indices
    freq_res = fs / len(x)
    freqs = np.fft.fftfreq(len(x), 1/fs)
    
    # Extract envelope spectrum
    env_spectrum = np.abs(np.fft.fft(envelope))
    
    # Scoring rules
    def score_fault(base_freq, harmonics, sidebands):
        scores = []
        for k in range(1, harmonics + 1):
            harmonic_freq = k * base_freq
            harmonic_bin = int(harmonic_freq / freq_res)
            score = np.sum(env_spectrum[harmonic_bin-1:harmonic_bin+2])  # rule R1, R2, R3
            for sideband in sidebands:
                sideband_bin = int((harmonic_freq + sideband) / freq_res)
                score += np.sum(env_spectrum[sideband_bin-1:sideband_bin+2])
            scores.append(score)
        return np.max(scores)
    
    OR_score = score_fault(ff["BPFO"], 3, [ff["fr"], ff["FTF"]])  # rule R1
    IR_score = score_fault(ff["BPFI"], 3, [ff["fr"]])  # rule R2
    B_score = score_fault(ff["BSF"], 3, [ff["FTF"]])  # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

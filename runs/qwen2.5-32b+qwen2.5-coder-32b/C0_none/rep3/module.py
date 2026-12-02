import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq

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
    # rule preprocessing
    lowcut = ff["BPFO"] * 0.5  # rule preprocessing
    highcut = ff["BSF"] * 3.0  # rule preprocessing
    b, a = butter(4, [lowcut, highcut], btype='band', fs=fs)  # rule preprocessing
    x_filtered = filtfilt(b, a, x)  # rule preprocessing
    
    # rule preprocessing
    analytic_signal = hilbert(x_filtered)  # rule preprocessing
    envelope = np.abs(analytic_signal)  # rule preprocessing
    
    # Compute envelope spectrum
    # rule preprocessing
    N = len(envelope)
    f = rfftfreq(N, d=1/fs)
    envelope_spectrum = np.abs(rfft(envelope))
    
    def compute_score(base_freq, harmonics, tolerance):
        score = 0.0
        for k in harmonics:
            freq = k * base_freq
            idx = np.argmin(np.abs(f - freq))
            sideband_indices = [
                np.argmin(np.abs(f - (freq - ff["fr"]))),
                np.argmin(np.abs(f - (freq + ff["fr"])))
            ]
            central_value = envelope_spectrum[idx]
            sideband_values = [envelope_spectrum[i] for i in sideband_indices]
            # rule evidence, rule modulation, rule tolerance
            if central_value > 0:
                score += np.max(sideband_values) / central_value
        return score
    
    # Rule R1: Outer Race Fault
    # rule R1
    OR_score = compute_score(ff["BPFO"], [1, 2, 3], 0.02)
    
    # Rule R2: Inner Race Fault
    # rule R2
    IR_score = compute_score(ff["BPFI"], [1, 2, 3], 0.02)
    
    # Rule R3: Ball Fault
    # rule R3
    B_score = compute_score(ff["BSF"], [1, 2, 3, 2], 0.02)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

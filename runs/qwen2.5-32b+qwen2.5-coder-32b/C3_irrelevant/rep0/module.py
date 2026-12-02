import numpy as np
import scipy.signal as signal
import scipy.stats as stats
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
    # Preprocessing steps
    # rule preprocessing
    N = len(x)
    freqs = np.fft.rfftfreq(N, d=1/fs)
    X = np.fft.rfft(x)
    
    # Compute envelope spectrum
    # rule preprocessing
    analytic_signal = signal.hilbert(x)
    envelope = np.abs(analytic_signal)
    E = np.fft.rfft(envelope)
    
    # Calculate kurtosis of the time-domain signal
    # rule preprocessing
    kurtosis_value = stats.kurtosis(x, fisher=False)
    
    def harmonic_score(freq, harmonics, tolerance, spectrum):
        # rule R1, R2, R3
        base_index = np.argmin(np.abs(freqs - freq))
        score = 0.0
        tolerance_indices = int(tolerance * freq / (fs / N))
        for k in harmonics:
            target_freq = k * freq
            target_index = np.argmin(np.abs(freqs - target_freq))
            for i in range(target_index - tolerance_indices, target_index + tolerance_indices + 1):
                if 0 <= i < len(freqs):
                    score += spectrum[i] ** 2
        return score
    
    # Calculate scores for each fault type
    # rule R1
    OR_score = harmonic_score(ff["BPFO"], [1, 2, 3], 0.02, E)
    # rule R2
    IR_score = harmonic_score(ff["BPFI"], [1, 2, 3], 0.02, E)
    # rule R3
    B_score = harmonic_score(ff["BSF"], [1, 2, 3], 0.02, E)
    
    # Modulation is not explicitly calculated here as it is assumed to be captured in the harmonic scores with tolerance
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

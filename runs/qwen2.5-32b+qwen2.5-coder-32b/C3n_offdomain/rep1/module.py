import numpy as np
import scipy.signal as signal
import scipy.fft as fft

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
    # Preprocessing: Filter out non-vibration-related noise
    # rule preprocessing
    sos = signal.butter(4, [5, 1000], btype='bandpass', fs=fs, output='sos')
    x_filtered = signal.sosfilt(sos, x)

    # Preprocessing: Apply envelope demodulation
    # rule preprocessing
    analytic_signal = signal.hilbert(x_filtered)
    envelope = np.abs(analytic_signal)

    # Preprocessing: Compute the spectrum of the demodulated signal
    # rule preprocessing
    N = len(envelope)
    f = fft.rfftfreq(N, 1/fs)
    X = fft.rfft(envelope)

    def compute_score(base_freq, harmonics, tolerance):
        score = 0
        for k in harmonics:
            f_target = k * base_freq
            f_lower = f_target * (1 - tolerance)
            f_upper = f_target * (1 + tolerance)
            idx_lower = np.searchsorted(f, f_lower)
            idx_upper = np.searchsorted(f, f_upper, side='right')
            if idx_lower < idx_upper:
                harmonic_power = np.max(np.abs(X[idx_lower:idx_upper]))
                score += harmonic_power
        return score

    # Rule R1: Score for Outer Race (OR) faults
    # rule R1
    OR_score = compute_score(ff["BPFO"], [1, 2, 3], 0.02)

    # Rule R2: Score for Inner Race (IR) faults
    # rule R2
    IR_score = compute_score(ff["BPFI"], [1, 2, 3], 0.02)

    # Rule R3: Score for Ball (B) faults
    # rule R3
    B_score = compute_score(ff["BSF"], [1, 2, 3], 0.02)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

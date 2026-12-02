import numpy as np
from scipy.fft import fft, fftfreq
from scipy.signal import get_window
from scipy.stats import kurtosis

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
    # Remove DC offset
    x -= np.mean(x)  # rule R1, R3, R5
    
    # Window and overlap
    window = get_window('hann', len(x))  # rule R1, R3, R5
    x_win = x * window
    
    # Apply FFT
    X = np.abs(fft(x_win))  # rule R1, R3, R5
    freqs = fftfreq(len(x), 1/fs)
    
    # Compute envelope
    env = np.abs(X)  # rule R1, R3, R5
    
    # Compute cepstrum
    cepstrum = np.abs(fft(np.log(np.abs(X) + 1e-6)))  # rule R2, R4
    
    # Frequency resolution
    freq_res = fs / len(x)
    
    # Helper function to compute harmonic scores
    def harmonic_score(f, harmonics):
        score = 0
        for h in harmonics:
            idx = int(f * h / freq_res)
            score += X[idx] if 0 <= idx < len(X) else 0
        return score
    
    # Helper function to compute cepstrum score
    def cepstrum_score(f, tolerance):
        idx = int(0.5 / f / freq_res)
        tol_idx = int(tolerance / freq_res)
        score = np.sum(cepstrum[idx - tol_idx: idx + tol_idx + 1])
        return score
    
    # Calculate OR fault score
    or_score = 0
    if 'BPFO' in ff:
        or_score += harmonic_score(ff['BPFO'], [1, 2, 3])  # rule R1
        or_score += cepstrum_score(ff['fr'], 0.5)  # rule R2
    
    # Calculate IR fault score
    ir_score = 0
    if 'BPFI' in ff:
        ir_score += harmonic_score(ff['BPFI'], [1, 2, 3])  # rule R3
        ir_score += cepstrum_score(ff['fr'], 0.5)  # rule R4
    
    # Calculate B fault score
    b_score = 0
    if 'BSF' in ff:
        b_score += harmonic_score(ff['BSF'], [1, 2, 3])  # rule R5
        b_score += harmonic_score(2 * ff['BSF'], [1, 2, 3])  # rule R6
        b_score += kurtosis(x_win)  # rule R7
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

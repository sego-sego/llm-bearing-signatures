import numpy as np
from scipy.signal import hilbert, welch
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
    
    # rule preprocessing
    # Compute the envelope spectrum
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    
    # Compute the power spectrum
    f, Pxx = welch(x, fs=fs, nperseg=len(x))
    
    # rule R1
    # Harmonics k*BPFO, k=1..3
    harmonic_scores = _harmonics_score(envelope, f, ff["BPFO"], fs, 3)
    sideband_scores = _sidebands_score(Pxx, f, ff["BPFO"], ff["fr"], fs, 3)
    OR_score = np.mean(harmonic_scores + sideband_scores)
    
    # rule R2
    # Harmonics k*BPFI, k=1..3
    harmonic_scores = _harmonics_score(envelope, f, ff["BPFI"], fs, 3)
    sideband_scores = _sidebands_score(Pxx, f, ff["BPFI"], ff["fr"], fs, 3)
    IR_score = np.mean(harmonic_scores + sideband_scores)
    
    # rule R3
    # Harmonics k*BSF, k=1..3
    harmonic_scores = _harmonics_score(envelope, f, ff["BSF"], fs, 3)
    sideband_scores = _sidebands_score(Pxx, f, ff["BSF"], ff["fr"], fs, 3)
    B_score = np.mean(harmonic_scores + sideband_scores)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

def _harmonics_score(signal, freqs, base_freq, fs, num_harmonics):
    scores = []
    for k in range(1, num_harmonics + 1):
        harmonic_freq = k * base_freq
        freq_bin = np.round(harmonic_freq / fs * len(signal)).astype(int)
        harmonic_score = signal[freq_bin] if freq_bin < len(signal) else 0
        scores.append(harmonic_score)
    return scores

def _sidebands_score(signal, freqs, base_freq, mod_freq, fs, num_harmonics):
    scores = []
    for k in range(1, num_harmonics + 1):
        sideband_freqs = [base_freq + k * mod_freq, base_freq - k * mod_freq]
        for sideband_freq in sideband_freqs:
            freq_bin = np.round(sideband_freq / fs * len(signal)).astype(int)
            sideband_score = signal[freq_bin] if freq_bin < len(signal) else 0
            scores.append(sideband_score)
    return scores

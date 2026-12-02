import numpy as np
import scipy.signal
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
    # Preprocessing: Compute envelope spectrum
    analytic_signal = scipy.signal.hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(np.fft.fft(envelope))[:len(envelope)//2]
    freqs = np.fft.fftfreq(len(envelope), 1/fs)[:len(envelope)//2]  # rule preprocessing
    
    # Preprocessing: Compute frequency spectrum
    frequency_spectrum = np.abs(np.fft.fft(x))[:len(x)//2]  # rule preprocessing
    
    def compute_score(base_freq, harmonics, sidebands):
        score = 0
        base_bin = int(round(base_freq / fs * len(x)))
        for k in harmonics:
            if k * base_bin < len(envelope_spectrum):
                score += envelope_spectrum[k * base_bin]  # rule evidence
                for m in sidebands:
                    sideband_freqs = [k * base_freq + m * ff["fr"], k * base_freq - m * ff["fr"]]
                    for sideband_freq in sideband_freqs:
                        sideband_bin = int(round(sideband_freq / fs * len(x)))
                        if 0 <= sideband_bin < len(envelope_spectrum):
                            score += envelope_spectrum[sideband_bin]  # rule modulation
        return score
    
    # Rule R1: Outer Race Fault
    OR_score = compute_score(ff["BPFO"], [1, 2, 3], [1, 2])  # rule R1
    
    # Rule R2: Inner Race Fault
    IR_score = compute_score(ff["BPFI"], [1, 2, 3], [1, 2])  # rule R2
    
    # Rule R3: Ball Fault
    B_score = compute_score(ff["BSF"], [1, 2, 3], [1, 2])  # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

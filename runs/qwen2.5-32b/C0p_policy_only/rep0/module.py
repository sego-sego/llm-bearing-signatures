import numpy as np
from scipy.signal import hilbert, find_peaks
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
    # Compute the envelope spectrum
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft(envelope))
    
    # Compute the FFT spectrum
    fft_spectrum = np.abs(fft(x))
    
    # Define helper function to compute score for a given frequency
    def compute_score(base_freq, harmonics, fft_data, fs):
        score = 0
        freq_resolution = fs / len(fft_data)
        for k in range(1, harmonics + 1):
            freq_index = int(np.round(base_freq * k / freq_resolution))
            score += np.sum(fft_data[max(0, freq_index - 1): min(len(fft_data), freq_index + 1)])
        return score
    
    # Rule R1: Outer Race Fault (OR)
    or_score = compute_score(ff["BPFO"], 3, envelope_spectrum, fs)  # rule R1
    
    # Rule R2: Inner Race Fault (IR)
    ir_score = compute_score(ff["BPFI"], 3, envelope_spectrum, fs)  # rule R2
    
    # Rule R3: Ball Fault (B)
    b_score = compute_score(ff["BSF"], 3, envelope_spectrum, fs)  # rule R3
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

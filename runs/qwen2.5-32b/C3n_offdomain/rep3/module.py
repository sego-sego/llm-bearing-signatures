import numpy as np
from scipy.signal import hilbert, welch
from scipy.fft import fft, ifft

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
    # Compute the envelope spectrum
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft(envelope))
    
    # Compute the cepstrum
    spectrum = np.abs(fft(x))
    cepstrum = np.abs(ifft(np.log(spectrum + 1e-10)))  # Adding a small constant to avoid log(0)
    
    # Helper function to calculate the score for a given base frequency
    def calculate_score(base_freq, harmonics, domain):
        scores = []
        for k in range(1, harmonics + 1):
            freq = k * base_freq
            freq_bin = int(freq * len(x) / fs)
            start_bin = max(0, freq_bin - int(0.02 * freq_bin))
            end_bin = min(len(domain) - 1, freq_bin + int(0.02 * freq_bin))
            # rule R1, R2, R3
            score = np.mean(domain[start_bin: end_bin + 1])
            scores.append(score)
        return np.mean(scores)
    
    # Calculate scores for each fault
    or_score = calculate_score(ff["BPFO"], 3, envelope_spectrum)  # rule R1
    ir_score = calculate_score(ff["BPFI"], 3, envelope_spectrum)  # rule R2
    b_score = calculate_score(ff["BSF"], 3, envelope_spectrum)    # rule R3
    
    # Ensure finite scores
    or_score = np.nan_to_num(or_score)
    ir_score = np.nan_to_num(ir_score)
    b_score = np.nan_to_num(b_score)
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

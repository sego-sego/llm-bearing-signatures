import numpy as np
from scipy.signal import hilbert, resample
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
    # Resample the raw data according to the shaft rotation frequency
    angular_samples = int(len(x) * ff["fr"] / fs)
    x_angular = resample(x, angular_samples)  # rule preprocessing
    
    # Apply envelope analysis using high-frequency resonance
    analytic_signal = hilbert(x_angular)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fft(envelope))  # rule preprocessing
    
    # Use bispectral analysis to identify nonlinear phase couplings
    bispectrum = np.abs(ifft(np.multiply.outer(envelope_spectrum, envelope_spectrum).ravel()))
    
    # Define a helper function to compute the scores based on the rules
    def compute_score(f_base, harmonics, envelope_spectrum, fs):
        score = 0.0
        for k in range(1, harmonics + 1):
            f_harmonic = k * f_base
            bin_index = int(f_harmonic * len(envelope_spectrum) / fs)
            bin_index = min(bin_index, len(envelope_spectrum) - 1)  # Keep within array bounds
            score += envelope_spectrum[bin_index]
        return score
    
    # Compute scores for each fault based on the rules
    OR_score = compute_score(ff["BPFO"], 3, envelope_spectrum, ff["fr"])  # rule R1
    IR_score = compute_score(ff["BPFI"], 3, envelope_spectrum, ff["fr"])  # rule R2
    B_score = compute_score(ff["BSF"], 3, envelope_spectrum, ff["fr"])  # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

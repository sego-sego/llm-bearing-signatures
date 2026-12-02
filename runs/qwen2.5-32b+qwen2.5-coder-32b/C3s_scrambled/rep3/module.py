import numpy as np
import scipy.signal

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
    # Preprocessing: Compute the envelope spectrum
    analytic_signal = scipy.signal.hilbert(x)
    envelope = np.abs(analytic_signal)
    freqs = np.fft.rfftfreq(len(x), 1/fs)
    envelope_spectrum = np.fft.rfft(envelope)
    
    # Preprocessing: Compute the cepstrum
    cepstrum = np.fft.fftshift(np.log(np.abs(np.fft.fft(x))))
    
    # Preprocessing: Compute the time-domain statistics
    variance = np.var(x)
    kurtosis = scipy.stats.kurtosis(x, fisher=False)
    
    def compute_score(base_freq, harmonics, tolerance):
        # Convert base frequency to bin index
        base_bin = int(round(base_freq * len(x) / fs))
        score = 0.0
        
        for k in harmonics:
            # Compute harmonic frequency and bin index
            harmonic_freq = k * base_freq
            harmonic_bin = int(round(harmonic_freq * len(x) / fs))
            if harmonic_bin >= len(freqs):
                continue
            
            # Compute tolerance range in bins
            tolerance_bins = int(round(tolerance * base_freq * len(x) / fs))
            
            # Sum the amplitude in the tolerance range
            start_bin = max(0, harmonic_bin - tolerance_bins)
            end_bin = min(len(freqs) - 1, harmonic_bin + tolerance_bins)
            score += np.sum(np.abs(envelope_spectrum[start_bin:end_bin+1]))
        
        return score
    
    # Rule R1: Outer Race (OR) fault
    OR_score = compute_score(ff["BPFO"], [1, 2, 3], 0.02)  # rule R1
    
    # Rule R2: Inner Race (IR) fault
    IR_score = compute_score(ff["BPFI"], [1, 2, 3], 0.02)  # rule R2
    
    # Rule R3: Ball (B) fault
    B_score = compute_score(ff["BSF"], [1, 2, 3, 2], 0.02)  # rule R3
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

import numpy as np
import scipy.signal
import scipy.fft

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
    analytic_signal = scipy.signal.hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(scipy.fft.rfft(envelope))
    freqs = scipy.fft.rfftfreq(len(x), 1/fs)
    
    cepstrum = np.abs(scipy.fft.rfft(np.log(np.abs(analytic_signal))))
    quefrencies = scipy.fft.rfftfreq(len(x), 1/fs)
    
    def score_fault(base_freq, domain, harmonics, modulation_freq, tolerance):
        tolerance_bins = int(tolerance * len(x) / fs)
        score = 0.0
        base_bin = int(np.round(base_freq * len(x) / fs))
        for k in harmonics:
            target_bin = k * base_bin
            if target_bin < len(envelope_spectrum):
                # rule evidence
                score += domain[target_bin]
                # rule modulation
                for m in range(-3, 4):
                    sideband_bin = target_bin + m * int(np.round(modulation_freq * len(x) / fs))
                    if 0 <= sideband_bin < len(domain):
                        score += domain[sideband_bin]
        return score
    
    # rule R1
    OR_score = score_fault(ff["BPFO"], envelope_spectrum, [1, 2, 3], ff["fr"], 0.02)
    # rule R2
    IR_score = score_fault(ff["BPFI"], envelope_spectrum, [1, 2, 3], ff["fr"], 0.02)
    # rule R3
    B_score = score_fault(ff["BSF"], cepstrum, [1], ff["fr"], 0.02)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

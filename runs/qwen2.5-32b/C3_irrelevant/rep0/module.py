import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import hilbert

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
    n = len(x)
    freq_res = fs / n
    X = fft(x)
    envelope = np.abs(hilbert(x))
    envelope_spec = np.abs(fft(envelope))
    
    def score_fault(base_freq, harmonics, spectrum, freq_res):
        score = 0
        for k in range(1, harmonics + 1):
            base_bin = int(np.round(base_freq * k / freq_res))
            # Apply tolerance
            base_bin_range = int(np.round(0.02 * base_freq * k / freq_res))
            start_bin = max(0, base_bin - base_bin_range)
            end_bin = min(len(spectrum) - 1, base_bin + base_bin_range)
            if start_bin < end_bin:
                base_score = np.mean(spectrum[start_bin: end_bin])
                score += base_score
        return score
    
    or_score = score_fault(ff["BPFO"], 3, envelope_spec, freq_res)  # rule R1
    ir_score = score_fault(ff["BPFI"], 3, envelope_spec, freq_res)  # rule R2
    b_score = score_fault(ff["BSF"], 3, envelope_spec, freq_res)    # rule R3
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

import numpy as np
from scipy.signal import hilbert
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
    # rule preprocessing
    # Compute the envelope spectrum of the accelerometer signal
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    f, env_spec = compute_spectrum(envelope, fs)
    
    # Compute the time-domain statistics of the signal
    kurt = kurtosis(x)
    
    # Compute the frequency spectrum of the signal
    f, spec = compute_spectrum(x, fs)
    
    # rule R5
    kurt_baseline = 0.5  # Assuming a baseline kurtosis of 0.5 for healthy condition
    kurt_score = max(0, kurt - 2 * kurt_baseline)  # rule R5
    
    # rule R1
    or_score = score_fault(env_spec, f, ff["BPFO"], ff["fr"], fs)
    
    # rule R2
    ir_score = score_fault(env_spec, f, ff["BPFI"], ff["fr"], fs)
    
    # rule R3
    b_score_bsf = score_fault(spec, f, ff["BSF"], ff["FTF"], fs)
    
    # rule R4
    b_score_2bsf = score_fault(spec, f, 2 * ff["BSF"], ff["FTF"], fs)
    
    # rule B
    b_score = b_score_bsf + b_score_2bsf
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

def compute_spectrum(x, fs):
    n = len(x)
    f = np.fft.rfftfreq(n, 1/fs)
    spec = np.abs(np.fft.rfft(x))
    return f, spec

def score_fault(spec, f, base_freq, mod_freq, fs):
    freq_res = fs / len(spec)
    base_bin = int(base_freq / freq_res)
    mod_bin = int(mod_freq / freq_res)
    tolerance_bin = int(0.02 * base_freq / freq_res)
    baseline = np.median(spec)
    score = 0
    
    for k in range(1, 4):  # Check harmonics k=1..3
        for m in range(-2, 3):  # Check sidebands m=-2..2
            target_bin = base_bin * k + mod_bin * m
            if 0 <= target_bin < len(spec):
                amplitude = spec[target_bin]
                if amplitude > 2 * baseline:
                    score += amplitude - 2 * baseline
    
    return score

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
    N = len(x)
    freq_res = fs / N
    
    # Compute the envelope spectrum
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)
    envelope_fft = np.abs(fft(envelope))
    freqs = fftfreq(N, 1/fs)[:N//2]
    
    # Compute the cepstrum
    power_spectrum = np.abs(fft(x))**2
    cepstrum = np.fft.ifft(np.log(power_spectrum))
    
    # Compute the time-domain statistics
    mean_x = np.mean(x)
    std_x = np.std(x)
    
    def get_score(base_freq, harmonics, domain):
        scores = []
        for k in harmonics:
            target_freq = base_freq * k
            idx = int(np.round(target_freq / freq_res))
            if idx < len(domain) and idx >= 0:
                score = domain[idx]
                scores.append(score)
        return np.mean(scores)
    
    # Rule R1: Outer Race Fault
    or_harmonics = [1, 2, 3]
    or_score = get_score(ff["BPFO"], or_harmonics, envelope_fft[:N//2])  # rule R1
    
    # Rule R2: Inner Race Fault
    ir_harmonics = [1, 2, 3]
    ir_score = get_score(ff["BPFI"], ir_harmonics, envelope_fft[:N//2])  # rule R2
    
    # Rule R3: Ball Fault
    b_harmonics = [1, 2, 3]
    b_score = get_score(ff["BSF"], b_harmonics, envelope_fft[:N//2])  # rule R3
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

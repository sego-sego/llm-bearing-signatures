import numpy as np
from scipy.signal import hilbert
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
    # Filter out non-vibration-related noise
    # Apply envelope demodulation
    analytic_signal = hilbert(x)
    envelope = np.abs(analytic_signal)

    # Compute the spectrum of the demodulated signal
    spectrum = np.abs(fft(envelope))
    freqs = fftfreq(len(x), 1/fs)

    # Rule R1: Outer Race Fault (OR)
    or_scores = compute_scores(spectrum, freqs, ff["BPFO"], ff["fr"], ff["BPFO"], 3, 0.02)  # rule R1
    or_score = np.mean(or_scores)

    # Rule R2: Inner Race Fault (IR)
    ir_scores = compute_scores(spectrum, freqs, ff["BPFI"], ff["fr"], ff["BPFI"], 3, 0.02)  # rule R2
    ir_score = np.mean(ir_scores)

    # Rule R3: Ball Fault (B)
    b_scores = compute_scores(spectrum, freqs, ff["BSF"], ff["fr"], ff["BSF"], 3, 0.02)  # rule R3
    b_score = np.mean(b_scores)

    return {"OR": or_score, "IR": ir_score, "B": b_score}

def compute_scores(spectrum, freqs, base_freq, modulation_freq, base, n_harmonics, tolerance):
    scores = []
    for k in range(1, n_harmonics + 1):
        target_freq = k * base_freq
        sideband_freqs = [target_freq - modulation_freq, target_freq + modulation_freq]
        for sideband_freq in sideband_freqs:
            bin_index = np.argmin(np.abs(freqs - sideband_freq))
            score = spectrum[bin_index] if np.isfinite(spectrum[bin_index]) else 0
            scores.append(score)
    return scores

import numpy as np
from scipy.signal import hilbert
from scipy.fft import fft, fftshift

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
    # Preprocessing: Compute the envelope spectrum from the accelerometer signal
    analytic_signal = hilbert(x)  # rule preprocessing
    envelope = np.abs(analytic_signal)
    envelope_spectrum = np.abs(fftshift(fft(envelope)))
    freqs = fftshift(np.fft.fftfreq(len(x), 1/fs))  # rule preprocessing

    # Preprocessing: Compute the spectral lines for BPFO, BPFI, BSF, 2*BSF, FTF, and fr
    lines = {
        "BPFO": ff["BPFO"],
        "BPFI": ff["BPFI"],
        "BSF": ff["BSF"],
        "2BSF": 2 * ff["BSF"],
        "FTF": ff["FTF"],
        "fr": ff["fr"]
    }
    line_indices = {k: np.argmin(np.abs(freqs - v)) for k, v in lines.items()}  # rule preprocessing

    def score_fault(base_freq, harmonics, tolerance):
        base_index = line_indices[base_freq]
        tolerance_bins = int(tolerance * fs / len(x))
        score = 0.0
        for k in harmonics:
            target_freq = k * lines[base_freq]
            target_index = np.argmin(np.abs(freqs - target_freq))
            if target_index < 0 or target_index >= len(envelope_spectrum):
                continue
            baseline = np.mean(np.concatenate((
                envelope_spectrum[:max(0, target_index - tolerance_bins)],
                envelope_spectrum[min(target_index + tolerance_bins + 1, len(envelope_spectrum)):]
            )))
            try:
                score += envelope_spectrum[target_index] / baseline if baseline > 0 else 0
            except ZeroDivisionError:
                score += 0
        return score

    # Rule R1: Outer Race fault evidence score
    OR_score = score_fault("BPFO", [1, 2, 3], 0.02)  # rule R1

    # Rule R2: Inner Race fault evidence score
    IR_score = score_fault("BPFI", [1, 2, 3], 0.02)  # rule R2

    # Rule R3: Ball fault evidence score
    B_score = score_fault("BSF", [1, 2, 3], 0.02) + score_fault("2BSF", [1], 0.02)  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

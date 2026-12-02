import numpy as np
from scipy.signal import butter, lfilter, hilbert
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
    def butter_highpass(cutoff, fs, order=5):
        nyq = 0.5 * fs
        normal_cutoff = cutoff / nyq
        b, a = butter(order, normal_cutoff, btype='high', analog=False)
        return b, a

    def apply_highpass_filter(data, cutoff, fs):
        b, a = butter_highpass(cutoff, fs)
        y = lfilter(b, a, data)
        return y

    def compute_envelope_spectrum(data, fs):
        analytic_signal = hilbert(data)
        envelope = np.abs(analytic_signal)
        return np.abs(fft(envelope))

    def compute_harmonic_scores(frequencies, envelope_spectrum, fs, base_freq, tolerance):
        scores = []
        for k in range(1, 4):
            freq = k * base_freq
            bin_idx = int(freq * len(envelope_spectrum) / fs)
            bin_idx_tolerance = int(tolerance * freq * len(envelope_spectrum) / fs)
            start_idx = max(0, bin_idx - bin_idx_tolerance)
            end_idx = min(len(envelope_spectrum), bin_idx + bin_idx_tolerance)
            score = np.mean(envelope_spectrum[start_idx: end_idx])
            scores.append(score)
        return np.sum(scores)

    # rule R1
    envelope_spectrum = compute_envelope_spectrum(apply_highpass_filter(x, 100, fs), fs)  # rule R1
    or_score = compute_harmonic_scores(fftfreq(len(x), 1/fs), envelope_spectrum, fs, ff["BPFO"], 0.02)  # rule R1

    # rule R2
    ir_score_envelope = compute_harmonic_scores(fftfreq(len(x), 1/fs), envelope_spectrum, fs, ff["BPFI"], 0.02)  # rule R2

    # rule R3
    b_score = compute_harmonic_scores(fftfreq(len(x), 1/fs), envelope_spectrum, fs, ff["BSF"], 0.02)  # rule R3

    # rule R4
    spectrum = np.abs(fft(x))
    ir_score_spectrum = compute_harmonic_scores(fftfreq(len(x), 1/fs), spectrum, fs, ff["FTF"], 0.02)  # rule R4

    # Combine scores for inner race (IR) from both rules
    ir_score = ir_score_envelope + ir_score_spectrum

    # Ensure scores are finite
    or_score = np.nan_to_num(or_score)
    ir_score = np.nan_to_num(ir_score)
    b_score = np.nan_to_num(b_score)

    return {"OR": or_score, "IR": ir_score, "B": b_score}

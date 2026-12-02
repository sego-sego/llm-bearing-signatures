import numpy as np
import scipy.signal as signal
import scipy.stats as stats
import scipy.fft as fft
import math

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
    # rule preprocessing: filter signal (high-pass to remove DC and low-frequency noise)
    sos = signal.butter(10, 100, 'highpass', fs=fs, output='sos')
    x_filtered = signal.sosfilt(sos, x)

    # rule preprocessing: compute envelope spectrum
    envelope = np.abs(signal.hilbert(x_filtered))
    N = n
    f = np.fft.fftfreq(N, 1/fs)
    envelope_spectrum = np.fft.fft(envelope)

    # Helper function to calculate score based on amplitude and tolerance
    def calculate_score(amplitude, threshold, tolerance):
        if threshold > 0:
            return max(0.0, (amplitude - threshold) / (threshold * tolerance))
        else:
            return 0.0

    scores = {"OR": 0.0, "IR": 0.0, "B": 0.0}

    # rule R1: OR, 1x BPFO in envelope spectrum
    bpfo_bin = int(np.abs(ff["BPFO"]) / (fs / n))
    if 0 <= bpfo_bin < n:
        scores["OR"] += calculate_score(np.abs(envelope_spectrum[bpfo_bin]), 0.0, 0.05)  # Baseline amplitude is 0 for score calculation
        # Check harmonics
        for k in range(2, 4):
            harmonic_bin = int(np.abs(k * ff["BPFO"]) / (fs / n))
            if 0 <= harmonic_bin < n:
                scores["OR"] += calculate_score(np.abs(envelope_spectrum[harmonic_bin]), 0.0, 0.05)

    # rule R2: OR, sidebands at fr +/- BPFO in spectrum
    spectrum = np.fft.fft(x_filtered)
    fr_bin = int(np.abs(ff["fr"]) / (fs / n))
    if 0 <= fr_bin < n:
        bpfo_bin = int(np.abs(ff["BPFO"]) / (fs / n))
        if 0 <= fr_bin - bpfo_bin < n and 0 <= fr_bin + bpfo_bin < n:
            scores["OR"] += calculate_score(np.abs(spectrum[fr_bin - bpfo_bin]), 0.0, 0.05)
            scores["OR"] += calculate_score(np.abs(spectrum[fr_bin + bpfo_bin]), 0.0, 0.05)

    # rule R3: IR, 1x BPFI in envelope spectrum
    bpfi_bin = int(np.abs(ff["BPFI"]) / (fs / n))
    if 0 <= bpfi_bin < n:
        scores["IR"] += calculate_score(np.abs(envelope_spectrum[bpfi_bin]), 0.0, 0.05)
        # Check harmonics
        for k in range(2, 4):
            harmonic_bin = int(np.abs(k * ff["BPFI"]) / (fs / n))
            if 0 <= harmonic_bin < n:
                scores["IR"] += calculate_score(np.abs(envelope_spectrum[harmonic_bin]), 0.0, 0.05)

    # rule R4: IR, sidebands at fr +/- BPFI in spectrum
    fr_bin = int(np.abs(ff["fr"]) / (fs / n))
    if 0 <= fr_bin < n:
        bpfi_bin = int(np.abs(ff["BPFI"]) / (fs / n))
        if 0 <= fr_bin - bpfi_bin < n and 0 <= fr_bin + bpfi_bin < n:
            scores["IR"] += calculate_score(np.abs(spectrum[fr_bin - bpfi_bin]), 0.0, 0.05)
            scores["IR"] += calculate_score(np.abs(spectrum[fr_bin + bpfi_bin]), 0.0, 0.05)

    # rule R5: B, 1x BSF in envelope spectrum
    bsf_bin = int(np.abs(ff["BSF"]) / (fs / n))
    if 0 <= bsf_bin < n:
        scores["B"] += calculate_score(np.abs(envelope_spectrum[bsf_bin]), 0.0, 0.05)
        # Check harmonics
        for k in range(2, 4):
            harmonic_bin = int(np.abs(k * ff["BSF"]) / (fs / n))
            if 0 <= harmonic_bin < n:
                scores["B"] += calculate_score(np.abs(envelope_spectrum[harmonic_bin]), 0.0, 0.05)

    # rule R6: B, peak at 2*BSF in spectrum
    two_bsf_bin = int(np.abs(2 * ff["BSF"]) / (fs / n))
    if 0 <= two_bsf_bin < n:
        scores["B"] += calculate_score(np.abs(spectrum[two_bsf_bin]), 0.0, 0.05)

    return scores

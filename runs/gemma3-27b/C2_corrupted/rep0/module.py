import numpy as np
import scipy.signal
import scipy.fft
import scipy.stats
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
    # rule preprocessing: resampling is not implemented as it is computationally expensive and not strictly necessary
    # rule preprocessing: demodulation is implemented via envelope analysis.

    # Calculate the analytic signal
    analytic_signal = scipy.signal.hilbert(x)
    envelope = np.abs(analytic_signal)

    # rule preprocessing: compute envelope spectrum
    yf = scipy.fft.fft(envelope)
    xf = scipy.fft.fftfreq(n, 1 / fs)

    # rule R1: OR
    or_score = 0.0
    bpfo = ff["BPFO"]
    bpfo_bin = int(round(bpfo / (fs / n)))
    if 0 <= bpfo_bin < n:
        # Check for BPFO and its harmonics
        for i in range(1, 6):
            harmonic_freq = bpfo * i
            harmonic_bin = int(round(harmonic_freq / (fs / n)))
            if 0 <= harmonic_bin < n:
                rms_envelope = np.sqrt(np.mean(envelope**2)) # Baseline RMS
                if np.abs(yf[harmonic_bin]) > 3 * rms_envelope:
                    or_score += 1.0

    # rule R2: IR
    ir_score = 0.0
    bpfi = ff["BPFI"]
    bpfi_bin = int(round(bpfi / (fs / n)))
    if 0 <= bpfi_bin < n:
        # Check for BPFI and its harmonics
        for i in range(1, 6):
            harmonic_freq = bpfi * i
            harmonic_bin = int(round(harmonic_freq / (fs / n)))
            if 0 <= harmonic_bin < n:
                rms_envelope = np.sqrt(np.mean(envelope**2))
                if np.abs(yf[harmonic_bin]) > 3 * rms_envelope:
                    ir_score += 1.0

    # rule R3: B
    b_score = 0.0
    bsf = ff["BSF"]
    bsf_bin = int(round(bsf / (fs / n)))
    if 0 <= bsf_bin < n:
        # Check for BSF and its harmonics
        for i in range(1, 5):
            harmonic_freq = bsf * i
            harmonic_bin = int(round(harmonic_freq / (fs / n)))
            if 0 <= harmonic_bin < n:
                rms_envelope = np.sqrt(np.mean(envelope**2))
                if np.abs(yf[harmonic_bin]) > 2.5 * rms_envelope:
                    b_score += 1.0
    
    # rule R4: OR - sidebands
    fr = ff["fr"]
    fr_bin = int(round(fr / (fs / n)))
    if 0 <= fr_bin < n:
        noise_floor = np.sqrt(np.mean(np.abs(yf)**2))
        for i in range(1, 6):
            harmonic_freq = fr * i
            harmonic_bin = int(round(harmonic_freq / (fs / n)))
            if 0 <= harmonic_bin < n:
                sideband_plus = int(round((harmonic_freq + ff["BPFO"]) / (fs / n)))
                sideband_minus = int(round((harmonic_freq - ff["BPFO"]) / (fs / n)))
                if 0 <= sideband_plus < n and np.abs(yf[sideband_plus]) > 2 * noise_floor:
                    or_score += 0.2
                if 0 <= sideband_minus < n and np.abs(yf[sideband_minus]) > 2 * noise_floor:
                    or_score += 0.2

    return {"OR": or_score, "IR": ir_score, "B": b_score}

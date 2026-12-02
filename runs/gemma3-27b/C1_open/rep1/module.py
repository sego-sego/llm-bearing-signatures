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
    # rule preprocessing: resampling is not performed as the signal is already available.
    # rule preprocessing: bandpass filter (simplified to a basic filter for demonstration)
    # Use a 4th order Butterworth bandpass filter
    sos = scipy.signal.butter(10, [ff["fr"] * 0.5, ff["fr"] * 2], btype='band', fs=fs, output='sos')
    filtered_x = scipy.signal.sosfilt(sos, x)

    # rule preprocessing: envelope detection (using Hilbert transform)
    analytic_signal = scipy.signal.hilbert(filtered_x)
    envelope = np.abs(analytic_signal)

    # rule preprocessing: power spectrum of the envelope
    N = n
    yf = scipy.fft.fft(envelope, N)
    xf = scipy.fft.fftfreq(N, 1 / fs)
    xf = scipy.fft.fftshift(xf)
    yf = scipy.fft.fftshift(yf)
    envelope_spectrum = np.abs(yf)**2

    # rule R1: OR fault
    bpfo_bin = int(np.round(ff["BPFO"] / (fs / n)))
    bpfo_amplitude = envelope_spectrum[bpfo_bin]
    # Assume baseline amplitude is 1 for scoring purposes (caller standardizes)
    or_score = max(0.0, bpfo_amplitude - 3.0)

    # rule R2: IR fault
    bpfi_bin = int(np.round(ff["BPFI"] / (fs / n)))
    bpfi_amplitude = envelope_spectrum[bpfi_bin]
    # Assume baseline amplitude is 1 for scoring purposes (caller standardizes)
    ir_score = max(0.0, bpfi_amplitude - 3.0)

    # rule R3: B fault
    bsf_bin = int(np.round(ff["BSF"] / (fs / n)))
    bsf_amplitude = envelope_spectrum[bsf_bin]
    # Assume baseline amplitude is 1 for scoring purposes (caller standardizes)
    b_score = max(0.0, bsf_amplitude - 3.0)

    # rule R4: OR fault (kurtosis)
    kurtosis = scipy.stats.kurtosis(x)
    # Assume baseline kurtosis is 3 for scoring purposes (caller standardizes)
    or_score += max(0.0, kurtosis - 3.0 * 0.2) # 20% higher than baseline

    return {"OR": or_score, "IR": ir_score, "B": b_score}

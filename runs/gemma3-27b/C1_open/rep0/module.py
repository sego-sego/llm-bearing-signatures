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
    N = len(x)
    # rule preprocessing: Resample signal to constant angular increments (not implemented, signal assumed to be already aligned)
    # rule preprocessing: Bandpass filter signal (using a simple Butterworth filter)
    sos = signal.butter(10, [ff["BPFO"] * 0.5, ff["BPFO"] * 2], btype='band', fs=fs, output='sos')
    filtered_x = signal.sosfilt(sos, x)
    # rule preprocessing: Demodulate signal using Hilbert transform
    analytic_signal = signal.hilbert(filtered_x)
    envelope = np.abs(analytic_signal)

    # Calculate the FFT of the envelope
    N_fft = N
    yf = fft.fft(envelope, N_fft)
    xf = fft.fftfreq(N_fft, 1 / fs)

    # rule R1: OR - BPFO harmonics
    or_score = 0.0
    bpfo_1x_bin = int(round(ff["BPFO"] / (fs / N)))
    bpfo_2x_bin = 2 * bpfo_1x_bin
    bpfo_3x_bin = 3 * bpfo_1x_bin

    #Guard against out-of-bounds access
    bpfo_1x_bin = max(0, min(bpfo_1x_bin, N_fft // 2))
    bpfo_2x_bin = max(0, min(bpfo_2x_bin, N_fft // 2))
    bpfo_3x_bin = max(0, min(bpfo_3x_bin, N_fft // 2))

    bpfo_1x_amp = np.abs(yf[bpfo_1x_bin])
    bpfo_2x_amp = np.abs(yf[bpfo_2x_bin])
    bpfo_3x_amp = np.abs(yf[bpfo_3x_bin])
    or_score = (bpfo_1x_amp + bpfo_2x_amp + bpfo_3x_amp) / 3.0 # Average amplitude

    # rule R2: IR - BPFI harmonics
    ir_score = 0.0
    bpfi_1x_bin = int(round(ff["BPFI"] / (fs / N)))
    bpfi_2x_bin = 2 * bpfi_1x_bin
    bpfi_3x_bin = 3 * bpfi_1x_bin

    #Guard against out-of-bounds access
    bpfi_1x_bin = max(0, min(bpfi_1x_bin, N_fft // 2))
    bpfi_2x_bin = max(0, min(bpfi_2x_bin, N_fft // 2))
    bpfi_3x_bin = max(0, min(bpfi_3x_bin, N_fft // 2))

    bpfi_1x_amp = np.abs(yf[bpfi_1x_bin])
    bpfi_2x_amp = np.abs(yf[bpfi_2x_bin])
    bpfi_3x_amp = np.abs(yf[bpfi_3x_bin])
    ir_score = (bpfi_1x_amp + bpfi_2x_amp + bpfi_3x_amp) / 3.0

    # rule R3: B - BSF harmonics modulated by FTF
    b_score = 0.0
    bsf_1x_bin = int(round(ff["BSF"] / (fs / N)))
    ftf_bin = int(round(ff["FTF"] / (fs / N)))
    #Guard against out-of-bounds access
    bsf_1x_bin = max(0, min(bsf_1x_bin, N_fft // 2))
    ftf_bin = max(0, min(ftf_bin, N_fft // 2))
    bsf_1x_amp = np.abs(yf[bsf_1x_bin])
    b_score = bsf_1x_amp

    # rule R4: OR - Kurtosis around BPFO
    # Calculate kurtosis in a window around BPFO
    kurtosis_window = 50  # bins around BPFO
    bpfo_bin = int(round(ff["BPFO"] / (fs / N)))
    bpfo_bin = max(0, min(bpfo_bin, N_fft // 2))
    start_bin = max(0, bpfo_bin - kurtosis_window)
    end_bin = min(N_fft // 2, bpfo_bin + kurtosis_window)
    kurtosis = stats.kurtosis(np.abs(yf[start_bin:end_bin]))

    or_score += kurtosis  # Add kurtosis to the OR score

    return {"OR": or_score, "IR": ir_score, "B": b_score}

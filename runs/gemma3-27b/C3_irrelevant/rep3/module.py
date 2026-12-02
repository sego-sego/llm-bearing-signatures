import numpy as np
import scipy.signal
import scipy.stats
import scipy.fft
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
    # rule preprocessing: Bandpass filter the accelerometer signal
    f_low = 10.0  # Lower cutoff frequency
    f_high = 1000.0  # Upper cutoff frequency
    b, a = scipy.signal.butter(4, [f_low / (fs / 2.0), f_high / (fs / 2.0)], btype='band')
    x_filtered = scipy.signal.filtfilt(b, a, x)

    # rule preprocessing: Calculate the RMS value of the signal
    rms = scipy.stats.norm.fit(x_filtered)[1] #use standard deviation as proxy for RMS

    # rule preprocessing: Compute the envelope spectrum
    envelope = np.abs(scipy.signal.hilbert(x_filtered))
    envelope_spectrum = np.fft.fft(envelope)
    freqs = np.fft.fftfreq(N, 1 / fs)
    positive_freqs = freqs[:N // 2]
    envelope_spectrum_mag = np.abs(envelope_spectrum[:N // 2])

    scores = {"OR": 0.0, "IR": 0.0, "B": 0.0}

    # rule R1: OR, BPFO harmonics
    bpfo_1x_bin = int(ff["BPFO"] / (fs / N))
    bpfo_2x_bin = 2 * bpfo_1x_bin
    bpfo_3x_bin = 3 * bpfo_1x_bin
    if 0 <= bpfo_1x_bin < N // 2 and 0 <= bpfo_2x_bin < N // 2 and 0 <= bpfo_3x_bin < N // 2:
        or_evidence = envelope_spectrum_mag[bpfo_1x_bin] + envelope_spectrum_mag[bpfo_2x_bin] + envelope_spectrum_mag[bpfo_3x_bin]
        if or_evidence > 3 * rms * (1 + 0.02):  # tolerance
            scores["OR"] = or_evidence / (3 * rms)
    # rule R2: IR, BPFI harmonics
    bpfi_1x_bin = int(ff["BPFI"] / (fs / N))
    bpfi_2x_bin = 2 * bpfi_1x_bin
    bpfi_3x_bin = 3 * bpfi_1x_bin
    if 0 <= bpfi_1x_bin < N // 2 and 0 <= bpfi_2x_bin < N // 2 and 0 <= bpfi_3x_bin < N // 2:
        ir_evidence = envelope_spectrum_mag[bpfi_1x_bin] + envelope_spectrum_mag[bpfi_2x_bin] + envelope_spectrum_mag[bpfi_3x_bin]
        if ir_evidence > 3 * rms * (1 + 0.02):  # tolerance
            scores["IR"] = ir_evidence / (3 * rms)

    # rule R3: B, BSF harmonics and 2xBSF
    bsf_1x_bin = int(ff["BSF"] / (fs / N))
    bsf_2x_bin = 2 * bsf_1x_bin
    bsf_3x_bin = 3 * bsf_1x_bin
    bsf_2x_bin_mult = 2 * bsf_1x_bin
    if 0 <= bsf_1x_bin < N // 2 and 0 <= bsf_2x_bin < N // 2 and 0 <= bsf_3x_bin < N // 2 and 0 <= bsf_2x_bin_mult < N//2:
        b_evidence = envelope_spectrum_mag[bsf_1x_bin] + envelope_spectrum_mag[bsf_2x_bin] + envelope_spectrum_mag[bsf_3x_bin] + envelope_spectrum_mag[bsf_2x_bin_mult]
        if b_evidence > 3 * rms * (1 + 0.02):  # tolerance
            scores["B"] = b_evidence / (3 * rms)

    # rule R4: OR, sidebands around fr
    fr_bin = int(ff["fr"] / (fs / N))
    bpfo_bin = int(ff["BPFO"] / (fs / N))
    sideband_plus_bin = fr_bin + bpfo_bin
    sideband_minus_bin = fr_bin - bpfo_bin
    if 0 <= sideband_plus_bin < N // 2 and 0 <= sideband_minus_bin < N // 2 and 0 <= fr_bin < N // 2:
        spectrum = np.fft.fft(x_filtered)
        spectrum_mag = np.abs(spectrum[:N // 2])
        or_sideband_evidence = spectrum_mag[sideband_plus_bin] + spectrum_mag[sideband_minus_bin]
        if or_sideband_evidence > 2 * rms * (1 + 0.02):  # tolerance
            scores["OR"] += or_sideband_evidence / (2 * rms)

    # rule R5: IR, sidebands around fr
    bpfi_bin = int(ff["BPFI"] / (fs / N))
    sideband_plus_bin = fr_bin + bpfi_bin
    sideband_minus_bin = fr_bin - bpfi_bin
    if 0 <= sideband_plus_bin < N // 2 and 0 <= sideband_minus_bin < N // 2 and 0 <= fr_bin < N // 2:
        spectrum = np.fft.fft(x_filtered)
        spectrum_mag = np.abs(spectrum[:N // 2])
        ir_sideband_evidence = spectrum_mag[sideband_plus_bin] + spectrum_mag[sideband_minus_bin]
        if ir_sideband_evidence > 2 * rms * (1 + 0.02):  # tolerance
            scores["IR"] += ir_sideband_evidence / (2 * rms)

    return scores

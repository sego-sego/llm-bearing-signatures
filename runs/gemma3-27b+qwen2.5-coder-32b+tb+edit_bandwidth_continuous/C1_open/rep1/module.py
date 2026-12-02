import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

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
    # Resample signal to a constant angular rate.
    # Not implemented here as no angular rate data is provided; assume signal is already resampled.

    # Apply a bandpass filter centered on a high-frequency resonance.
    # Not specified which resonance; choose a reasonable band based on known frequencies.
    lo = min(ff["BPFO"], ff["BPFI"]) - 2 * ff["fr"]
    hi = max(ff["BPFO"], ff["BPFI"]) + 2 * ff["fr"]
    x_filtered = tb.bandpass(x, fs, lo, hi, order=4)  # rule preprocessing

    # Demodulate the filtered signal to obtain the envelope.
    envelope = tb.envelope(x_filtered, fs)  # rule preprocessing

    # Calculate the power spectrum of the envelope.
    f_env, S_env = tb.spectrum(envelope, fs)  # rule preprocessing

    # Constraint on the demodulation band
    max_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_freq
    demod_lo = max(0, ff["fr"] - demod_band_width / 2)
    demod_hi = min(fs / 2, ff["fr"] + demod_band_width / 2)
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, band=(demod_lo, demod_hi), prewhiten=True)  # rule preprocessing

    # rule R1
    bpfo_snr = tb.line_snr(f_env, S_env, ff["BPFO"], tol=0.02, bg_hz=8.0)
    bpfo_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    bpfo_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = bpfo_snr[0] + bpfo_harmonic_snr + bpfo_sideband_snr  # rule R1

    # rule R2
    bpfi_snr = tb.line_snr(f_env, S_env, ff["BPFI"], tol=0.02, bg_hz=8.0)
    bpfi_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    bpfi_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = bpfi_snr[0] + bpfi_harmonic_snr + bpfi_sideband_snr  # rule R2

    # rule R3
    bsf_snr = tb.line_snr(f_env, S_env, ff["BSF"], tol=0.02, bg_hz=8.0)
    bsf_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    bsf_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = bsf_snr[0] + bsf_harmonic_snr + bsf_sideband_snr  # rule R3

    # rule R4
    f_full, S_full = tb.spectrum(x, fs)
    kurtosis_value = tb.kurtosis(S_full)
    kurtosis_baseline = 3.0  # Gaussian baseline
    kurtosis_threshold = kurtosis_baseline * 1.2  # 20% higher
    kurtosis_score = (kurtosis_value - kurtosis_baseline) / (kurtosis_threshold - kurtosis_baseline)  # rule R4

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

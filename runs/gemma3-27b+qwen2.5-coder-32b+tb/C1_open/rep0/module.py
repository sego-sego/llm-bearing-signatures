import numpy as np
import scipy.signal as signal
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
    # Resample signal to constant angular increments
    resampled_x = signal.resample_poly(x, int(fs / ff["fr"]), fs)
    resampled_fs = fs / ff["fr"]
    
    # Bandpass filter signal
    bp_filtered_x = tb.bandpass(resampled_x, resampled_fs, 0.5 * ff["fr"], 2.5 * ff["fr"])
    
    # Demodulate signal using Hilbert transform
    envelope_x = tb.envelope(bp_filtered_x, resampled_fs)
    
    # rule R1
    # Harmonics of BPFO (1x, 2x, 3x) with sidebands spaced by shaft rotation frequency (fr).
    f, S = tb.envelope_spectrum(envelope_x, resampled_fs, prewhiten=True)
    OR_score = tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFO"], bg_hz=0.02 * ff["BPFO"] * 2)
    # Amplitude of BPFO harmonics is 3x higher than the baseline.
    OR_score = max(0, OR_score - np.log(3))
    
    # rule R2
    # Harmonics of BPFI (1x, 2x, 3x) with sidebands spaced by shaft rotation frequency (fr).
    IR_score = tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFI"], bg_hz=0.02 * ff["BPFI"] * 2)
    # Amplitude of BPFI harmonics is 3x higher than the baseline.
    IR_score = max(0, IR_score - np.log(3))
    
    # rule R3
    # Harmonics of BSF (1x, 2x, 3x) modulated by FTF.
    B_score = tb.sideband_snr(f, S, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=0.02 * ff["BSF"], bg_hz=0.02 * ff["BSF"] * 2)
    # Amplitude of BSF harmonics is 2x higher than the baseline.
    B_score = max(0, B_score - np.log(2))
    
    # rule R4
    # Increased kurtosis in the frequency band around BPFO.
    lo, hi, sk = tb.kurtogram_band(bp_filtered_x, resampled_fs, max_level=5, min_width=0.5 * ff["fr"])
    kurtosis_band_x = tb.bandpass(bp_filtered_x, resampled_fs, lo, hi)
    kurtosis_score = tb.kurtosis(kurtosis_band_x) - 3  # kurtosis of Gaussian is 3
    # Kurtosis value is 1.5x higher than the baseline.
    kurtosis_score = max(0, kurtosis_score - np.log(1.5))
    
    # Combine R1 and R4 scores for OR
    OR_score += kurtosis_score
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

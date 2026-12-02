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
    # Resample signal to a constant angular rate (not required here as speed is assumed constant)
    # Apply a bandpass filter centered on a high-frequency resonance.
    x_bp = tb.bandpass(x, fs, ff["BPFO"] * 0.5, ff["BPFO"] * 2.0)
    # Demodulate the filtered signal to obtain the envelope.
    env = tb.envelope(x_bp, fs)
    # Calculate the power spectrum of the envelope.
    f_env, S_env = tb.envelope_spectrum(env, fs)
    
    # rule R1
    # Envelope spectrum peak amplitude at BPFO is at least 3x higher than the baseline amplitude at BPFO.
    snr_or, _ = tb.line_snr(f_env, S_env, ff["BPFO"], tol=0.02, bg_hz=8.0)
    # Sidebands spaced by shaft rotation frequency (fr).
    sideband_snr_or = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = snr_or * sideband_snr_or  # rule R1
    
    # rule R2
    # Envelope spectrum peak amplitude at BPFI is at least 3x higher than the baseline amplitude at BPFI.
    snr_ir, _ = tb.line_snr(f_env, S_env, ff["BPFI"], tol=0.02, bg_hz=8.0)
    # Sidebands spaced by shaft rotation frequency (fr).
    sideband_snr_ir = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = snr_ir * sideband_snr_ir  # rule R2
    
    # rule R3
    # Envelope spectrum peak amplitude at BSF is at least 3x higher than the baseline amplitude at BSF.
    snr_b, _ = tb.line_snr(f_env, S_env, ff["BSF"], tol=0.02, bg_hz=8.0)
    # Sidebands spaced by fundamental train frequency (FTF).
    sideband_snr_b = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = snr_b * sideband_snr_b  # rule R3
    
    # rule R4
    # Kurtosis value is 20% higher than the baseline kurtosis value.
    f_spec, S_spec = tb.spectrum(x, fs)
    kurtosis_band = tb.kurtogram_band(x, fs, max_level=5, min_width=8.0)
    kurtosis_value = tb.kurtosis(tb.bandpass(x, fs, kurtosis_band[0], kurtosis_band[1]))
    kurtosis_baseline = tb.kurtosis(x)
    kurtosis_score = 1.0 if kurtosis_value > 1.2 * kurtosis_baseline else 0.0  # rule R4
    
    # Combine scores for OR and IR (since R4 can indicate either)
    OR_score = max(OR_score, kurtosis_score)
    IR_score = max(IR_score, kurtosis_score)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

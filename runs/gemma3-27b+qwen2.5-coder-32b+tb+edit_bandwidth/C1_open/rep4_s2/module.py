import numpy as np
import scipy.signal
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
    # Preprocessing
    # rule preprocessing-1
    x_hp = tb.highpass(x, fs, 1.0)  # Remove low-frequency noise and DC offset
    
    # Determine the width of the demodulation band
    max_env_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    band_width = 3 * max_env_freq
    
    # rule preprocessing-2
    # Use the bandpass filter with the determined width centered at the maximum envelope frequency
    lo = max(0, max_env_freq - band_width / 2)
    hi = min(fs / 2, max_env_freq + band_width / 2)
    x_bp = tb.bandpass(x_hp, fs, lo, hi)
    
    # rule preprocessing-3
    f_env, S_env = tb.envelope_spectrum(x_bp, fs, prewhiten=True)
    
    # rule preprocessing-4
    rms_env = tb.rms(x_bp)
    
    # Fault evidence scoring
    scores = {"OR": 0.0, "IR": 0.0, "B": 0.0}
    
    # rule R1
    bpfo_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)
    bpfo_side_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=1.0)
    if bpfo_snr >= 3 and bpfo_side_snr >= 3:
        scores["OR"] = bpfo_snr * bpfo_side_snr
    
    # rule R2
    bpfi_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)
    bpfi_side_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=1.0)
    if bpfi_snr >= 3 and bpfi_side_snr >= 3:
        scores["IR"] = bpfi_snr * bpfi_side_snr
    
    # rule R3
    bsf_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02)
    bsf_side_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], tol_hz=1.0)
    if bsf_snr >= 3 and bsf_side_snr >= 3:
        scores["B"] = bsf_snr * bsf_side_snr
    
    # rule R4
    if rms_env >= 2 * tb.rms(x_hp):
        scores["OR"] += 1.0  # Increased RMS value is indicative of outer race fault
    
    return scores

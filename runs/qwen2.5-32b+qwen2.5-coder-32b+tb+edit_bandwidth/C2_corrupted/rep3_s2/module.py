import numpy as np
import scipy.signal
import dsp_toolbox as tb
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
    
    # Preprocessing
    # rule preprocessing-1
    env = tb.envelope(x, fs)  # Perform envelope analysis using high-frequency resonance technique
    
    # rule preprocessing-2
    lo, hi, sk = tb.kurtogram_band(env, fs, min_width=3 * (3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]))  # Apply band-pass filtering using spectral kurtosis
    
    # rule preprocessing-3
    f_env, S_env = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)  # Generate envelope spectrum using Hilbert transform
    
    # rule preprocessing-4
    # Constraint on the demodulation band is already handled by the kurtogram_band function with min_width
    
    # Rules
    # rule R1
    snr_OR = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)  # Harmonics k*BPFO, k=1..3 with tolerance +-2%
    sideband_snr_OR = tb.sideband_snr(f_env, S_env, ff["BPFO"], spacing=ff["fr"], tol_hz=1.0, bg_hz=4.0)  # Sidebands spaced by fr
    score_OR = snr_OR * sideband_snr_OR  # Amplitude at harmonics k*BPFO is greater than baseline by a factor of 10
    
    # rule R2
    snr_IR = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)  # Harmonics k*BPFI, k=1..3 with tolerance +-2%
    sideband_snr_IR = tb.sideband_snr(f_env, S_env, ff["BPFI"], spacing=ff["fr"], tol_hz=1.0, bg_hz=4.0)  # Sidebands spaced by fr
    score_IR = snr_IR * sideband_snr_IR  # Amplitude at harmonics k*BPFI is greater than baseline by a factor of 10
    
    # rule R3
    snr_B = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02)  # Harmonics k*BSF, k=1..3 with tolerance +-2%
    sideband_snr_B = tb.sideband_snr(f_env, S_env, ff["BSF"], spacing=ff["FTF"], tol_hz=1.0, bg_hz=4.0)  # Sidebands spaced by FTF
    score_B = snr_B * sideband_snr_B  # Amplitude at harmonics k*BSF is greater than baseline by a factor of 10
    
    return {"OR": score_OR, "IR": score_IR, "B": score_B}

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
    # rule preprocessing
    # Resample the signal at constant angular increments
    # Not implemented as it requires additional information on the angular position, which is not provided.
    
    # Apply band-pass filtering based on kurtosis
    lo, hi, sk = tb.kurtogram_band(x, fs, min_width=3*(3*max(ff["BPFO"], ff["BPFI"], 2*ff["BSF"]) + ff["fr"]))
    x_kurt = tb.bandpass(x, fs, lo, hi)
    
    # Perform envelope analysis
    f_env, S_env = tb.envelope_spectrum(x_kurt, fs, prewhiten=True)
    
    # rule R1
    # Fault: Outer Race, Base Frequency: BPFO, Domain: envelope_spectrum
    # Evidence: Harmonics k*BPFO, k=1..3, Modulation: Sidebands spaced by fr, Condition: Amplitude of harmonics is significantly higher than in healthy baseline
    OR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)
    OR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=1.0, bg_hz=4.0)
    OR_score = OR_harmonic_snr + OR_sideband_snr
    
    # rule R2
    # Fault: Inner Race, Base Frequency: BPFI, Domain: envelope_spectrum
    # Evidence: Harmonics k*BPFI, k=1..3, Modulation: Sidebands spaced by fr, Condition: Amplitude of harmonics is significantly higher than in healthy baseline
    IR_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)
    IR_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=1.0, bg_hz=4.0)
    IR_score = IR_harmonic_snr + IR_sideband_snr
    
    # rule R3
    # Fault: Ball, Base Frequency: 2*BSF, Domain: envelope_spectrum
    # Evidence: Harmonics k*2*BSF, k=1..3, Modulation: Sidebands spaced by fr, Condition: Amplitude of harmonics is significantly higher than in healthy baseline
    B_harmonic_snr = tb.harmonic_snr(f_env, S_env, 2*ff["BSF"], tol=0.02)
    B_sideband_snr = tb.sideband_snr(f_env, S_env, 2*ff["BSF"], ff["fr"], tol_hz=1.0, bg_hz=4.0)
    B_score = B_harmonic_snr + B_sideband_snr
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

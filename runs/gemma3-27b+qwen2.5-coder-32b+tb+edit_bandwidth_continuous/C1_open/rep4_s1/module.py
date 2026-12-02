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
    x_hp = tb.highpass(x, fs, 10)  # rule preprocessing.1
    
    # Determine the demodulation band
    max_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band = (max_freq, 3 * max_freq)  # rule preprocessing.5
    
    # Demodulate the signal
    x_env = tb.envelope(x_hp, fs, band=demod_band)  # rule preprocessing.2
    
    # Calculate the power spectrum of the demodulated signal
    f_env, S_env = tb.spectrum(x_env, fs)  # rule preprocessing.3
    
    # Calculate the RMS value of the demodulated signal
    rms_env = tb.rms(x_env)  # rule preprocessing.4
    
    # Rule R1: Outer Race Fault
    bpfo_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)  # rule R1
    bpfo_sidebands_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=0.02 * ff["BPFO"])
    OR_score = bpfo_snr + bpfo_sidebands_snr
    
    # Rule R2: Inner Race Fault
    bpfi_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)  # rule R2
    bpfi_sidebands_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=0.02 * ff["BPFI"])
    IR_score = bpfi_snr + bpfi_sidebands_snr
    
    # Rule R3: Ball Fault
    bsf_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02)  # rule R3
    bsf_sidebands_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], tol_hz=0.02 * ff["BSF"])
    B_score = bsf_snr + bsf_sidebands_snr
    
    # Rule R4: Increased RMS
    rms_score = 0.0 if rms_env == 0 else math.log(rms_env / tb.rms(x))  # rule R4
    if rms_env > 2 * tb.rms(x):
        rms_score = max(rms_score, math.log(2))
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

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
    hp_x = tb.highpass(x, fs, 10.0)  # rule 1: high-pass filter to remove low-frequency noise and DC offset
    
    # rule constraint on the demodulation band
    max_env_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_env_freq
    demod_band = (ff["fr"] - demod_band_width / 2, ff["fr"] + demod_band_width / 2)
    
    # rule 2: demodulate the signal using a bandpass filter centered at fr
    demod_x = tb.bandpass(hp_x, fs, demod_band[0], demod_band[1])
    
    # rule 3: calculate the power spectrum of the demodulated signal
    f_env, S_env = tb.envelope_spectrum(demod_x, fs, prewhiten=True)
    
    # rule 4: calculate the RMS value of the demodulated signal
    rms_demod = tb.rms(demod_x)
    
    # rule R1: evidence for outer race fault
    bpfo_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)  # rule 1: harmonic SNR of BPFO
    bpfo_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=1.0)  # rule 1: sideband SNR of BPFO
    OR_score = bpfo_snr + bpfo_sideband_snr
    
    # rule R2: evidence for inner race fault
    bpfi_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)  # rule 2: harmonic SNR of BPFI
    bpfi_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=1.0)  # rule 2: sideband SNR of BPFI
    IR_score = bpfi_snr + bpfi_sideband_snr
    
    # rule R3: evidence for ball fault
    bsf_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02)  # rule 3: harmonic SNR of BSF
    bsf_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], tol_hz=1.0)  # rule 3: sideband SNR of BSF
    B_score = bsf_snr + bsf_sideband_snr
    
    # rule R4: evidence for outer race fault from RMS
    RMS_score = 0.0 if rms_demod == 0 else (rms_demod / tb.rms(x) - 1)  # rule 4: RMS increase relative to baseline
    
    # Combine RMS score with harmonic scores
    OR_score += 1.0 if RMS_score >= 1.0 else 0.0  # rule R4: add 1 if RMS is at least 2 times the baseline RMS
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

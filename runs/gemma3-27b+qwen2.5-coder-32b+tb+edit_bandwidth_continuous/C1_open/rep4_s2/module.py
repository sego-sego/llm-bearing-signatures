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
    # rule preprocessing step 1
    x_hp = tb.highpass(x, fs, fc=5.0)  # Arbitrary low-frequency cut-off for high-pass filtering

    # rule preprocessing step 2
    max_harmonic_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_harmonic_freq
    lo = max(0, ff["fr"] - demod_band_width / 2)
    hi = min(fs / 2, ff["fr"] + demod_band_width / 2)
    x_demod = tb.bandpass(x_hp, fs, lo, hi)

    # rule preprocessing step 3
    f_env, S_env = tb.envelope_spectrum(x_demod, fs, band=(lo, hi), prewhiten=True)

    # rule preprocessing step 4
    rms_env = tb.rms(x_demod)

    # rule R1
    # rule R1 evidence
    bpfo_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)
    # rule R1 modulation
    bpfo_mod_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=1.0)
    # rule R1 condition
    bpfo_score = bpfo_snr + bpfo_mod_snr

    # rule R2
    # rule R2 evidence
    bpfi_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)
    # rule R2 modulation
    bpfi_mod_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=1.0)
    # rule R2 condition
    bpfi_score = bpfi_snr + bpfi_mod_snr

    # rule R3
    # rule R3 evidence
    bsf_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02)
    # rule R3 modulation
    bsf_mod_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], tol_hz=1.0)
    # rule R3 condition
    bsf_score = bsf_snr + bsf_mod_snr

    # rule R4
    # rule R4 evidence
    # rule R4 modulation
    # rule R4 condition
    rms_score = 0 if rms_env <= 0 else np.log(rms_env / tb.rms(x_hp))

    return {"OR": bpfo_score, "IR": bpfi_score, "B": bsf_score}

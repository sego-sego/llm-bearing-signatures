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
    # rule 1: Resample signal to a constant angular domain
    # This step is conceptually important but practically complex to implement without knowing the exact angular position.
    # For this implementation, we skip resampling and proceed with the given signal.

    # rule 2: Bandpass filter signal around hypothesized resonance frequency
    # Calculate the required band width for demodulation
    max_mod_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_mod_freq

    # rule 3: Demodulate the filtered signal
    # rule 4: Calculate the envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x, fs, prewhiten=True)

    # rule 5: Constraint on the demodulation band
    lo_env = max(0, max_mod_freq - demod_band_width / 2)
    hi_env = min(fs / 2, max_mod_freq + demod_band_width / 2)
    f_env, S_env = tb.envelope_spectrum(x, fs, band=(lo_env, hi_env), prewhiten=True)

    # rule R1: OR fault
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=1.0)

    # rule R2: IR fault
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=1.0)

    # rule R3: B fault (BSF)
    B_score_BSF = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02) + tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], tol_hz=1.0)

    # rule R3: B fault (FTF)
    f, S = tb.spectrum(x, fs)
    B_score_FTF = tb.harmonic_snr(f, S, ff["FTF"], tol=0.02)

    # rule R3: B fault (combined BSF and FTF)
    B_score = B_score_BSF + B_score_FTF

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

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
    # Resample signal to constant angular increments
    resampled_x = tb.highpass(x, fs, 1.0)  # rule preprocessing

    # Demodulate high-frequency resonance
    # Compute envelope spectrum
    max_env_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_env_freq
    lo, hi = tb.max_energy_band(resampled_x, fs, width=demod_band_width)
    env_spectrum, env_spec = tb.envelope_spectrum(resampled_x, fs, band=(lo, hi), prewhiten=True)  # rule preprocessing

    # rule R1
    bpfo_harmonic_snr = tb.harmonic_snr(env_spectrum, env_spec, ff["BPFO"], n_harm=5, tol=0.02)  # rule R1
    or_score = bpfo_harmonic_snr

    # rule R2
    bpfi_harmonic_snr = tb.harmonic_snr(env_spectrum, env_spec, ff["BPFI"], n_harm=5, tol=0.02)  # rule R2
    ir_score = bpfi_harmonic_snr

    # rule R3
    bsf_harmonic_snr = tb.harmonic_snr(env_spectrum, env_spec, ff["BSF"], n_harm=4, tol=0.02, bg_hz=ff["FTF"])  # rule R3
    b_score = bsf_harmonic_snr

    # rule R4
    spectrum, spec = tb.spectrum(resampled_x, fs)
    sideband_snr_or = tb.sideband_snr(spectrum, spec, ff["fr"], spacing=ff["BPFO"], n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R4
    or_score += sideband_snr_or

    return {"OR": or_score, "IR": ir_score, "B": b_score}

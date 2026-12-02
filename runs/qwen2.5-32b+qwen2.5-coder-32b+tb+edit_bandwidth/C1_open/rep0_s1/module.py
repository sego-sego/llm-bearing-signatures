import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Band-pass filter based on spectral kurtosis
    lo_kurt, hi_kurt, sk = tb.kurtogram_band(x, fs, min_width=3*(3*max(ff["BPFO"], ff["BPFI"], 2*ff["BSF"]) + ff["fr"]))
    # Demodulation band width constraint
    min_width_required = 3*(3*max(ff["BPFO"], ff["BPFI"], 2*ff["BSF"]) + ff["fr"])
    lo = max(lo_kurt, (fs - min_width_required) / 2)
    hi = min(hi_kurt, (fs + min_width_required) / 2)
    # Apply band-pass filter
    x_band = tb.bandpass(x, fs, lo, hi)
    # Generate the envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x_band, fs, band=(lo, hi), prewhiten=True)
    
    # rule R1
    OR_score = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0) + tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R2
    IR_score = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0) + tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    # rule R3
    B_score = tb.harmonic_snr(f_env, S_env, 2*ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0) + tb.sideband_snr(f_env, S_env, 2*ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

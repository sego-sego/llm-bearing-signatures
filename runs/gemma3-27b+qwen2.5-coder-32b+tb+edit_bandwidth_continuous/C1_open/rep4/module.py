import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing
    # rule preprocessing step 1
    x_hp = tb.highpass(x, fs, fc=5.0)  # arbitrary low cutoff for high-pass filter
    
    # rule preprocessing step 5
    max_harmonic_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_harmonic_freq
    
    # rule preprocessing step 2
    x_env = tb.envelope(x_hp, fs, band=(ff["fr"] - demod_band_width / 2, ff["fr"] + demod_band_width / 2))
    
    # rule preprocessing step 3
    f_env, S_env = tb.envelope_spectrum(x_env, fs)
    
    # rule preprocessing step 4
    rms_env = tb.rms(x_env)
    
    # Fault evidence scoring
    scores = {"OR": 0.0, "IR": 0.0, "B": 0.0}
    
    # rule R1
    bpfo_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    bpfo_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    if bpfo_harmonic_snr > 0 and bpfo_sideband_snr > 0:
        scores["OR"] = bpfo_harmonic_snr + bpfo_sideband_snr
    
    # rule R2
    bpfi_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    bpfi_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    if bpfi_harmonic_snr > 0 and bpfi_sideband_snr > 0:
        scores["IR"] = bpfi_harmonic_snr + bpfi_sideband_snr
    
    # rule R3
    bsf_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    bsf_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    if bsf_harmonic_snr > 0 and bsf_sideband_snr > 0:
        scores["B"] = bsf_harmonic_snr + bsf_sideband_snr
    
    # rule R4
    if rms_env > 2 * tb.rms(x_hp):
        scores["OR"] += 1.0  # Increased RMS value indicates potential OR fault
    
    return scores

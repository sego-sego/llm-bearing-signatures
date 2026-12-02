import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample signal to constant angular increments
    x = tb.bandpass(x, fs, 0.5 * ff["fr"], fs / 2)  # rule preprocessing step 1
    
    # Demodulate high-frequency resonance
    demod_band_width = 3 * max(3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"], 100)  # rule preprocessing step 2
    lo, hi = tb.max_energy_band(x, fs, demod_band_width, ff["fr"])
    lo, hi = max(lo, ff["fr"] / 2), min(hi, fs / 2 - ff["fr"] / 2)
    x_demod = tb.bandpass(x, fs, lo, hi)  # Ensure the band is at least 3 times the highest frequency of interest
    
    # Compute envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x_demod, fs, prewhiten=True)  # rule preprocessing step 3
    
    # rule R1
    bpfo_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=5, tol=0.02)  # rule R1 evidence
    bpfo_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=5, tol_hz=0.02 * ff["BPFO"], bg_hz=4.0)  # rule R1 modulation
    OR_score = np.exp(bpfo_harmonic_snr) * np.exp(bpfo_sideband_snr) if bpfo_harmonic_snr > np.log(3) else 0  # rule R1 condition
    
    # rule R2
    bpfi_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=5, tol=0.02)  # rule R2 evidence
    bpfi_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=5, tol_hz=0.02 * ff["BPFI"], bg_hz=4.0)  # rule R2 modulation
    IR_score = np.exp(bpfi_harmonic_snr) * np.exp(bpfi_sideband_snr) if bpfi_harmonic_snr > np.log(3) else 0  # rule R2 condition
    
    # rule R3
    bsf_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=4, tol=0.02)  # rule R3 evidence
    bsf_sideband_snr = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=4, tol_hz=0.02 * ff["BSF"], bg_hz=4.0)  # rule R3 modulation
    B_score = np.exp(bsf_harmonic_snr) * np.exp(bsf_sideband_snr) if bsf_harmonic_snr > np.log(2.5) else 0  # rule R3 condition
    
    # rule R4
    f_spec, S_spec = tb.spectrum(x, fs)
    sideband_snr_R4 = tb.sideband_snr(f_spec, S_spec, ff["fr"], ff["BPFO"], n_harm=5, tol_hz=0.02 * ff["fr"], bg_hz=4.0)  # rule R4 evidence and modulation
    OR_score_R4 = np.exp(sideband_snr_R4) if sideband_snr_R4 > np.log(2) else 0  # rule R4 condition
    
    # Combine scores for outer race
    OR_score = max(OR_score, OR_score_R4)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

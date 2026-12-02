import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing
    x_hp = tb.highpass(x, fs, 1.0)  # rule preprocessing step 1
    rms_value = tb.rms(x)  # rule preprocessing step 2
    _, env_spec = tb.envelope_spectrum(x_hp, fs, prewhiten=True)  # rule preprocessing step 3
    
    # Frequency resolution
    f_res = fs / len(x)
    
    # Helper function to calculate harmonic and sideband SNR
    def calculate_scores(f, S, base_freq, n_harm, sideband_spacing, tolerance, domain):
        harmonic_snr_val = tb.harmonic_snr(f, S, base_freq, n_harm=n_harm, tol=tolerance)  # rule R1, R2, R3
        sideband_snr_val = tb.sideband_snr(f, S, base_freq, sideband_spacing, n_harm=n_harm, tol_hz=2.0, bg_hz=4.0)  # rule R1, R2, R3
        if domain == "envelope_spectrum":
            return harmonic_snr_val + sideband_snr_val
        else:
            energy_base = np.sum(S[np.abs(f - base_freq) < base_freq * tolerance])  # rule R4, R5, R6
            energy_harmonics = sum(np.sum(S[np.abs(f - k * base_freq) < base_freq * tolerance]) for k in range(2, n_harm + 1))
            return (energy_harmonics / energy_base) if energy_base > 0 else 0
    
    # Calculate scores for each fault type
    OR_score = calculate_scores(_, env_spec, ff["BPFO"], 3, ff["fr"], 0.02, "envelope_spectrum")  # rule R1
    IR_score = calculate_scores(_, env_spec, ff["BPFI"], 3, ff["fr"], 0.02, "envelope_spectrum")  # rule R2
    B_score = calculate_scores(_, env_spec, ff["BSF"], 4, ff["fr"], 0.02, "envelope_spectrum")  # rule R3
    
    # Spectrum domain checks
    f, spec = tb.spectrum(x_hp, fs)  # Corrected to include fs argument
    OR_score += calculate_scores(f, spec, ff["BPFO"], 3, ff["fr"], 0.05, "spectrum")  # rule R4
    IR_score += calculate_scores(f, spec, ff["BPFI"], 3, ff["fr"], 0.05, "spectrum")  # rule R5
    B_score += calculate_scores(f, spec, ff["BSF"], 4, ff["fr"], 0.05, "spectrum")  # rule R6
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=fs / 100)
    x_bp = tb.bandpass(x, fs, lo, hi)
    f_env, S_env = tb.envelope_spectrum(x_bp, fs, band=(lo, hi), prewhiten=True)
    
    # rule R1
    f0_OR = ff["BPFO"]
    snr_OR = tb.harmonic_snr(f_env, S_env, f0_OR, n_harm=3, tol=0.02, bg_hz=8.0)
    sideband_snr_OR = tb.sideband_snr(f_env, S_env, f0_OR, spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    score_OR = np.exp(snr_OR + sideband_snr_OR) if not np.isnan(snr_OR) and not np.isnan(sideband_snr_OR) else 0.0
    
    # rule R2
    f0_IR = ff["BPFI"]
    snr_IR = tb.harmonic_snr(f_env, S_env, f0_IR, n_harm=3, tol=0.02, bg_hz=8.0)
    sideband_snr_IR = tb.sideband_snr(f_env, S_env, f0_IR, spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    score_IR = np.exp(snr_IR + sideband_snr_IR) if not np.isnan(snr_IR) and not np.isnan(sideband_snr_IR) else 0.0
    
    # rule R3
    f0_B = 2 * ff["BSF"]
    snr_B = tb.harmonic_snr(f_env, S_env, f0_B, n_harm=3, tol=0.02, bg_hz=8.0)
    sideband_snr_B = tb.sideband_snr(f_env, S_env, f0_B, spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    score_B = np.exp(snr_B + sideband_snr_B) if not np.isnan(snr_B) and not np.isnan(sideband_snr_B) else 0.0
    
    return {"OR": score_OR, "IR": score_IR, "B": score_B}

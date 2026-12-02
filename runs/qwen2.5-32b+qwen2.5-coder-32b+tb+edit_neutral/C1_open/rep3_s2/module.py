import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    kurt_band = tb.kurtogram_band(x, fs, max_level=5, min_width=1.0)
    x_env = tb.envelope(x, fs, band=kurt_band)

    # rule R1
    f, S_env = tb.envelope_spectrum(x_env, fs, prewhiten=True)
    BPFO = ff["BPFO"]
    OR_harmonics_snr = tb.harmonic_snr(f, S_env, BPFO, n_harm=3, tol=0.02)
    OR_sidebands_snr = tb.sideband_snr(f, S_env, BPFO, spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = OR_harmonics_snr + OR_sidebands_snr if np.isfinite(OR_harmonics_snr) and np.isfinite(OR_sidebands_snr) else 0.0

    # rule R2
    BPFI = ff["BPFI"]
    IR_harmonics_snr = tb.harmonic_snr(f, S_env, BPFI, n_harm=3, tol=0.02)
    IR_sidebands_snr = tb.sideband_snr(f, S_env, BPFI, spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = IR_harmonics_snr + IR_sidebands_snr if np.isfinite(IR_harmonics_snr) and np.isfinite(IR_sidebands_snr) else 0.0

    # rule R3
    BSF = ff["BSF"]
    B_harmonics_snr = tb.harmonic_snr(f, S_env, BSF, n_harm=3, tol=0.02)
    B_sidebands_snr = tb.sideband_snr(f, S_env, BSF, spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = B_harmonics_snr + B_sidebands_snr if np.isfinite(B_harmonics_snr) and np.isfinite(B_sidebands_snr) else 0.0

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

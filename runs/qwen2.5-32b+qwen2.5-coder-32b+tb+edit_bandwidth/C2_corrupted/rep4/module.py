import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample the raw data according to the shaft rotation frequency
    resampled_x = scipy.signal.resample_poly(x, int(fs / ff["fr"]), int(fs))
    resampled_fs = fs / ff["fr"]

    # rule preprocessing
    # Apply envelope analysis using high-frequency resonance
    max_bpfo_bpfi_2bsf = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_bpfo_bpfi_2bsf
    lo = max(ff["BPFO"] - demod_band_width / 2, 0)
    hi = min(ff["BPFO"] + demod_band_width / 2, resampled_fs / 2)
    env_spec = tb.envelope_spectrum(resampled_x, resampled_fs, band=(lo, hi), prewhiten=True)

    # rule preprocessing
    # Use bispectral analysis to identify nonlinear phase couplings
    # Not implemented as bispectral analysis is not directly used in scoring, only envelope spectrum

    # rule R1
    # Score for Outer Race fault
    or_harmonics_snr = tb.harmonic_snr(env_spec[0], env_spec[1], ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    or_sidebands_snr = tb.sideband_snr(env_spec[0], env_spec[1], ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    or_score = or_harmonics_snr + or_sidebands_snr

    # rule R2
    # Score for Inner Race fault
    ir_harmonics_snr = tb.harmonic_snr(env_spec[0], env_spec[1], ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    ir_sidebands_snr = tb.sideband_snr(env_spec[0], env_spec[1], ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    ir_score = ir_harmonics_snr + ir_sidebands_snr

    # rule R3
    # Score for Ball fault
    b_harmonics_snr = tb.harmonic_snr(env_spec[0], env_spec[1], ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    b_sidebands_snr = tb.sideband_snr(env_spec[0], env_spec[1], ff["BSF"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    b_score = b_harmonics_snr + b_sidebands_snr

    return {"OR": or_score, "IR": ir_score, "B": b_score}

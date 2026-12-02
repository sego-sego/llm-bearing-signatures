import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Demodulate the signal using a high-frequency resonance near the accelerometer's natural resonance
    # Generate the envelope spectrum using the Hilbert transform
    # Apply spectral kurtosis analysis to identify appropriate frequency bands for demodulation
    # Constraint on the demodulation band: its width must be at least three times the highest envelope frequency that the rules analyse, i.e. at least 3*(3*max(BPFO, BPFI, 2*BSF) + fr) Hz
    max_env_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    min_band_width = 3 * max_env_freq
    lo, hi, sk = tb.kurtogram_band(x, fs, min_width=min_band_width)
    f, S = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)

    # rule R1
    # Outer race defect, base frequency BPFO, harmonics k*BPFO, k=1..3, sidebands spaced by fr
    OR_harmonic_snr = tb.harmonic_snr(f, S, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    OR_sideband_snr = tb.sideband_snr(f, S, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = OR_harmonic_snr + OR_sideband_snr

    # rule R2
    # Inner race defect, base frequency BPFI, harmonics k*BPFI, k=1..3, sidebands spaced by fr
    IR_harmonic_snr = tb.harmonic_snr(f, S, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    IR_sideband_snr = tb.sideband_snr(f, S, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = IR_harmonic_snr + IR_sideband_snr

    # rule R3
    # Ball defect, base frequency BSF, harmonics k*BSF, k=1..3, sidebands spaced by FTF
    B_harmonic_snr = tb.harmonic_snr(f, S, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    B_sideband_snr = tb.sideband_snr(f, S, ff["BSF"], spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = B_harmonic_snr + B_sideband_snr

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

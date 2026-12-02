import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Demodulate the signal using a high-frequency resonance near the accelerometer's natural resonance
    # Generate the envelope spectrum using the Hilbert transform
    # Apply spectral kurtosis to identify appropriate frequency bands for demodulation
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=3*(3*max(ff["BPFO"], ff["BPFI"], 2*ff["BSF"]) + ff["fr"]))
    f, S = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)

    # rule R1
    OR_harmonics_snr = tb.harmonic_snr(f, S, ff["BPFO"], n_harm=3, tol=0.02, bg_hz=8.0)
    OR_sidebands_snr = tb.sideband_snr(f, S, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = (OR_harmonics_snr + OR_sidebands_snr) / 2.0

    # rule R2
    IR_harmonics_snr = tb.harmonic_snr(f, S, ff["BPFI"], n_harm=3, tol=0.02, bg_hz=8.0)
    IR_sidebands_snr = tb.sideband_snr(f, S, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = (IR_harmonics_snr + IR_sidebands_snr) / 2.0

    # rule R3
    B_harmonics_snr = tb.harmonic_snr(f, S, ff["BSF"], n_harm=3, tol=0.02, bg_hz=8.0)
    B_sidebands_snr = tb.sideband_snr(f, S, ff["BSF"], spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_harmonics_snr_2BSF, _ = tb.line_snr(f, S, 2*ff["BSF"], tol=0.02, bg_hz=8.0)
    B_score = (B_harmonics_snr + B_sidebands_snr + B_harmonics_snr_2BSF) / 3.0

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

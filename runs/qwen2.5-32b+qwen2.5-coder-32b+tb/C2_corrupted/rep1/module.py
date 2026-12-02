import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Demodulate the signal using a high-frequency resonance near the accelerometer's natural resonance
    # Generate the envelope spectrum using the Hilbert transform
    # Apply spectral kurtosis analysis to identify appropriate frequency bands for demodulation
    kurt_band = tb.kurtogram_band(x, fs, max_level=5)
    envelope_spectrum = tb.envelope_spectrum(x, fs, band=kurt_band, prewhiten=True)
    f, S = envelope_spectrum

    # rule R1
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    OR_score = tb.sideband_snr(f, S, BPFO, fr, n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R1

    # rule R2
    BPFI = ff["BPFI"]
    IR_score = tb.sideband_snr(f, S, BPFI, fr, n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R2

    # rule R3
    BSF = ff["BSF"]
    FTF = ff["FTF"]
    B_score = tb.sideband_snr(f, S, BSF, FTF, n_harm=3, tol_hz=1.0, bg_hz=4.0)  # rule R3

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

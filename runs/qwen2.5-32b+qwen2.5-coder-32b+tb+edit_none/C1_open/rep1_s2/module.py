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
    sk_band = tb.kurtogram_band(x, fs, max_level=5, min_width=1.0)
    lo, hi = sk_band[:2]
    envelope_spec = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)
    f, S = envelope_spec

    # rule R1
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    OR_score = tb.harmonic_snr(f, S, BPFO, n_harm=3, tol=0.02, bg_hz=8.0) + tb.sideband_snr(f, S, BPFO, fr, n_harm=3, tol_hz=0.02 * BPFO, bg_hz=4.0)
    OR_score = max(OR_score, 0)  # Ensure non-negative score

    # rule R2
    BPFI = ff["BPFI"]
    IR_score = tb.harmonic_snr(f, S, BPFI, n_harm=3, tol=0.02, bg_hz=8.0) + tb.sideband_snr(f, S, BPFI, fr, n_harm=3, tol_hz=0.02 * BPFI, bg_hz=4.0)
    IR_score = max(IR_score, 0)  # Ensure non-negative score

    # rule R3
    BSF = ff["BSF"]
    FTF = ff["FTF"]
    harmonic_snr_BSF = tb.harmonic_snr(f, S, BSF, n_harm=3, tol=0.02, bg_hz=8.0)
    line_snr_2BSF = tb.line_snr(f, S, 2 * BSF, tol=0.02, bg_hz=8.0)[0]  # Extract the ratio from the tuple
    sideband_snr_BSF = tb.sideband_snr(f, S, BSF, FTF, n_harm=3, tol_hz=0.02 * BSF, bg_hz=4.0)
    B_score = harmonic_snr_BSF + line_snr_2BSF + sideband_snr_BSF
    B_score = max(B_score, 0)  # Ensure non-negative score

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

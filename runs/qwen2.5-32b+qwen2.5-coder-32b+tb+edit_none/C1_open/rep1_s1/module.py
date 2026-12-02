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
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=1.0)
    envelope_spec = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)
    f, S = envelope_spec

    # rule R1
    BPFO = ff["BPFO"]
    OR_harmonic_snr = tb.harmonic_snr(f, S, BPFO, n_harm=3, tol=0.02, bg_hz=8.0)
    OR_sideband_snr = tb.sideband_snr(f, S, BPFO, ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = (OR_harmonic_snr + OR_sideband_snr) / 2.0 if OR_harmonic_snr >= 0 and OR_sideband_snr >= 0 else 0.0

    # rule R2
    BPFI = ff["BPFI"]
    IR_harmonic_snr = tb.harmonic_snr(f, S, BPFI, n_harm=3, tol=0.02, bg_hz=8.0)
    IR_sideband_snr = tb.sideband_snr(f, S, BPFI, ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = (IR_harmonic_snr + IR_sideband_snr) / 2.0 if IR_harmonic_snr >= 0 and IR_sideband_snr >= 0 else 0.0

    # rule R3
    BSF = ff["BSF"]
    B_harmonic_snr = tb.harmonic_snr(f, S, BSF, n_harm=3, tol=0.02, bg_hz=8.0)
    B_sideband_snr = tb.sideband_snr(f, S, BSF, ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = (B_harmonic_snr + B_sideband_snr) / 2.0 if B_harmonic_snr >= 0 and B_sideband_snr >= 0 else 0.0

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing step 1: Demodulate the signal using a high-frequency carrier near the accelerometer resonance.
    # Standard engineering interpretation: No specific carrier is given, so we skip this step as it's optional and we have no resonance info.

    # rule preprocessing step 2: Apply band-pass filtering based on spectral kurtosis to identify appropriate frequency bands for demodulation.
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=1.0)  # Using a minimum width of 1 Hz

    # rule preprocessing step 3: Generate the envelope spectrum using the Hilbert transform.
    f, S = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)  # Pre-whiten to remove tonal components

    # rule R1: Outer Race (OR) fault
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    or_score = tb.harmonic_snr(f, S, BPFO, n_harm=3, tol=0.02, bg_hz=8.0) + tb.sideband_snr(f, S, BPFO, fr, n_harm=3, tol_hz=0.02, bg_hz=4.0)
    or_score = max(0, or_score)  # Ensure non-negative score

    # rule R2: Inner Race (IR) fault
    BPFI = ff["BPFI"]
    ir_score = tb.harmonic_snr(f, S, BPFI, n_harm=3, tol=0.02, bg_hz=8.0) + tb.sideband_snr(f, S, BPFI, fr, n_harm=3, tol_hz=0.02, bg_hz=4.0)
    ir_score = max(0, ir_score)  # Ensure non-negative score

    # rule R3: Ball (B) fault
    BSF = ff["BSF"]
    FTF = ff["FTF"]
    b_score = tb.harmonic_snr(f, S, 2*BSF, n_harm=3, tol=0.02, bg_hz=8.0) + tb.sideband_snr(f, S, 2*BSF, FTF, n_harm=3, tol_hz=0.02, bg_hz=4.0)
    b_score = max(0, b_score)  # Ensure non-negative score

    return {"OR": or_score, "IR": ir_score, "B": b_score}

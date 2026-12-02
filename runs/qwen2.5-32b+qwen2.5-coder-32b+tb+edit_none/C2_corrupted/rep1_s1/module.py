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
    kurt_band = tb.kurtogram_band(x, fs, max_level=5, min_width=5.0)
    envelope_spec = tb.envelope_spectrum(x, fs, band=kurt_band, prewhiten=True)
    f, S = envelope_spec

    # rule R1
    # fault: OR, base_frequency: BPFO, domain: envelope_spectrum, evidence: harmonics k*BPFO, k=1..3, modulation: sidebands spaced by fr, condition: amplitude of harmonics is more than 2x baseline, tolerance: +-2% slip
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    OR_harmonic_snr = tb.harmonic_snr(f, S, BPFO, n_harm=3, tol=0.02, bg_hz=8.0)
    OR_sideband_snr = tb.sideband_snr(f, S, BPFO, spacing=fr, n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = np.exp(OR_harmonic_snr) * np.exp(OR_sideband_snr)

    # rule R2
    # fault: IR, base_frequency: BPFI, domain: envelope_spectrum, evidence: harmonics k*BPFI, k=1..3, modulation: sidebands spaced by fr, condition: amplitude of harmonics is more than 2x baseline, tolerance: +-2% slip
    BPFI = ff["BPFI"]
    IR_harmonic_snr = tb.harmonic_snr(f, S, BPFI, n_harm=3, tol=0.02, bg_hz=8.0)
    IR_sideband_snr = tb.sideband_snr(f, S, BPFI, spacing=fr, n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = np.exp(IR_harmonic_snr) * np.exp(IR_sideband_snr)

    # rule R3
    # fault: B, base_frequency: BSF, domain: envelope_spectrum, evidence: harmonics k*BSF, k=1..3, modulation: sidebands spaced by FTF, condition: amplitude of harmonics is more than 2x baseline, tolerance: +-2% slip
    BSF = ff["BSF"]
    FTF = ff["FTF"]
    B_harmonic_snr = tb.harmonic_snr(f, S, BSF, n_harm=3, tol=0.02, bg_hz=8.0)
    B_sideband_snr = tb.sideband_snr(f, S, BSF, spacing=FTF, n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = np.exp(B_harmonic_snr) * np.exp(B_sideband_snr)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

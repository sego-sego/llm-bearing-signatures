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
    kurt_band = tb.kurtogram_band(x, fs, max_level=5)
    if kurt_band is None:
        kurt_band = (0, fs/2)
    lo, hi = kurt_band[:2]
    env_spec = tb.envelope_spectrum(x, fs, band=(lo, hi), prewhiten=True)
    f, S = env_spec

    # rule R1
    bpfo = ff["BPFO"]
    bpfo_harmonics_snr = tb.harmonic_snr(f, S, bpfo, n_harm=3, tol=0.02, bg_hz=8.0)
    bpfo_sidebands_snr = tb.sideband_snr(f, S, bpfo, spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = max(bpfo_harmonics_snr, bpfo_sidebands_snr)

    # rule R2
    bpfi = ff["BPFI"]
    bpfi_harmonics_snr = tb.harmonic_snr(f, S, bpfi, n_harm=3, tol=0.02, bg_hz=8.0)
    bpfi_sidebands_snr = tb.sideband_snr(f, S, bpfi, spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = max(bpfi_harmonics_snr, bpfi_sidebands_snr)

    # rule R3
    bsf = ff["BSF"]
    bsf_harmonics_snr = tb.harmonic_snr(f, S, bsf, n_harm=3, tol=0.02, bg_hz=8.0)
    bsf_sidebands_snr = tb.sideband_snr(f, S, bsf, spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = max(bsf_harmonics_snr, bsf_sidebands_snr)

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

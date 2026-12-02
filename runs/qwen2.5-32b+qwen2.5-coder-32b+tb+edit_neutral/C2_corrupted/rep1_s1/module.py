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

    # Step 1: Spectral kurtosis analysis to find the optimal band
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=ff["fr"]/2)
    # Step 2: Band-pass filter the signal within the optimal band
    x_band = tb.bandpass(x, fs, lo, hi)
    # Step 3: Generate the envelope spectrum
    f_env, S_env = tb.envelope_spectrum(x_band, fs, prewhiten=True)

    # rule R1
    # Base frequency: BPFO, Domain: envelope_spectrum, Evidence: harmonics k*BPFO, k=1..3
    # Modulation: sidebands spaced by fr, Condition: amplitude of harmonics is more than 2x baseline, Tolerance: +-2% slip
    snr_or = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=ff["BPFO"]*0.02, bg_hz=ff["fr"]/2)
    score_or = np.exp(snr_or) if snr_or > 0 else 0

    # rule R2
    # Base frequency: BPFI, Domain: envelope_spectrum, Evidence: harmonics k*BPFI, k=1..3
    # Modulation: sidebands spaced by fr, Condition: amplitude of harmonics is more than 2x baseline, Tolerance: +-2% slip
    snr_ir = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=ff["BPFI"]*0.02, bg_hz=ff["fr"]/2)
    score_ir = np.exp(snr_ir) if snr_ir > 0 else 0

    # rule R3
    # Base frequency: BSF, Domain: envelope_spectrum, Evidence: harmonics k*BSF, k=1..3
    # Modulation: sidebands spaced by FTF, Condition: amplitude of harmonics is more than 2x baseline, Tolerance: +-2% slip
    snr_b = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=ff["BSF"]*0.02, bg_hz=ff["FTF"]/2)
    score_b = np.exp(snr_b) if snr_b > 0 else 0

    return {"OR": score_or, "IR": score_ir, "B": score_b}

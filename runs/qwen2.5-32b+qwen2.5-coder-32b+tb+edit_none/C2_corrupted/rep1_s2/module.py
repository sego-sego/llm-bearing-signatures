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
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=1.0)
    x_demod = tb.bandpass(x, fs, lo, hi)
    f_env, S_env = tb.envelope_spectrum(x_demod, fs, prewhiten=True)

    # rule R1
    # fault: OR, base_frequency: BPFO, domain: envelope_spectrum, evidence: harmonics k*BPFO, k=1..3
    # modulation: sidebands spaced by fr, condition: amplitude of harmonics is more than 2x baseline, tolerance: +-2% slip
    snr_or = tb.harmonic_snr(f_env, S_env, ff["BPFO"], n_harm=3, tol=0.02)
    sideband_snr_or = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    score_or = snr_or * sideband_snr_or

    # rule R2
    # fault: IR, base_frequency: BPFI, domain: envelope_spectrum, evidence: harmonics k*BPFI, k=1..3
    # modulation: sidebands spaced by fr, condition: amplitude of harmonics is more than 2x baseline, tolerance: +-2% slip
    snr_ir = tb.harmonic_snr(f_env, S_env, ff["BPFI"], n_harm=3, tol=0.02)
    sideband_snr_ir = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    score_ir = snr_ir * sideband_snr_ir

    # rule R3
    # fault: B, base_frequency: BSF, domain: envelope_spectrum, evidence: harmonics k*BSF, k=1..3
    # modulation: sidebands spaced by FTF, condition: amplitude of harmonics is more than 2x baseline, tolerance: +-2% slip
    snr_b = tb.harmonic_snr(f_env, S_env, ff["BSF"], n_harm=3, tol=0.02)
    sideband_snr_b = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    score_b = snr_b * sideband_snr_b

    return {"OR": score_or, "IR": score_ir, "B": score_b}

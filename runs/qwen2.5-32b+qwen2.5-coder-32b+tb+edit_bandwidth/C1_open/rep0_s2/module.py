import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Step 1: Demodulate the signal using a high-frequency carrier near the accelerometer resonance.
    # Assuming the carrier frequency is near the Nyquist rate, we use a high-pass filter.
    carrier_freq = fs / 2 - 100  # 100 Hz below Nyquist as a heuristic
    x_demodulated = tb.highpass(x, fs, carrier_freq)

    # Step 2: Apply band-pass filtering based on spectral kurtosis to identify appropriate frequency bands for demodulation.
    min_width = 3 * (3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"])
    lo_kurt, hi_kurt, _ = tb.kurtogram_band(x_demodulated, fs, min_width=min_width)

    # Step 3: Generate the envelope spectrum using the Hilbert transform.
    f_env, S_env = tb.envelope_spectrum(x, fs, band=(lo_kurt, hi_kurt), prewhiten=True)

    # rule R1
    # Fault: Outer Race (OR), Base frequency: BPFO, Domain: envelope_spectrum
    snr_BPFO = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)
    sideband_snr_OR = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], tol_hz=1.0)
    OR_score = snr_BPFO + sideband_snr_OR

    # rule R2
    # Fault: Inner Race (IR), Base frequency: BPFI, Domain: envelope_spectrum
    snr_BPFI = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)
    sideband_snr_IR = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], tol_hz=1.0)
    IR_score = snr_BPFI + sideband_snr_IR

    # rule R3
    # Fault: Ball (B), Base frequency: 2*BSF, Domain: envelope_spectrum
    snr_2BSF = tb.harmonic_snr(f_env, S_env, 2 * ff["BSF"], tol=0.02)
    sideband_snr_B = tb.sideband_snr(f_env, S_env, 2 * ff["BSF"], ff["FTF"], tol_hz=1.0)
    B_score = snr_2BSF + sideband_snr_B

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

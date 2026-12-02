import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Apply high-frequency resonance band-pass filtering
    x_bp = tb.bandpass(x, fs, 0.1, 5000)  # Arbitrary high-frequency limit for resonance
    
    # Perform envelope detection using high-frequency carrier signal
    env = tb.envelope(x_bp, fs)
    
    # Constraint on the demodulation band
    max_freq = 3 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]
    demod_band_width = 3 * max_freq
    lo = max(0, ff["fr"] - demod_band_width / 2)
    hi = min(fs / 2, ff["fr"] + demod_band_width / 2)
    env_spec_f, env_spec_S = tb.envelope_spectrum(env, fs, band=(lo, hi), prewhiten=True)
    
    # rule R1
    # Base frequency: BPFO, Domain: envelope_spectrum, Evidence: harmonics k*BPFO, k=1..3
    # Modulation: sidebands spaced by fr, Condition: amplitude at k*BPFO is more than 10 times higher than the healthy baseline
    # Tolerance: +-2%
    or_snr = tb.harmonic_snr(env_spec_f, env_spec_S, ff["BPFO"], n_harm=3, tol=0.02)
    or_sideband_snr = tb.sideband_snr(env_spec_f, env_spec_S, ff["BPFO"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = or_snr + or_sideband_snr
    
    # rule R2
    # Base frequency: BPFI, Domain: envelope_spectrum, Evidence: harmonics k*BPFI, k=1..3
    # Modulation: sidebands spaced by fr, Condition: amplitude at k*BPFI is more than 10 times higher than the healthy baseline
    # Tolerance: +-2%
    ir_snr = tb.harmonic_snr(env_spec_f, env_spec_S, ff["BPFI"], n_harm=3, tol=0.02)
    ir_sideband_snr = tb.sideband_snr(env_spec_f, env_spec_S, ff["BPFI"], spacing=ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = ir_snr + ir_sideband_snr
    
    # rule R3
    # Base frequency: 2*BSF, Domain: envelope_spectrum, Evidence: harmonics k*2*BSF, k=1..3
    # Modulation: sidebands spaced by FTF, Condition: amplitude at k*2*BSF is more than 10 times higher than the healthy baseline
    # Tolerance: +-2%
    b_snr = tb.harmonic_snr(env_spec_f, env_spec_S, 2 * ff["BSF"], n_harm=3, tol=0.02)
    b_sideband_snr = tb.sideband_snr(env_spec_f, env_spec_S, 2 * ff["BSF"], spacing=ff["FTF"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = b_snr + b_sideband_snr
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

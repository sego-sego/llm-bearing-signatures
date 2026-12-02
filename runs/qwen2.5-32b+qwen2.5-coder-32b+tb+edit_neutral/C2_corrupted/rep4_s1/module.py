import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Resample the raw data according to the shaft rotation frequency
    resampled_x = scipy.signal.resample_poly(x, int(fs / ff["fr"]), int(fs))
    resampled_fs = fs / ff["fr"]
    
    # Apply envelope analysis using high-frequency resonance
    env = tb.envelope(resampled_x, resampled_fs)
    
    # Use bispectral analysis to identify nonlinear phase couplings
    f, S_env = tb.envelope_spectrum(env, resampled_fs, prewhiten=True)
    
    # rule R1
    # Base frequency: BPFO, Domain: envelope_spectrum, Evidence: harmonics k*BPFO, k=1..3, Modulation: sidebands spaced by fr, Tolerance: +-2%
    BPFO_score = tb.harmonic_snr(f, S_env, ff["BPFO"], tol=0.02) + tb.sideband_snr(f, S_env, ff["BPFO"], spacing=ff["fr"], tol_hz=1.0)
    
    # rule R2
    # Base frequency: BPFI, Domain: envelope_spectrum, Evidence: harmonics k*BPFI, k=1..3, Modulation: sidebands spaced by fr, Tolerance: +-2%
    BPFI_score = tb.harmonic_snr(f, S_env, ff["BPFI"], tol=0.02) + tb.sideband_snr(f, S_env, ff["BPFI"], spacing=ff["fr"], tol_hz=1.0)
    
    # rule R3
    # Base frequency: BSF, Domain: envelope_spectrum, Evidence: harmonics k*BSF, k=1..3, Modulation: sidebands spaced by fr, Tolerance: +-2%
    BSF_score = tb.harmonic_snr(f, S_env, ff["BSF"], tol=0.02) + tb.sideband_snr(f, S_env, ff["BSF"], spacing=ff["fr"], tol_hz=1.0)
    
    return {"OR": BPFO_score, "IR": BPFI_score, "B": BSF_score}

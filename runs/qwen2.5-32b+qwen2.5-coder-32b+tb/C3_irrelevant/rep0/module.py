import numpy as np
import scipy.fft as fft
import scipy.signal as signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Compute envelope spectrum of the signal
    f, S = tb.envelope_spectrum(x, fs, prewhiten=True)
    
    # Calculate kurtosis of the time-domain signal
    kurtosis_value = tb.kurtosis(x)
    
    # rule R1
    # Fault: OR, Base frequency: BPFO, Domain: envelope_spectrum, Evidence: Harmonics k*BPFO, k=1..3, Modulation: Sidebands spaced by fr
    bpfo = ff["BPFO"]
    or_harmonic_snr = tb.harmonic_snr(f, S, bpfo, n_harm=3, tol=0.02, bg_hz=8.0)
    or_sideband_snr = tb.sideband_snr(f, S, bpfo, ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    or_score = or_harmonic_snr + or_sideband_snr
    
    # rule R2
    # Fault: IR, Base frequency: BPFI, Domain: envelope_spectrum, Evidence: Harmonics k*BPFI, k=1..3, Modulation: Sidebands spaced by fr
    bpfi = ff["BPFI"]
    ir_harmonic_snr = tb.harmonic_snr(f, S, bpfi, n_harm=3, tol=0.02, bg_hz=8.0)
    ir_sideband_snr = tb.sideband_snr(f, S, bpfi, ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    ir_score = ir_harmonic_snr + ir_sideband_snr
    
    # rule R3
    # Fault: B, Base frequency: BSF, Domain: envelope_spectrum, Evidence: Harmonics k*BSF, k=1..3, Modulation: Sidebands spaced by fr
    bsf = ff["BSF"]
    b_harmonic_snr = tb.harmonic_snr(f, S, bsf, n_harm=3, tol=0.02, bg_hz=8.0)
    b_sideband_snr = tb.sideband_snr(f, S, bsf, ff["fr"], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    b_score = b_harmonic_snr + b_sideband_snr
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

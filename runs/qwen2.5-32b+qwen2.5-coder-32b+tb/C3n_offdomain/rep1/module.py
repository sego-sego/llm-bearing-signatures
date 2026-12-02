import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_envelope = tb.envelope(x, fs)  # Apply envelope demodulation
    f, S = tb.envelope_spectrum(x_envelope, fs, prewhiten=True)  # Compute the spectrum of the demodulated signal

    # rule R1
    OR_score = tb.harmonic_snr(f, S, ff["BPFO"], n_harm=3, tol=0.02)  # Harmonics of BPFO with 2% tolerance

    # rule R2
    IR_score = tb.harmonic_snr(f, S, ff["BPFI"], n_harm=3, tol=0.02)  # Harmonics of BPFI with 2% tolerance

    # rule R3
    B_score = tb.harmonic_snr(f, S, ff["BSF"], n_harm=3, tol=0.02)  # Harmonics of BSF with 2% tolerance

    return {"OR": OR_score, "IR": IR_score, "B": B_score}

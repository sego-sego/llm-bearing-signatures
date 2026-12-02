import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_hp = tb.highpass(x, fs, 1.0)  # High-pass filter to remove low-frequency noise and DC offset
    f, S_env = tb.envelope_spectrum(x_hp, fs, prewhiten=True)  # Envelope spectrum after cepstral pre-whitening
    rms_env = tb.rms(x_hp)  # RMS value of the demodulated signal

    # rule R1
    bpfo_score = tb.harmonic_snr(f, S_env, ff["BPFO"], tol=0.02)  # SNR of BPFO and its harmonics

    # rule R2
    bpfi_score = tb.harmonic_snr(f, S_env, ff["BPFI"], tol=0.02)  # SNR of BPFI and its harmonics

    # rule R3
    bsf_score = tb.harmonic_snr(f, S_env, ff["BSF"], tol=0.02)  # SNR of BSF and its harmonics

    # rule R4
    rms_score = 1 if rms_env > 2 * tb.rms(x) else 0  # Increased RMS value compared to baseline

    return {"OR": bpfo_score + rms_score, "IR": bpfi_score, "B": bsf_score}

import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    x_filtered = tb.bandpass(x, fs, 10, 1000)  # Apply high-frequency resonance band-pass filtering
    envelope = tb.envelope(x_filtered, fs)  # Perform envelope detection using high-frequency carrier signal
    _, S = tb.envelope_spectrum(envelope, fs, prewhiten=True)  # Calculate envelope spectrum with cepstral pre-whitening

    f = np.fft.rfftfreq(len(x), d=1/fs)  # Frequency bins

    # rule R1
    BPFO = ff["BPFO"]
    snr_or = tb.sideband_snr(f, S, BPFO, ff["fr"], tol_hz=2*BPFO*0.02, bg_hz=8.0)  # Modulation sidebands spaced by fr
    score_or = np.exp(snr_or) if snr_or > 2.302585 else 0  # 10 times higher than healthy baseline (ln(10) ~ 2.302585)

    # rule R2
    BPFI = ff["BPFI"]
    snr_ir = tb.sideband_snr(f, S, BPFI, ff["fr"], tol_hz=2*BPFI*0.02, bg_hz=8.0)  # Modulation sidebands spaced by fr
    score_ir = np.exp(snr_ir) if snr_ir > 2.302585 else 0  # 10 times higher than healthy baseline

    # rule R3
    BSF = ff["BSF"]
    base_freq_B = 2 * BSF
    snr_b = tb.sideband_snr(f, S, base_freq_B, ff["FTF"], tol_hz=2*base_freq_B*0.02, bg_hz=8.0)  # Modulation sidebands spaced by FTF
    score_b = np.exp(snr_b) if snr_b > 2.302585 else 0  # 10 times higher than healthy baseline

    return {"OR": score_or, "IR": score_ir, "B": score_b}

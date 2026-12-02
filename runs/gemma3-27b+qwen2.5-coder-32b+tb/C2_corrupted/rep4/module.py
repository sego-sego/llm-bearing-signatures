import numpy as np
import scipy.signal
import scipy.fft
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing
    # rule preprocessing
    x_filtered = tb.bandpass(x, fs, 10, fs/2 - 10)  # Bandpass filter to reduce noise
    envelope = tb.envelope(x_filtered, fs)  # Envelope detection
    f_env, S_env = tb.envelope_spectrum(envelope, fs)  # Power spectrum of the envelope signal
    
    # Compute baseline spectrum
    f_base, S_base = tb.spectrum(x_filtered, fs)  # Spectrum of the filtered signal
    
    # Fault evidence scores
    scores = {"OR": 0.0, "IR": 0.0, "B": 0.0}
    
    # Rule R1: Outer Race (OR) fault
    # rule R1
    bpfo = ff["BPFO"]
    fr = ff["fr"]
    bpfo_harmonics = [bpfo * k for k in range(1, 4)]
    bpfo_snr = tb.harmonic_snr(f_env, S_env, bpfo, tol=0.02)
    bpfo_sideband_snr = tb.sideband_snr(f_base, S_base, fr, bpfo, tol_hz=0.02 * bpfo, bg_hz=8.0)
    if bpfo_snr > 0 and bpfo_sideband_snr > 0:
        bpfo_line, _ = tb.line_amplitude(f_env, S_env, bpfo, tol=0.02)
        median_bg = np.median(S_env[(f_env >= bpfo - 8) & (f_env <= bpfo + 8)])
        if bpfo_line >= 3 * median_bg:
            scores["OR"] = bpfo_snr + bpfo_sideband_snr
    
    # Rule R2: Inner Race (IR) fault
    # rule R2
    bpfi = ff["BPFI"]
    bpfi_harmonics = [bpfi * k for k in range(1, 4)]
    bpfi_snr = tb.harmonic_snr(f_env, S_env, bpfi, tol=0.02)
    bpfi_sideband_snr = tb.sideband_snr(f_base, S_base, fr, bpfi, tol_hz=0.02 * bpfi, bg_hz=8.0)
    if bpfi_snr > 0 and bpfi_sideband_snr > 0:
        bpfi_line, _ = tb.line_amplitude(f_env, S_env, bpfi, tol=0.02)
        median_bg = np.median(S_env[(f_env >= bpfi - 8) & (f_env <= bpfi + 8)])
        if bpfi_line >= 3 * median_bg:
            scores["IR"] = bpfi_snr + bpfi_sideband_snr
    
    # Rule R3: Ball (B) fault
    # rule R3
    bsf = ff["BSF"]
    ftf = ff["FTF"]
    bsf_harmonics = [bsf * k for k in range(1, 4)]
    bsf_snr = tb.harmonic_snr(f_env, S_env, bsf, tol=0.02)
    bsf_sideband_snr = tb.sideband_snr(f_base, S_base, ftf, bsf, tol_hz=0.02 * bsf, bg_hz=8.0)
    if bsf_snr > 0 and bsf_sideband_snr > 0:
        bsf_line, _ = tb.line_amplitude(f_env, S_env, bsf, tol=0.02)
        median_bg = np.median(S_env[(f_env >= bsf - 8) & (f_env <= bsf + 8)])
        if bsf_line >= 3 * median_bg:
            scores["B"] = bsf_snr + bsf_sideband_snr
    
    # Rule R4: Outer Race (OR) fault using spectrum
    # rule R4
    or_sideband_snr = tb.sideband_snr(f_base, S_base, fr, bpfo, tol_hz=0.02 * bpfo, bg_hz=8.0)
    if or_sideband_snr > 0:
        std_bg = np.std(S_base[(f_base >= bpfo - 8) & (f_base <= bpfo + 8)])
        scores["OR"] += or_sideband_snr if or_sideband_snr > 2 * std_bg else 0
    
    return scores

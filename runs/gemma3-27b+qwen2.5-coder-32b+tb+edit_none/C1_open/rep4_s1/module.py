import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing
    # rule preprocessing
    hp_x = tb.highpass(x, fs, fc=1.0)  # High-pass filter to remove low-frequency noise and DC offset
    
    # rule R1, R2, R3
    # Demodulation using a bandpass filter centered at a hypothesized resonant frequency
    f_bpfo = ff["BPFO"]
    f_bpfi = ff["BPFI"]
    f_bsf = ff["BSF"]
    f_fr = ff["fr"]
    f_ftf = ff["FTF"]
    
    bpfo_band = (f_bpfo - 0.02 * f_bpfo, f_bpfo + 0.02 * f_bpfo)
    bpfi_band = (f_bpfi - 0.02 * f_bpfi, f_bpfi + 0.02 * f_bpfi)
    bsf_band = (f_bsf - 0.02 * f_bsf, f_bsf + 0.02 * f_bsf)
    
    bpfo_env = tb.envelope(hp_x, fs, band=bpfo_band)
    bpfi_env = tb.envelope(hp_x, fs, band=bpfi_band)
    bsf_env = tb.envelope(hp_x, fs, band=bsf_band)
    
    # Calculate the power spectrum of the demodulated signal
    # rule preprocessing
    f_bpfo_env, S_bpfo_env = tb.envelope_spectrum(bpfo_env, fs, prewhiten=True)
    f_bpfi_env, S_bpfi_env = tb.envelope_spectrum(bpfi_env, fs, prewhiten=True)
    f_bsf_env, S_bsf_env = tb.envelope_spectrum(bsf_env, fs, prewhiten=True)
    
    # Calculate the RMS value of the demodulated signal
    # rule preprocessing
    rms_bpfo_env = tb.rms(bpfo_env)
    rms_bpfi_env = tb.rms(bpfi_env)
    rms_bsf_env = tb.rms(bsf_env)
    
    # Rule R1: Outer Race Fault
    # rule R1
    snr_bpfo = tb.harmonic_snr(f_bpfo_env, S_bpfo_env, f_bpfo, n_harm=3, tol=0.02, bg_hz=8.0)
    OR_score = max(snr_bpfo, 0)  # Ensure non-negative score
    
    # Rule R2: Inner Race Fault
    # rule R2
    snr_bpfi = tb.harmonic_snr(f_bpfi_env, S_bpfi_env, f_bpfi, n_harm=3, tol=0.02, bg_hz=8.0)
    IR_score = max(snr_bpfi, 0)  # Ensure non-negative score
    
    # Rule R3: Ball Fault
    # rule R3
    snr_bsf = tb.harmonic_snr(f_bsf_env, S_bsf_env, f_bsf, n_harm=3, tol=0.02, bg_hz=8.0)
    B_score = max(snr_bsf, 0)  # Ensure non-negative score
    
    # Rule R4: Increased RMS value of the demodulated signal
    # rule R4
    rms_env = tb.rms(bpfo_env)  # Use bpfo_env as a representative demodulated signal
    RMS_score = 1 if rms_env >= 2 * tb.rms(x) else 0
    
    # Combine scores for OR and IR (since they share the same domain and base frequencies)
    OR_score = max(OR_score, RMS_score)
    IR_score = max(IR_score, RMS_score)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

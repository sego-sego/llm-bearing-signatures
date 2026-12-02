import numpy as np
import scipy.signal as signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Demodulate the signal using a high-frequency carrier near the accelerometer resonance.
    # Apply a band-pass filter to isolate the bearing characteristic frequencies.
    # Calculate the envelope spectrum using the Hilbert transform.
    lo = min(ff.values()) - 10
    hi = max(ff.values()) + 10
    x_filtered = tb.bandpass(x, fs, lo, hi, order=4)
    env_spec, _ = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)
    
    # rule R1
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    FTF = ff["FTF"]
    harmonics_snr_BPFO = tb.harmonic_snr(env_spec[0], env_spec[1], BPFO, n_harm=3, tol=0.02, bg_hz=8.0)
    sidebands_snr_BPFO = tb.sideband_snr(env_spec[0], env_spec[1], BPFO, spacing=[fr, FTF], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = harmonics_snr_BPFO + sidebands_snr_BPFO
    
    # rule R2
    BPFI = ff["BPFI"]
    harmonics_snr_BPFI = tb.harmonic_snr(env_spec[0], env_spec[1], BPFI, n_harm=3, tol=0.02, bg_hz=8.0)
    sidebands_snr_BPFI = tb.sideband_snr(env_spec[0], env_spec[1], BPFI, spacing=[fr], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = harmonics_snr_BPFI + sidebands_snr_BPFI
    
    # rule R3
    BSF = ff["BSF"]
    harmonics_snr_BSF = tb.harmonic_snr(env_spec[0], env_spec[1], BSF, n_harm=3, tol=0.02, bg_hz=8.0)
    sidebands_snr_BSF = tb.sideband_snr(env_spec[0], env_spec[1], BSF, spacing=[FTF], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = harmonics_snr_BSF + sidebands_snr_BSF
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

# Correct the sideband_snr calls to handle multiple spacings properly
def sideband_snr_multiple(f, S, fc, spacing, n_harm=3, tol_hz=1.0, bg_hz=4.0):
    total_snr = 0.0
    for s in spacing:
        total_snr += tb.sideband_snr(f, S, fc, spacing=s, n_harm=n_harm, tol_hz=tol_hz, bg_hz=bg_hz)
    return total_snr

def score_segment(x, fs, ff):
    # rule preprocessing
    # Demodulate the signal using a high-frequency carrier near the accelerometer resonance.
    # Apply a band-pass filter to isolate the bearing characteristic frequencies.
    # Calculate the envelope spectrum using the Hilbert transform.
    lo = min(ff.values()) - 10
    hi = max(ff.values()) + 10
    x_filtered = tb.bandpass(x, fs, lo, hi, order=4)
    env_spec, _ = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)
    
    # rule R1
    BPFO = ff["BPFO"]
    fr = ff["fr"]
    FTF = ff["FTF"]
    harmonics_snr_BPFO = tb.harmonic_snr(env_spec[0], env_spec[1], BPFO, n_harm=3, tol=0.02, bg_hz=8.0)
    sidebands_snr_BPFO = sideband_snr_multiple(env_spec[0], env_spec[1], BPFO, spacing=[fr, FTF], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    OR_score = harmonics_snr_BPFO + sidebands_snr_BPFO
    
    # rule R2
    BPFI = ff["BPFI"]
    harmonics_snr_BPFI = tb.harmonic_snr(env_spec[0], env_spec[1], BPFI, n_harm=3, tol=0.02, bg_hz=8.0)
    sidebands_snr_BPFI = sideband_snr_multiple(env_spec[0], env_spec[1], BPFI, spacing=[fr], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    IR_score = harmonics_snr_BPFI + sidebands_snr_BPFI
    
    # rule R3
    BSF = ff["BSF"]
    harmonics_snr_BSF = tb.harmonic_snr(env_spec[0], env_spec[1], BSF, n_harm=3, tol=0.02, bg_hz=8.0)
    sidebands_snr_BSF = sideband_snr_multiple(env_spec[0], env_spec[1], BSF, spacing=[FTF], n_harm=3, tol_hz=1.0, bg_hz=4.0)
    B_score = harmonics_snr_BSF + sidebands_snr_BSF
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

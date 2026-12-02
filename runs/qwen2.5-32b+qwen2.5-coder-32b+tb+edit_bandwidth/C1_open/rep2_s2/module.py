import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    lo = 0.1 * fs  # Arbitrary low cut-off for high-frequency resonance band-pass filtering
    hi = 2 * max(ff["BPFO"], ff["BPFI"], 2 * ff["BSF"]) + ff["fr"]  # High cut-off based on rule constraint
    x_filtered = tb.bandpass(x, fs, lo, hi)  # Apply high-frequency resonance band-pass filtering
    
    # rule envelope detection
    env_spec = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)  # Envelope spectrum with cepstral pre-whitening
    
    # rule harmonic analysis
    snr_OR = tb.harmonic_snr(env_spec[0], env_spec[1], ff["BPFO"], tol=0.02)  # Harmonics SNR for outer race
    snr_IR = tb.harmonic_snr(env_spec[0], env_spec[1], ff["BPFI"], tol=0.02)  # Harmonics SNR for inner race
    snr_B = tb.harmonic_snr(env_spec[0], env_spec[1], 2 * ff["BSF"], tol=0.02)  # Harmonics SNR for ball fault
    
    # rule sideband analysis
    snr_sidebands_OR = tb.sideband_snr(env_spec[0], env_spec[1], ff["BPFO"], ff["fr"], tol_hz=1.0)  # Sidebands SNR for outer race
    snr_sidebands_IR = tb.sideband_snr(env_spec[0], env_spec[1], ff["BPFI"], ff["fr"], tol_hz=1.0)  # Sidebands SNR for inner race
    snr_sidebands_B = tb.sideband_snr(env_spec[0], env_spec[1], 2 * ff["BSF"], ff["FTF"], tol_hz=1.0)  # Sidebands SNR for ball fault
    
    # rule scoring
    score_OR = np.nan_to_num(snr_OR + snr_sidebands_OR)  # Combine harmonic and sideband SNR for outer race
    score_IR = np.nan_to_num(snr_IR + snr_sidebands_IR)  # Combine harmonic and sideband SNR for inner race
    score_B = np.nan_to_num(snr_B + snr_sidebands_B)  # Combine harmonic and sideband SNR for ball fault
    
    return {"OR": score_OR, "IR": score_IR, "B": score_B}

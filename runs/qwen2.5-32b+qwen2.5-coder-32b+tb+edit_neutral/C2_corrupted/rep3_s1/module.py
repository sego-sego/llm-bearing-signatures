import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing
    # Perform envelope analysis using high-frequency resonance technique
    # Apply band-pass filtering using spectral kurtosis
    lo, hi, sk = tb.kurtogram_band(x, fs, max_level=5, min_width=1.0)
    x_band = tb.bandpass(x, fs, lo, hi)
    
    # Generate envelope spectrum using Hilbert transform
    f_env, S_env = tb.envelope_spectrum(x_band, fs, prewhiten=True)
    
    # rule R1
    # fault: OR, base_frequency: BPFO, evidence: Harmonics k*BPFO, k=1..3
    # modulation: Sidebands spaced by fr, condition: Amplitude at harmonics k*BPFO is greater than baseline by a factor of 10
    # tolerance: +-2%, confidence: 0.9
    snr_or = tb.sideband_snr(f_env, S_env, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFO"], bg_hz=8.0)
    score_or = np.exp(snr_or) if snr_or > 0 else 0.0
    
    # rule R2
    # fault: IR, base_frequency: BPFI, evidence: Harmonics k*BPFI, k=1..3
    # modulation: Sidebands spaced by fr, condition: Amplitude at harmonics k*BPFI is greater than baseline by a factor of 10
    # tolerance: +-2%, confidence: 0.9
    snr_ir = tb.sideband_snr(f_env, S_env, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02 * ff["BPFI"], bg_hz=8.0)
    score_ir = np.exp(snr_ir) if snr_ir > 0 else 0.0
    
    # rule R3
    # fault: B, base_frequency: BSF, evidence: Harmonics k*BSF, k=1..3
    # modulation: Sidebands spaced by FTF, condition: Amplitude at harmonics k*BSF is greater than baseline by a factor of 10
    # tolerance: +-2%, confidence: 0.8
    snr_b = tb.sideband_snr(f_env, S_env, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=0.02 * ff["BSF"], bg_hz=8.0)
    score_b = np.exp(snr_b) if snr_b > 0 else 0.0
    
    return {"OR": score_or, "IR": score_ir, "B": score_b}

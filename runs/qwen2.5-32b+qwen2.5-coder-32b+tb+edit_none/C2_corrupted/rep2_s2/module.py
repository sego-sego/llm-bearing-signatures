import numpy as np
import scipy.signal
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # Preprocessing
    # rule preprocessing
    x = tb.bandpass(x, fs, 0, fs/2)  # Ensure full bandpass
    kurtosis_band = tb.kurtogram_band(x, fs, max_level=5, min_width=1.0)
    x_band = tb.bandpass(x, fs, kurtosis_band[0], kurtosis_band[1])
    envelope_spec = tb.envelope_spectrum(x_band, fs, prewhiten=True)
    
    # rule R1
    OR_score = tb.sideband_snr(envelope_spec[0], envelope_spec[1], ff["BPFO"], ff["fr"], n_harm=3, tol_hz=0.02*fs/len(x), bg_hz=8.0)
    
    # rule R2
    IR_score = tb.sideband_snr(envelope_spec[0], envelope_spec[1], ff["BPFI"], ff["fr"], n_harm=3, tol_hz=0.02*fs/len(x), bg_hz=8.0)
    
    # rule R3
    B_score = tb.sideband_snr(envelope_spec[0], envelope_spec[1], 2*ff["BSF"], ff["fr"], n_harm=3, tol_hz=0.02*fs/len(x), bg_hz=8.0)
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

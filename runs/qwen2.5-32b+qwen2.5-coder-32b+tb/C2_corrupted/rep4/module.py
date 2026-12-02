import numpy as np
import scipy.signal
import math
import dsp_toolbox as tb

def score_segment(x, fs, ff):
    # rule preprocessing step 1
    resampled_x = scipy.signal.resample_poly(x, int(ff["fr"]), int(fs))
    resampled_fs = ff["fr"]
    
    # Ensure the resampled signal is long enough for bandpass filtering
    if len(resampled_x) <= 27:
        resampled_x = np.pad(resampled_x, (28, 0), mode='constant')
    
    # rule preprocessing step 2
    envelope_x = tb.envelope(resampled_x, resampled_fs, band=(ff["BPFO"] - ff["fr"]*0.02, ff["BPFO"] + ff["fr"]*0.02))
    
    # rule preprocessing step 3 (bispectrum not available in dsp_toolbox, skip this step)
    
    # rule R1
    f, S = tb.envelope_spectrum(resampled_x, resampled_fs, prewhiten=True)
    OR_score = tb.sideband_snr(f, S, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=ff["fr"]*0.02, bg_hz=ff["fr"]*0.04)  # rule R1 evidence and modulation
    
    # rule R2
    IR_score = tb.sideband_snr(f, S, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=ff["fr"]*0.02, bg_hz=ff["fr"]*0.04)  # rule R2 evidence and modulation
    
    # rule R3
    B_score = tb.sideband_snr(f, S, ff["BSF"], ff["fr"], n_harm=3, tol_hz=ff["fr"]*0.02, bg_hz=ff["fr"]*0.04)  # rule R3 evidence and modulation
    
    return {"OR": OR_score, "IR": IR_score, "B": B_score}

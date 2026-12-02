import numpy as np
import scipy.signal as spsig
import dsp_toolbox as tb
import math

def score_segment(x, fs, ff):
    """
    x  : 1-D numpy float array, one accelerometer record (about 1 s)
    fs : sampling rate, Hz (float)
    ff : dict of float, characteristic frequencies of this bearing at this speed, in Hz:
         ff["fr"]   shaft rotation frequency
         ff["FTF"]  fundamental train (cage) frequency
         ff["BPFO"] ball pass frequency, outer race
         ff["BPFI"] ball pass frequency, inner race
         ff["BSF"]  ball spin frequency
    returns dict {"OR": float, "IR": float, "B": float}
        each value is a fault-evidence score; larger means stronger evidence for that fault.
        Scores need not be calibrated: the caller standardises each score against
        healthy-machine records and declares a fault when a standardised score exceeds 3.
    """
    # rule preprocessing
    x_filtered = tb.bandpass(x, fs, 10, fs/2)  # Bandpass filter the accelerometer signal
    rms_value = tb.rms(x_filtered)  # Calculate the RMS value of the signal
    f_env, S_env = tb.envelope_spectrum(x_filtered, fs, prewhiten=True)  # Compute the envelope spectrum
    
    # rule R1
    or_bpfo_snr = tb.harmonic_snr(f_env, S_env, ff["BPFO"], tol=0.02)  # Harmonics of BPFO (1x, 2x, 3x)
    or_score = or_bpfo_snr if or_bpfo_snr > 3 else 0  # Condition: Amplitude of BPFO harmonics is > 3x the baseline RMS value
    
    # rule R2
    ir_bpfi_snr = tb.harmonic_snr(f_env, S_env, ff["BPFI"], tol=0.02)  # Harmonics of BPFI (1x, 2x, 3x)
    ir_score = ir_bpfi_snr if ir_bpfi_snr > 3 else 0  # Condition: Amplitude of BPFI harmonics is > 3x the baseline RMS value
    
    # rule R3
    bsf_harmonic_snr = tb.harmonic_snr(f_env, S_env, ff["BSF"], tol=0.02)  # Harmonics of BSF (1x, 2x, 3x)
    bsf_2x_snr = tb.line_snr(f_env, S_env, 2*ff["BSF"], tol=0.02)  # 2xBSF
    b_score = (bsf_harmonic_snr + bsf_2x_snr) / 2 if (bsf_harmonic_snr > 3 and bsf_2x_snr > 3) else 0  # Condition: Amplitude of BSF harmonics and 2xBSF is > 3x the baseline RMS value
    
    # rule R4
    f, S = tb.spectrum(x_filtered, fs)  # Spectrum of the filtered signal
    or_sideband_snr = tb.sideband_snr(f, S, ff["fr"], ff["BPFO"], tol_hz=0.02*ff["BPFO"])  # Sidebands around fr at +/- BPFO
    or_score += or_sideband_snr if or_sideband_snr > 2 else 0  # Condition: Sideband amplitudes are > 2x the baseline RMS value
    
    # rule R5
    ir_sideband_snr = tb.sideband_snr(f, S, ff["fr"], ff["BPFI"], tol_hz=0.02*ff["BPFI"])  # Sidebands around fr at +/- BPFI
    ir_score += ir_sideband_snr if ir_sideband_snr > 2 else 0  # Condition: Sideband amplitudes are > 2x the baseline RMS value
    
    return {"OR": or_score, "IR": ir_score, "B": b_score}

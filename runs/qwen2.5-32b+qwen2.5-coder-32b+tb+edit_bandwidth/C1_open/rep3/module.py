import numpy as np
import scipy.signal as spsig
import math
import dsp_toolbox as tb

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
    # Preprocessing
    # rule preprocessing
    env_full = tb.envelope(x, fs)  # Envelope of the full signal
    sk_band = tb.kurtogram_band(x, fs, min_width=3 * max(3 * ff["BPFO"], 3 * ff["BPFI"], 2 * ff["BSF"]) + ff["fr"])  # Band with highest spectral kurtosis
    band_pass = tb.bandpass(x, fs, sk_band[0], sk_band[1])  # Band-pass filter the signal
    env_band = tb.envelope(band_pass, fs)  # Envelope of the band-pass filtered signal

    # Calculate envelope spectra
    # rule preprocessing
    f_env_full, S_env_full = tb.envelope_spectrum(env_full, fs, prewhiten=True)  # Envelope spectrum of the full signal
    f_env_band, S_env_band = tb.envelope_spectrum(env_band, fs, prewhiten=True)  # Envelope spectrum of the band-pass filtered signal

    # Fault evidence scoring
    scores = {}

    # Outer Race Fault (OR)
    # rule R1
    harmonics_snr_full = tb.harmonic_snr(f_env_full, S_env_full, ff["BPFO"], n_harm=3, tol=0.02)
    sidebands_snr_full = tb.sideband_snr(f_env_full, S_env_full, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0)
    harmonics_snr_band = tb.harmonic_snr(f_env_band, S_env_band, ff["BPFO"], n_harm=3, tol=0.02)
    sidebands_snr_band = tb.sideband_snr(f_env_band, S_env_band, ff["BPFO"], ff["fr"], n_harm=3, tol_hz=1.0)
    scores["OR"] = max(harmonics_snr_full, harmonics_snr_band) + max(sidebands_snr_full, sidebands_snr_band)

    # Inner Race Fault (IR)
    # rule R2
    harmonics_snr_full = tb.harmonic_snr(f_env_full, S_env_full, ff["BPFI"], n_harm=3, tol=0.02)
    sidebands_snr_full = tb.sideband_snr(f_env_full, S_env_full, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0)
    harmonics_snr_band = tb.harmonic_snr(f_env_band, S_env_band, ff["BPFI"], n_harm=3, tol=0.02)
    sidebands_snr_band = tb.sideband_snr(f_env_band, S_env_band, ff["BPFI"], ff["fr"], n_harm=3, tol_hz=1.0)
    scores["IR"] = max(harmonics_snr_full, harmonics_snr_band) + max(sidebands_snr_full, sidebands_snr_band)

    # Ball Fault (B)
    # rule R3
    harmonics_snr_full = tb.harmonic_snr(f_env_full, S_env_full, ff["BSF"], n_harm=3, tol=0.02)
    sidebands_snr_full = tb.sideband_snr(f_env_full, S_env_full, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0)
    harmonics_snr_band = tb.harmonic_snr(f_env_band, S_env_band, ff["BSF"], n_harm=3, tol=0.02)
    sidebands_snr_band = tb.sideband_snr(f_env_band, S_env_band, ff["BSF"], ff["FTF"], n_harm=3, tol_hz=1.0)
    scores["B"] = max(harmonics_snr_full, harmonics_snr_band) + max(sidebands_snr_full, sidebands_snr_band)

    return scores

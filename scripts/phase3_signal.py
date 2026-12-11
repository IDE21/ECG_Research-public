"""Signal operations shared by the unified preprocessing pipeline. Input arrays are leads by samples, in mV."""
import numpy as np
import scipy.signal

TARGET_FS = 400
SECONDS = 7
WINDOW = SECONDS * TARGET_FS
FLAT = 1e-6
BAND_HZ = (0.5, 40.0)
FILTER_ORDER = 3
SOS = scipy.signal.butter(FILTER_ORDER, BAND_HZ, btype="bandpass", fs=TARGET_FS, output="sos")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def is_short(samples, fs):
    return samples < SECONDS * fs


def central(signal, need):
    start = (signal.shape[1] - need) // 2
    return signal[:, start:start + need]


def has_flat_lead(signal, fs):
    """Return True when any lead is constant in the central 7 s. Computed in double precision."""
    window = central(np.asarray(signal, dtype=np.float64), SECONDS * fs)
    return bool((window.std(axis=1) < FLAT).any())


def limb_lead_residuals(signal, fs):
    """Return how far the stored leads are from Einthoven and Goldberger identities, relative to lead II."""
    i, ii, iii, avr = central(np.asarray(signal, dtype=np.float64), SECONDS * fs)[:4]
    norm = max(float(np.linalg.norm(ii)), 1e-9)
    return float(np.linalg.norm(i + iii - ii) / norm), float(np.linalg.norm(avr + (i + ii) / 2) / norm)


def transform(signal, fs):
    """Apply the unified chain and return the normalised 7 s window with its pre-normalisation SD in mV."""
    signal = np.asarray(signal, dtype=np.float64)
    if fs != TARGET_FS:
        signal = scipy.signal.resample_poly(signal, TARGET_FS, fs, axis=1, padtype="line")
    window = central(signal, WINDOW)
    window = window - window.mean(axis=1, keepdims=True)
    filtered = scipy.signal.sosfiltfilt(SOS, window, axis=1)
    scale = float(filtered.std())
    return (filtered / scale).astype(np.float32), scale

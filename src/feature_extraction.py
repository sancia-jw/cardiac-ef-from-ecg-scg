# feature_extraction.py
# -*- coding: utf-8 -*-
"""
EF% full-record feature extraction (library-heavy).

Reads:
- Excel metadata:
    C:\\CS\\DMD\\data\\Summary_Pub_Deidentified.xlsx
    Required columns: 'Patient ID', 'Sampling rate(Hz)', 'Ejection fraction (%)'

- Per-subject MAT files:
    C:\\CS\\DMD\\data\\MAT_Files\\MAT_Files\\{pid}-Vectors.mat

Writes:
- Feature table CSV:
    C:\\CS\\DMD\\results\\features.csv

What this script does (high-level):
1) Load each subject's ECG + SCG from the MAT file (best-effort channel picking).
2) Bandpass filter ECG/SCG.
3) Use NeuroKit2 to detect R-peaks and compute HRV features.
4) Compute ECG morphology (intervals + wave amplitudes).
5) Compute entropy/statistics blocks for ECG and SCG (AntroPy + scipy).
6) Compute SCG beat-level features around each R-peak (AO/AC heuristics -> PEP/LVET).
7) Compute SCG spectrum + a respiration proxy from SCG envelope.
8) Save everything into one row per subject.

Dependencies:
    pip install numpy pandas scipy neurokit2 antropy openpyxl

Run:
    python feature_extraction.py
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import antropy as ant
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat
from scipy.stats import kurtosis, skew

# ----------------------------- Config -----------------------------


@dataclass(frozen=True)
class Paths:
    root: Path = Path(r"C:\CS\DMD")

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def excel_path(self) -> Path:
        return self.data_dir / "Summary_Pub_Deidentified.xlsx"

    @property
    def mat_dir(self) -> Path:
        return self.data_dir / "MAT_Files" / "MAT_Files"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def out_csv(self) -> Path:
        return self.results_dir / "features.csv"


PATHS = Paths()

# Excel columns
COL_PID = "Patient ID"
COL_FS = "Sampling rate(Hz)"
COL_EF = "Ejection fraction (%)"

# Channel name patterns (order matters: we try earlier patterns first)
ECG_KEYS_PRIORITY: List[str] = [
    "Shimmer_D0CD_ECG_LARA_24BIT_CAL1",
    "Shimmer_D0CD_ECG_LLLA_24BIT_CAL1",
    "Shimmer_D0CD_ECG_LLRA_24BIT_CAL1",
    "Shimmer_D0CD_ECG_VxRL_24BIT_CAL1",
    "ECG",
    "LeadI",
    "LeadII",
    "ECG_Lead2",
]
SCG_PREF_PATTERNS: List[str] = [
    # prefer Z axis-ish first
    "SCG_Z",
    "ACC_Z",
    "Accel_Z",
    "ACC_LN_Z",
    "ECG_Accel_LN_Z",
    # then X
    "SCG_X",
    "ACC_X",
    "Accel_X",
    "ACC_LN_X",
    "ECG_Accel_LN_X",
    # then Y
    "SCG_Y",
    "ACC_Y",
    "Accel_Y",
    "ACC_LN_Y",
    "ECG_Accel_LN_Y",
    # generic fallback patterns
    "SCG",
    "Accel",
    "ACC",
]

# Filters
ECG_BAND = (0.5, 30.0)
SCG_BAND = (0.5, 25.0)
RESP_BAND = (0.1, 0.5)

# Beat window around R for SCG beat slicing
WIN_PRE = 0.20
WIN_POST = 0.60

# AO/AC search windows (relative to R-peak)
AO_WIN = (0.05, 0.15)
AC_WIN = (0.20, 0.45)

# R slope windows (around R peak)
R_SLOPE_PRE_S = 0.02
R_SLOPE_POST_S = 0.02

# Speed: use only middle chunk
MAX_SECONDS = 600.0  # reduce to 300.0 if needed

# Feature order (matches your header)
FEATURE_COLUMNS: List[str] = [
    "EF_percent",
    "mean_hr_bpm",
    "hr_std_bpm",
    "rr_mean_ms",
    "sdnn_ms",
    "rmssd_ms",
    "pnn50",
    "mad_ms",
    "lf_power",
    "hf_power",
    "lf_hf_ratio",
    "ectopic_like_frac",
    "RR_Shannon_Entropy",
    "RR_Permutation_Entropy",
    "RR_LempelZiv_Complexity",
    "RR_AppEnt",
    "RR_SampEnt",
    "QRS_dur_ms",
    "QT_ms",
    "QTc_ms",
    "R_amp",
    "P_amp",
    "T_amp",
    "Q_amp",
    "S_amp",
    "QRS_amp",
    "P_dur_ms",
    "T_dur_ms",
    "PR_interval_ms",
    "RT_interval_ms",
    "R_upstroke_slope",
    "R_downstroke_slope",
    "ECG_Shannon_Entropy",
    "ECG_Spectral_Entropy",
    "ECG_Permutation_Entropy",
    "ECG_LempelZiv_Complexity",
    "ECG_AppEnt",
    "ECG_SampEnt",
    "ECG_SVD_Entropy",
    "ECG_mean",
    "ECG_std",
    "ECG_median",
    "ECG_iqr",
    "ECG_min",
    "ECG_max",
    "ECG_ptp",
    "ECG_rms",
    "ECG_skew",
    "ECG_kurt",
    "ECG_hjorth_activity",
    "ECG_hjorth_mobility",
    "ECG_hjorth_complexity",
    "ECG_zero_cross_rate",
    "ECG_slope_sign_changes",
    "PEP_ms_med",
    "PEP_ms_IQR",
    "PEP_ms_sd",
    "PEP_ms_mean",
    "LVET_ms_med",
    "LVET_ms_IQR",
    "LVET_ms_sd",
    "LVET_ms_mean",
    "AO_amp_med",
    "AO_amp_IQR",
    "AC_amp_med",
    "AC_amp_IQR",
    "SCG_RMS_med",
    "SCG_RMS_IQR",
    "SCG_PTP_med",
    "SCG_PTP_IQR",
    "SCG_skew_med",
    "SCG_kurt_med",
    "SCG_total_power",
    "SCG_spec_centroid_hz",
    "SCG_spec_bw_hz",
    "SCG_dom_freq_hz",
    "Resp_freq_hz",
    "Resp_bpm",
    "SCG_Shannon_Entropy",
    "SCG_Spectral_Entropy",
    "SCG_Permutation_Entropy",
    "SCG_LempelZiv_Complexity",
    "SCG_AppEnt",
    "SCG_SampEnt",
    "SCG_SVD_Entropy",
    "SCG_mean",
    "SCG_std",
    "SCG_median",
    "SCG_iqr",
    "SCG_min",
    "SCG_max",
    "SCG_ptp",
    "SCG_rms",
    "SCG_skew",
    "SCG_kurt",
    "SCG_hjorth_activity",
    "SCG_hjorth_mobility",
    "SCG_hjorth_complexity",
    "SCG_zero_cross_rate",
    "SCG_slope_sign_changes",
]


def log(msg: str) -> None:
    print(msg)


# ----------------------------- Utilities -----------------------------


def to_float1d(x: object) -> np.ndarray:
    """
    Convert almost-anything into a 1D float numpy array.
    - Non-castable values become NaN.
    - If there are NaNs, do a simple linear interpolation (or zeros if too few points).
    """
    arr = np.asarray(x).ravel()
    out = np.empty(arr.size, dtype=float)

    for i, v in enumerate(arr):
        try:
            out[i] = float(v)
        except Exception:
            out[i] = np.nan

    if np.isnan(out).any():
        idx = np.arange(out.size)
        good = ~np.isnan(out)
        if good.sum() >= 2:
            out[~good] = np.interp(idx[~good], idx[good], out[good])
        else:
            out[~good] = 0.0
    return out


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    """Butterworth bandpass + filtfilt (zero-phase)."""
    x = np.asarray(x, dtype=float).ravel()
    ny = 0.5 * fs
    lo_n = max(lo / ny, 1e-6)
    hi_n = min(hi / ny, 0.999)
    b, a = signal.butter(order, [lo_n, hi_n], btype="band")
    return signal.filtfilt(b, a, x)


def load_mat(pid: str, cache: Dict[str, dict]) -> Optional[dict]:
    """Load one {pid}-Vectors.mat file with a tiny cache to avoid repeat disk reads."""
    if pid in cache:
        return cache[pid]

    path = PATHS.mat_dir / f"{pid}-Vectors.mat"
    if not path.exists():
        return None

    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    cache[pid] = mat
    return mat


def pick_channel(mat: dict, patterns: List[str], min_finite: int = 100) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """
    Pick a reasonable 1D numeric vector from a MAT dict.
    Strategy:
      1) Try keys that contain any preferred pattern.
      2) Fallback: first usable numeric vector.
    """
    if mat is None:
        return None, None

    keys = [k for k in mat.keys() if isinstance(k, str)]

    # try preferred patterns first
    for pat in patterns:
        for k in keys:
            if pat in k:
                sig = to_float1d(mat[k])
                if np.isfinite(sig).sum() > min_finite:
                    return sig, k

    # fallback: first numeric-ish vector
    for k in keys:
        v = mat[k]
        if isinstance(v, (np.ndarray, list)):
            sig = to_float1d(v)
            if np.isfinite(sig).sum() > min_finite:
                return sig, k

    return None, None


def rr_from_rpeaks(r_idx: np.ndarray, fs: float) -> np.ndarray:
    """RR intervals in seconds, with a simple physiological clip."""
    if r_idx is None or len(r_idx) < 2:
        return np.array([], dtype=float)

    r_sec = np.asarray(r_idx, dtype=float) / float(fs)
    rr = np.diff(r_sec)
    return rr[(rr > 0.25) & (rr < 2.5)]


def simple_ectopic_fraction(rr_s: np.ndarray, frac: float = 0.2) -> float:
    """
    Very rough ectopic proxy: fraction of RR intervals that deviate > frac from the median.
    This is not a clinical ectopic detector, just a stability-ish metric.
    """
    rr_s = np.asarray(rr_s, dtype=float)
    if rr_s.size == 0:
        return float("nan")
    med = np.median(rr_s)
    return float(np.mean(np.abs(rr_s - med) / med > frac))


# ----------------------------- SCG helpers -----------------------------


def beat_indices_around_r(
    n: int, r_idx: np.ndarray, pre_s: float, post_s: float, fs: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return beat start/end indices for segments around each R peak (only valid segments kept)."""
    w_pre = int(round(pre_s * fs))
    w_post = int(round(post_s * fs))
    starts = r_idx - w_pre
    ends = r_idx + w_post
    mask = (starts >= 0) & (ends < n)
    return starts[mask], ends[mask], mask


def detect_AO_AC_1beat(
    scg_seg: np.ndarray, fs: float, pre_s: float, ao_win: Tuple[float, float], ac_win: Tuple[float, float]
) -> Tuple[Optional[int], Optional[int], float, float]:
    """
    Heuristic AO/AC detector on one SCG beat segment.
    - Find AO as max(abs) in AO window.
    - Then find AC as a peak/trough in AC window, using AO sign as a hint.

    Returns:
      iAO, iAC (indices within scg_seg), AO_amp, AC_amp
    """
    scg_seg = np.asarray(scg_seg, dtype=float).ravel()

    ao_lo = int(round((pre_s + ao_win[0]) * fs))
    ao_hi = int(round((pre_s + ao_win[1]) * fs))
    ac_lo = int(round((pre_s + ac_win[0]) * fs))
    ac_hi = int(round((pre_s + ac_win[1]) * fs))

    ao_lo = max(0, ao_lo)
    ao_hi = min(len(scg_seg) - 1, ao_hi)
    ac_lo = max(0, ac_lo)
    ac_hi = min(len(scg_seg) - 1, ac_hi)

    if ao_hi <= ao_lo or ac_hi <= ac_lo:
        return None, None, float("nan"), float("nan")

    ao_slice = scg_seg[ao_lo:ao_hi]
    if ao_slice.size == 0:
        return None, None, float("nan"), float("nan")

    iAO = ao_lo + int(np.argmax(np.abs(ao_slice)))
    AO_amp = float(scg_seg[iAO])

    # crude sign hint for AC
    ao_sign = np.sign(AO_amp) if AO_amp != 0 else 1.0

    ac_slice = scg_seg[ac_lo:ac_hi]
    if ac_slice.size == 0:
        return iAO, None, AO_amp, float("nan")

    prom = np.std(ac_slice) * 0.2

    if ao_sign > 0:
        # if AO is positive, AC often shows as a negative deflection
        idxs, _ = signal.find_peaks(-ac_slice, prominence=prom)
        iAC_rel = int(idxs[0]) if idxs.size else int(np.argmin(ac_slice))
    else:
        idxs, _ = signal.find_peaks(ac_slice, prominence=prom)
        iAC_rel = int(idxs[0]) if idxs.size else int(np.argmax(ac_slice))

    iAC = ac_lo + iAC_rel
    AC_amp = float(scg_seg[iAC])
    return iAO, iAC, AO_amp, AC_amp


def spectral_features(x: np.ndarray, fs: float, band: Tuple[float, float]) -> Dict[str, float]:
    """Welch PSD features in a band: total power, centroid, bandwidth, dominant frequency."""
    x = np.asarray(x, dtype=float).ravel()
    f, pxx = signal.welch(x, fs=fs, nperseg=min(512, len(x)))
    mask = (f >= band[0]) & (f <= band[1])
    if not np.any(mask):
        return {"total_power": np.nan, "spec_centroid": np.nan, "spec_bw": np.nan, "dom_freq": np.nan}

    fb = f[mask]
    pb = pxx[mask]
    total_power = float(np.trapz(pb, fb))

    if pb.sum() > 0:
        centroid = float((fb * pb).sum() / pb.sum())
        bw = float(np.sqrt(((fb - centroid) ** 2 * pb).sum() / pb.sum()))
    else:
        centroid, bw = float("nan"), float("nan")

    dom_freq = float(fb[int(np.argmax(pb))])
    return {"total_power": total_power, "spec_centroid": centroid, "spec_bw": bw, "dom_freq": dom_freq}


def respiration_rate_proxy(scg: np.ndarray, fs: float) -> Tuple[float, float]:
    """
    Simple respiration proxy:
    1) Take Hilbert envelope of SCG.
    2) Bandpass envelope.
    3) Peak the PSD in RESP_BAND.

    Returns:
      resp_freq_hz, resp_bpm
    """
    scg = np.asarray(scg, dtype=float).ravel()

    env = np.abs(signal.hilbert(scg))
    b, a = signal.butter(2, [0.05 / (0.5 * fs), 1.0 / (0.5 * fs)], btype="band")
    env = signal.filtfilt(b, a, env)

    f, p = signal.welch(env, fs=fs, nperseg=min(512, len(env)))
    mask = (f >= RESP_BAND[0]) & (f <= RESP_BAND[1])
    if not np.any(mask):
        return np.nan, np.nan

    fb = f[mask]
    pb = p[mask]
    fr = float(fb[int(np.argmax(pb))])
    return fr, fr * 60.0


# ----------------------------- Stats / entropy block -----------------------------


def summarize_signal_1d(x: np.ndarray, fs: float, prefix: str) -> Dict[str, float]:
    """
    Basic stats + AntroPy entropies + Hjorth + zero-crossings + slope sign changes.
    If input is too short or all-NaN, returns NaNs for all fields.
    """
    x = np.asarray(x, dtype=float).ravel()
    out: Dict[str, float] = {}

    keys = [
        "mean",
        "std",
        "median",
        "iqr",
        "min",
        "max",
        "ptp",
        "rms",
        "skew",
        "kurt",
        "hjorth_activity",
        "hjorth_mobility",
        "hjorth_complexity",
        "zero_cross_rate",
        "slope_sign_changes",
        "Shannon_Entropy",
        "Spectral_Entropy",
        "Permutation_Entropy",
        "LempelZiv_Complexity",
        "AppEnt",
        "SampEnt",
        "SVD_Entropy",
    ]

    if x.size < 10 or not np.isfinite(x).any():
        for k in keys:
            out[f"{prefix}_{k}"] = np.nan
        return out

    x_centered = x - np.mean(x)

    out[f"{prefix}_mean"] = float(np.mean(x))
    out[f"{prefix}_std"] = float(np.std(x, ddof=1))
    out[f"{prefix}_median"] = float(np.median(x))
    q1, q3 = np.percentile(x, [25, 75])
    out[f"{prefix}_iqr"] = float(q3 - q1)
    out[f"{prefix}_min"] = float(np.min(x))
    out[f"{prefix}_max"] = float(np.max(x))
    out[f"{prefix}_ptp"] = float(np.ptp(x))
    out[f"{prefix}_rms"] = float(np.sqrt(np.mean(x**2)))
    out[f"{prefix}_skew"] = float(skew(x, bias=False))
    out[f"{prefix}_kurt"] = float(kurtosis(x, fisher=True, bias=False))

    # Hjorth
    activity = float(np.var(x))
    mob, comp = ant.hjorth_params(x_centered)
    out[f"{prefix}_hjorth_activity"] = activity
    out[f"{prefix}_hjorth_mobility"] = float(mob)
    out[f"{prefix}_hjorth_complexity"] = float(comp)

    # Zero crossings + slope sign changes
    out[f"{prefix}_zero_cross_rate"] = float(ant.num_zerocross(x_centered)) / x.size
    dx = np.diff(x_centered)
    out[f"{prefix}_slope_sign_changes"] = float(np.mean(np.diff(np.sign(dx)) != 0)) if dx.size >= 2 else np.nan

    # Entropy / complexity (best-effort; these can sometimes fail on weird inputs)
    out[f"{prefix}_Shannon_Entropy"] = float(ant.shannon_entropy(x_centered))
    out[f"{prefix}_Spectral_Entropy"] = float(
        ant.spectral_entropy(x_centered, sf=fs, method="welch", normalize=True)
    )
    out[f"{prefix}_Permutation_Entropy"] = float(ant.perm_entropy(x_centered, order=3, delay=1, normalize=True))

    # LZ expects a discrete sequence; we binarize around median
    bseq = (x_centered > np.median(x_centered)).astype(int)
    seq = "".join("1" if v else "0" for v in bseq)
    out[f"{prefix}_LempelZiv_Complexity"] = float(ant.lziv_complexity(seq, normalize=True))

    out[f"{prefix}_AppEnt"] = float(ant.app_entropy(x_centered))
    out[f"{prefix}_SampEnt"] = float(ant.sample_entropy(x_centered))
    out[f"{prefix}_SVD_Entropy"] = float(ant.svd_entropy(x_centered, order=3, delay=1, normalize=True))

    return out


# ----------------------------- ECG morphology helpers -----------------------------


def r_slopes(ecg_clean: np.ndarray, r_idx: np.ndarray, fs: float) -> Tuple[float, float]:
    """Median upstroke and downstroke slopes near R peak."""
    if r_idx is None or len(r_idx) == 0:
        return np.nan, np.nan

    pre = max(1, int(round(R_SLOPE_PRE_S * fs)))
    post = max(1, int(round(R_SLOPE_POST_S * fs)))

    up: List[float] = []
    down: List[float] = []
    n = len(ecg_clean)

    for r in r_idx:
        if r - pre < 0 or r + post >= n:
            continue
        up.append((ecg_clean[r] - ecg_clean[r - pre]) / (pre / fs))
        down.append((ecg_clean[r + post] - ecg_clean[r]) / (post / fs))

    if not up or not down:
        return np.nan, np.nan
    return float(np.median(up)), float(np.median(down))


def qrs_amplitudes(ecg_clean: np.ndarray, r_idx: np.ndarray, fs: float) -> Tuple[float, float, float]:
    """
    Compute:
      - Q_amp: minimum in a short window before R
      - S_amp: minimum in a short window after R
      - QRS_amp: abs(R - deepest(Q,S))

    Return medians across beats.
    """
    if r_idx is None or len(r_idx) == 0:
        return np.nan, np.nan, np.nan

    n = len(ecg_clean)
    fs = float(fs)

    q_pre = max(1, int(round(0.06 * fs)))   # 60 ms before R
    s_post = max(1, int(round(0.08 * fs)))  # 80 ms after R

    q_list: List[float] = []
    s_list: List[float] = []
    qrs_list: List[float] = []

    for r in r_idx.astype(int):
        if r <= 0 or r >= n - 1:
            continue

        r_val = float(ecg_clean[r])

        a = max(r - q_pre, 0)
        b = max(r, a + 1)
        seg_q = ecg_clean[a:b]

        c = min(r + 1, n - 1)
        d = min(r + s_post, n)
        seg_s = ecg_clean[c:d]

        if seg_q.size < 2 or seg_s.size < 2:
            continue

        q_val = float(np.min(seg_q))
        s_val = float(np.min(seg_s))
        deepest = min(q_val, s_val)

        q_list.append(q_val)
        s_list.append(s_val)
        qrs_list.append(float(abs(r_val - deepest)))

    if not q_list:
        return np.nan, np.nan, np.nan
    return float(np.median(q_list)), float(np.median(s_list)), float(np.median(qrs_list))


def ecg_morphology(ecg_clean: np.ndarray, r_idx: np.ndarray, fs: float) -> Dict[str, float]:
    """
    ECG morphology features:
      - intervals: QRS_dur, QT, QTc, P_dur, T_dur, PR, RT
      - amplitudes: R_amp, P_amp, T_amp
      - always: Q_amp, S_amp, QRS_amp (simple window heuristic)
    Uses NeuroKit2 delineation if it works; otherwise uses a basic fallback.
    """
    fs = float(fs)
    n = len(ecg_clean)

    out = {
        "QRS_dur_ms": np.nan,
        "QT_ms": np.nan,
        "QTc_ms": np.nan,
        "R_amp": np.nan,
        "P_amp": np.nan,
        "T_amp": np.nan,
        "Q_amp": np.nan,
        "S_amp": np.nan,
        "QRS_amp": np.nan,
        "P_dur_ms": np.nan,
        "T_dur_ms": np.nan,
        "PR_interval_ms": np.nan,
        "RT_interval_ms": np.nan,
    }

    if n < int(fs * 5) or r_idx is None or len(r_idx) < 3:
        # still compute Q/S/QRS amps below
        q_amp, s_amp, qrs_amp = qrs_amplitudes(ecg_clean, r_idx, fs)
        out["Q_amp"], out["S_amp"], out["QRS_amp"] = q_amp, s_amp, qrs_amp
        return out

    # -------- 1) Try NeuroKit2 delineation --------
    nk_ok = False
    try:
        _, waves = nk.ecg_delineate(
            ecg_clean, rpeaks=r_idx, sampling_rate=int(fs), method="dwt", show=False
        )

        def arr(name: str) -> np.ndarray:
            v = waves.get(name, [])
            if isinstance(v, (list, np.ndarray)):
                return np.asarray(v, dtype=float)
            return np.array([], dtype=float)

        r = np.asarray(r_idx, dtype=float)

        qrs_on = arr("ECG_R_Onsets")
        qrs_off = arr("ECG_R_Offsets")
        if qrs_on.size and qrs_off.size:
            mask = np.isfinite(qrs_on) & np.isfinite(qrs_off) & (qrs_off > qrs_on)
            if np.any(mask):
                out["QRS_dur_ms"] = float(np.median((qrs_off[mask] - qrs_on[mask]) * 1000.0 / fs))

        t_off = arr("ECG_T_Offsets")
        if qrs_on.size and t_off.size:
            nmin = min(len(qrs_on), len(t_off))
            qt = (t_off[:nmin] - qrs_on[:nmin]) * 1000.0 / fs
            qt = qt[(qt > 200) & (qt < 600)]
            if qt.size:
                out["QT_ms"] = float(np.median(qt))
                rr_s = rr_from_rpeaks(r_idx, fs)
                if rr_s.size >= 2:
                    rr_mean = float(np.mean(rr_s))
                    out["QTc_ms"] = float(out["QT_ms"] / math.sqrt(rr_mean)) if rr_mean > 0 else np.nan

        out["R_amp"] = float(np.median(ecg_clean[r_idx]))

        p_peaks = arr("ECG_P_Peaks")
        t_peaks = arr("ECG_T_Peaks")
        if p_peaks.size:
            p_idx = p_peaks.astype(int)
            p_idx = p_idx[(p_idx >= 0) & (p_idx < n)]
            if p_idx.size:
                out["P_amp"] = float(np.median(ecg_clean[p_idx]))
        if t_peaks.size:
            t_idx = t_peaks.astype(int)
            t_idx = t_idx[(t_idx >= 0) & (t_idx < n)]
            if t_idx.size:
                out["T_amp"] = float(np.median(ecg_clean[t_idx]))

        p_on = arr("ECG_P_Onsets")
        p_off = arr("ECG_P_Offsets")
        t_on = arr("ECG_T_Onsets")

        if p_on.size and p_off.size:
            mask = np.isfinite(p_on) & np.isfinite(p_off) & (p_off > p_on)
            if np.any(mask):
                out["P_dur_ms"] = float(np.median((p_off[mask] - p_on[mask]) * 1000.0 / fs))

        if t_on.size and t_off.size:
            mask = np.isfinite(t_on) & np.isfinite(t_off) & (t_off > t_on)
            if np.any(mask):
                out["T_dur_ms"] = float(np.median((t_off[mask] - t_on[mask]) * 1000.0 / fs))

        if p_on.size and r.size:
            nmin = min(len(p_on), len(r))
            pr = (r[:nmin] - p_on[:nmin]) * 1000.0 / fs
            pr = pr[(pr > 60) & (pr < 300)]
            if pr.size:
                out["PR_interval_ms"] = float(np.median(pr))

        if t_off.size and r.size:
            nmin = min(len(t_off), len(r))
            rt = (t_off[:nmin] - r[:nmin]) * 1000.0 / fs
            rt = rt[(rt > 200) & (rt < 600)]
            if rt.size:
                out["RT_interval_ms"] = float(np.median(rt))

        nk_ok = True
    except Exception:
        nk_ok = False

    # -------- 2) Fallback (basic window P/T detection) --------
    if not nk_ok:
        r_amp_list: List[float] = []
        p_amp_list: List[float] = []
        t_amp_list: List[float] = []
        p_dur_list: List[float] = []
        t_dur_list: List[float] = []
        pr_list: List[float] = []
        rt_list: List[float] = []

        pre_p = int(0.25 * fs)
        post_p = int(0.05 * fs)
        pre_t = int(0.08 * fs)
        post_t = int(0.4 * fs)

        for r in r_idx.astype(int):
            if r < 1 or r >= n - 1:
                continue

            r_amp_list.append(float(ecg_clean[r]))

            # P window: [r - pre_p, r - post_p]
            a = max(r - pre_p, 0)
            b = max(r - post_p, 0)
            if b > a + 5:
                seg_p = ecg_clean[a:b]
                i_p = int(np.argmax(np.abs(seg_p)))
                p_idx = a + i_p
                p_amp_list.append(float(ecg_clean[p_idx]))
                p_dur_list.append(float((b - a) * 1000.0 / fs))
                pr_list.append(float((r - p_idx) * 1000.0 / fs))

            # T window: [r + pre_t, r + post_t]
            c = min(r + pre_t, n - 1)
            d = min(r + post_t, n - 1)
            if d > c + 5:
                seg_t = ecg_clean[c:d]
                i_t = int(np.argmax(np.abs(seg_t)))
                t_idx = c + i_t
                t_amp_list.append(float(ecg_clean[t_idx]))
                t_dur_list.append(float((d - c) * 1000.0 / fs))
                rt_list.append(float((t_idx - r) * 1000.0 / fs))

        if r_amp_list:
            out["R_amp"] = float(np.median(r_amp_list))
        if p_amp_list:
            out["P_amp"] = float(np.median(p_amp_list))
        if t_amp_list:
            out["T_amp"] = float(np.median(t_amp_list))
        if p_dur_list:
            out["P_dur_ms"] = float(np.median(p_dur_list))
        if t_dur_list:
            out["T_dur_ms"] = float(np.median(t_dur_list))
        if pr_list:
            good = [v for v in pr_list if 60 <= v <= 300]
            if good:
                out["PR_interval_ms"] = float(np.median(good))
        if rt_list:
            good = [v for v in rt_list if 200 <= v <= 600]
            if good:
                out["RT_interval_ms"] = float(np.median(good))

        # if QRS_dur never got set, use a boring default
        if not np.isfinite(out["QRS_dur_ms"]):
            out["QRS_dur_ms"] = 100.0

    # -------- 3) Always compute Q/S/QRS amplitude heuristics --------
    q_amp, s_amp, qrs_amp = qrs_amplitudes(ecg_clean, r_idx, fs)
    out["Q_amp"], out["S_amp"], out["QRS_amp"] = q_amp, s_amp, qrs_amp
    return out


# ----------------------------- Main pipeline -----------------------------


def hrv_get(series: pd.Series, *names: str) -> float:
    """Try multiple possible NK HRV column names."""
    for name in names:
        if name in series.index:
            return float(series[name])
    return np.nan


def robust_numeric(x: object) -> float:
    """Convert scalar-ish to float or NaN."""
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def run_feature_extraction() -> None:
    warnings.filterwarnings("ignore")

    PATHS.results_dir.mkdir(parents=True, exist_ok=True)

    if not PATHS.excel_path.exists():
        raise FileNotFoundError(f"Missing Excel file: {PATHS.excel_path}")

    meta = pd.read_excel(PATHS.excel_path, engine="openpyxl")
    for c in (COL_PID, COL_FS, COL_EF):
        if c not in meta.columns:
            raise KeyError(f"Excel missing required column: '{c}'")

    meta[COL_PID] = meta[COL_PID].astype(str).str.strip()

    mat_cache: Dict[str, dict] = {}
    rows: List[Dict[str, float]] = []

    for _, row in meta.iterrows():
        pid = str(row[COL_PID]).strip()
        fs = robust_numeric(row[COL_FS])
        ef = robust_numeric(row[COL_EF])

        if not np.isfinite(fs) or fs <= 0:
            log(f"[WARN] {pid}: bad sampling rate, skip")
            continue

        mat = load_mat(pid, mat_cache)
        if mat is None:
            log(f"[WARN] {pid}: MAT not found, skip")
            continue

        ecg_raw, _ = pick_channel(mat, ECG_KEYS_PRIORITY)
        scg_raw, _ = pick_channel(mat, SCG_PREF_PATTERNS)
        if ecg_raw is None or scg_raw is None:
            log(f"[WARN] {pid}: missing ECG or SCG channel, skip")
            continue

        # Filter (if filtering fails, that’s a real issue — don’t silently continue with junk)
        ecg_f = bandpass(ecg_raw, fs, *ECG_BAND)
        scg_f = bandpass(scg_raw, fs, *SCG_BAND)

        # Align lengths + optional crop for speed
        n = int(min(len(ecg_f), len(scg_f)))
        ecg_f = ecg_f[:n]
        scg_f = scg_f[:n]

        max_samples = int(MAX_SECONDS * fs)
        if n > max_samples:
            start = (n - max_samples) // 2
            end = start + max_samples
            ecg_f = ecg_f[start:end]
            scg_f = scg_f[start:end]

        # ECG clean + peaks (if NK fails, we skip this patient)
        try:
            ecg_clean = nk.ecg_clean(ecg_f, sampling_rate=int(fs))
            peaks, info = nk.ecg_peaks(ecg_clean, sampling_rate=int(fs))
            r_idx = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
            r_idx = r_idx[(r_idx > 0) & (r_idx < len(ecg_clean))]
        except Exception:
            log(f"[WARN] {pid}: NeuroKit ECG processing failed, skip")
            continue

        if r_idx.size < 5:
            log(f"[WARN] {pid}: too few R-peaks, skip")
            continue

        rr_s = rr_from_rpeaks(r_idx, fs)
        if rr_s.size < 5:
            log(f"[WARN] {pid}: insufficient RR, skip")
            continue

        # HRV table (NK can sometimes omit columns; we fill basics manually)
        try:
            hrv_df = nk.hrv(peaks, sampling_rate=int(fs), show=False)
            hrv = hrv_df.iloc[0]
        except Exception:
            hrv = pd.Series(dtype=float)

        rr_mean_ms = hrv_get(hrv, "HRV_MeanNN", "MeanNN", "meanNN")
        sdnn_ms = hrv_get(hrv, "HRV_SDNN", "SDNN")
        rmssd_ms = hrv_get(hrv, "HRV_RMSSD", "RMSSD")
        pnn50 = hrv_get(hrv, "HRV_pNN50", "pNN50")
        mad_ms = hrv_get(hrv, "HRV_MadNN", "MadNN")
        lf_power = hrv_get(hrv, "HRV_LF", "LF")
        hf_power = hrv_get(hrv, "HRV_HF", "HF")
        lf_hf_ratio = hrv_get(hrv, "HRV_LFHF", "LFHF")
        rr_shanen = hrv_get(hrv, "HRV_ShanEn", "ShanEn")
        rr_sampen = hrv_get(hrv, "HRV_SampEn", "SampEn")
        rr_appent = hrv_get(hrv, "HRV_ApEn", "ApEn")
        rr_lzc = hrv_get(hrv, "HRV_LZC", "LZC")

        # manual fallbacks (keep behavior similar to your original)
        rr_ms = rr_s * 1000.0
        if not np.isfinite(rr_mean_ms):
            rr_mean_ms = float(np.mean(rr_ms))
        if not np.isfinite(sdnn_ms):
            sdnn_ms = float(np.std(rr_ms, ddof=1))
        if not np.isfinite(rmssd_ms):
            drr = np.diff(rr_ms)
            rmssd_ms = float(np.sqrt(np.mean(drr**2))) if drr.size else np.nan
        if not np.isfinite(pnn50):
            drr = np.diff(rr_ms)
            pnn50 = float(np.mean(np.abs(drr) > 50.0)) if drr.size else np.nan
        if not np.isfinite(mad_ms):
            mad_ms = float(np.median(np.abs(rr_ms - np.median(rr_ms))))

        # RR entropy extras
        rr_permen = np.nan
        if rr_s.size > 10:
            if not np.isfinite(rr_shanen):
                rr_shanen = float(ant.shannon_entropy(rr_s))
            rr_permen = float(ant.perm_entropy(rr_s, order=3, delay=1, normalize=True))

        mean_hr_bpm = float(np.mean(60.0 / rr_s))
        hr_std_bpm = float(np.std(60.0 / rr_s, ddof=1))
        ectopic_frac = simple_ectopic_fraction(rr_s, frac=0.2)

        # ECG morphology + slopes + stats/entropy block
        morph = ecg_morphology(ecg_clean, r_idx, fs)
        r_up, r_down = r_slopes(ecg_clean, r_idx, fs)
        ecg_stats = summarize_signal_1d(ecg_clean, fs, prefix="ECG")

        # SCG beat-level features
        starts, ends, mask_b = beat_indices_around_r(len(scg_f), r_idx, WIN_PRE, WIN_POST, fs)
        r_loc = r_idx[mask_b]

        pep_ms: List[float] = []
        lvet_ms: List[float] = []
        aoA: List[float] = []
        acA: List[float] = []
        rmsL: List[float] = []
        ptpL: List[float] = []
        skwL: List[float] = []
        krtL: List[float] = []

        for s_b, e_b, r_b in zip(starts, ends, r_loc):
            seg = scg_f[s_b:e_b]
            if seg.size < 10:
                continue

            iAO, iAC, AO_amp, AC_amp = detect_AO_AC_1beat(seg, fs, WIN_PRE, AO_WIN, AC_WIN)
            if iAO is None:
                continue

            tAO = (s_b + iAO) / fs
            tR = r_b / fs
            pep = (tAO - tR) * 1000.0
            if pep < 0 or pep > 300:
                continue

            pep_ms.append(float(pep))
            aoA.append(float(AO_amp))

            if iAC is not None:
                tAC = (s_b + iAC) / fs
                lvet = (tAC - tAO) * 1000.0
                if 80 <= lvet <= 500:
                    lvet_ms.append(float(lvet))
                    acA.append(float(AC_amp))

            rmsL.append(float(np.sqrt(np.mean(seg**2))))
            ptpL.append(float(np.ptp(seg)))
            skwL.append(float(skew(seg, bias=False)))
            krtL.append(float(kurtosis(seg, fisher=True, bias=False)))

        def rstats(x: Iterable[float]) -> Dict[str, float]:
            x = np.asarray(list(x), dtype=float)
            if x.size == 0:
                return {"med": np.nan, "iqr": np.nan, "sd": np.nan, "mean": np.nan}
            q1, q3 = np.percentile(x, [25, 75])
            return {
                "med": float(np.median(x)),
                "iqr": float(q3 - q1),
                "sd": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
                "mean": float(np.mean(x)),
            }

        pep_stats = rstats(pep_ms)
        lvet_stats = rstats(lvet_ms)
        ao_stats = rstats(aoA)
        ac_stats = rstats(acA)
        rms_stats = rstats(rmsL)
        ptp_stats = rstats(ptpL)
        skw_stats = rstats(skwL)
        krt_stats = rstats(krtL)

        spec = spectral_features(scg_f, fs, band=SCG_BAND)
        fr_hz, brpm = respiration_rate_proxy(scg_f, fs)
        scg_stats = summarize_signal_1d(scg_f, fs, prefix="SCG")

        # Build one output row
        out: Dict[str, float] = {
            "EF_percent": ef,
            "mean_hr_bpm": mean_hr_bpm,
            "hr_std_bpm": hr_std_bpm,
            "rr_mean_ms": rr_mean_ms,
            "sdnn_ms": sdnn_ms,
            "rmssd_ms": rmssd_ms,
            "pnn50": pnn50,
            "mad_ms": mad_ms,
            "lf_power": lf_power,
            "hf_power": hf_power,
            "lf_hf_ratio": lf_hf_ratio,
            "ectopic_like_frac": ectopic_frac,
            "RR_Shannon_Entropy": rr_shanen,
            "RR_Permutation_Entropy": rr_permen,
            "RR_LempelZiv_Complexity": rr_lzc,
            "RR_AppEnt": rr_appent,
            "RR_SampEnt": rr_sampen,
            "QRS_dur_ms": morph["QRS_dur_ms"],
            "QT_ms": morph["QT_ms"],
            "QTc_ms": morph["QTc_ms"],
            "R_amp": morph["R_amp"],
            "P_amp": morph["P_amp"],
            "T_amp": morph["T_amp"],
            "Q_amp": morph["Q_amp"],
            "S_amp": morph["S_amp"],
            "QRS_amp": morph["QRS_amp"],
            "P_dur_ms": morph["P_dur_ms"],
            "T_dur_ms": morph["T_dur_ms"],
            "PR_interval_ms": morph["PR_interval_ms"],
            "RT_interval_ms": morph["RT_interval_ms"],
            "R_upstroke_slope": r_up,
            "R_downstroke_slope": r_down,
            # SCG beat-level
            "PEP_ms_med": pep_stats["med"],
            "PEP_ms_IQR": pep_stats["iqr"],
            "PEP_ms_sd": pep_stats["sd"],
            "PEP_ms_mean": pep_stats["mean"],
            "LVET_ms_med": lvet_stats["med"],
            "LVET_ms_IQR": lvet_stats["iqr"],
            "LVET_ms_sd": lvet_stats["sd"],
            "LVET_ms_mean": lvet_stats["mean"],
            "AO_amp_med": ao_stats["med"],
            "AO_amp_IQR": ao_stats["iqr"],
            "AC_amp_med": ac_stats["med"],
            "AC_amp_IQR": ac_stats["iqr"],
            "SCG_RMS_med": rms_stats["med"],
            "SCG_RMS_IQR": rms_stats["iqr"],
            "SCG_PTP_med": ptp_stats["med"],
            "SCG_PTP_IQR": ptp_stats["iqr"],
            "SCG_skew_med": skw_stats["med"],
            "SCG_kurt_med": krt_stats["med"],
            # SCG spectral + respiration
            "SCG_total_power": spec["total_power"],
            "SCG_spec_centroid_hz": spec["spec_centroid"],
            "SCG_spec_bw_hz": spec["spec_bw"],
            "SCG_dom_freq_hz": spec["dom_freq"],
            "Resp_freq_hz": fr_hz,
            "Resp_bpm": brpm,
        }

        # ECG stats/entropy block
        out.update({
            "ECG_Shannon_Entropy": ecg_stats["ECG_Shannon_Entropy"],
            "ECG_Spectral_Entropy": ecg_stats["ECG_Spectral_Entropy"],
            "ECG_Permutation_Entropy": ecg_stats["ECG_Permutation_Entropy"],
            "ECG_LempelZiv_Complexity": ecg_stats["ECG_LempelZiv_Complexity"],
            "ECG_AppEnt": ecg_stats["ECG_AppEnt"],
            "ECG_SampEnt": ecg_stats["ECG_SampEnt"],
            "ECG_SVD_Entropy": ecg_stats["ECG_SVD_Entropy"],
            "ECG_mean": ecg_stats["ECG_mean"],
            "ECG_std": ecg_stats["ECG_std"],
            "ECG_median": ecg_stats["ECG_median"],
            "ECG_iqr": ecg_stats["ECG_iqr"],
            "ECG_min": ecg_stats["ECG_min"],
            "ECG_max": ecg_stats["ECG_max"],
            "ECG_ptp": ecg_stats["ECG_ptp"],
            "ECG_rms": ecg_stats["ECG_rms"],
            "ECG_skew": ecg_stats["ECG_skew"],
            "ECG_kurt": ecg_stats["ECG_kurt"],
            "ECG_hjorth_activity": ecg_stats["ECG_hjorth_activity"],
            "ECG_hjorth_mobility": ecg_stats["ECG_hjorth_mobility"],
            "ECG_hjorth_complexity": ecg_stats["ECG_hjorth_complexity"],
            "ECG_zero_cross_rate": ecg_stats["ECG_zero_cross_rate"],
            "ECG_slope_sign_changes": ecg_stats["ECG_slope_sign_changes"],
        })

        # SCG stats/entropy block
        out.update({
            "SCG_Shannon_Entropy": scg_stats["SCG_Shannon_Entropy"],
            "SCG_Spectral_Entropy": scg_stats["SCG_Spectral_Entropy"],
            "SCG_Permutation_Entropy": scg_stats["SCG_Permutation_Entropy"],
            "SCG_LempelZiv_Complexity": scg_stats["SCG_LempelZiv_Complexity"],
            "SCG_AppEnt": scg_stats["SCG_AppEnt"],
            "SCG_SampEnt": scg_stats["SCG_SampEnt"],
            "SCG_SVD_Entropy": scg_stats["SCG_SVD_Entropy"],
            "SCG_mean": scg_stats["SCG_mean"],
            "SCG_std": scg_stats["SCG_std"],
            "SCG_median": scg_stats["SCG_median"],
            "SCG_iqr": scg_stats["SCG_iqr"],
            "SCG_min": scg_stats["SCG_min"],
            "SCG_max": scg_stats["SCG_max"],
            "SCG_ptp": scg_stats["SCG_ptp"],
            "SCG_rms": scg_stats["SCG_rms"],
            "SCG_skew": scg_stats["SCG_skew"],
            "SCG_kurt": scg_stats["SCG_kurt"],
            "SCG_hjorth_activity": scg_stats["SCG_hjorth_activity"],
            "SCG_hjorth_mobility": scg_stats["SCG_hjorth_mobility"],
            "SCG_hjorth_complexity": scg_stats["SCG_hjorth_complexity"],
            "SCG_zero_cross_rate": scg_stats["SCG_zero_cross_rate"],
            "SCG_slope_sign_changes": scg_stats["SCG_slope_sign_changes"],
        })

        # Ensure all columns exist
        for col in FEATURE_COLUMNS:
            out.setdefault(col, np.nan)

        rows.append(out)
        log(f"[OK] {pid}: features extracted")

    if not rows:
        log("No rows produced; check inputs.")
        return

    df = pd.DataFrame(rows)
    ordered = FEATURE_COLUMNS + [c for c in df.columns if c not in FEATURE_COLUMNS]
    df = df[ordered]
    df.to_csv(PATHS.out_csv, index=False)
    log(f"\nSaved {len(df)} rows × {len(df.columns)} cols → {PATHS.out_csv}")


def main() -> None:
    run_feature_extraction()


if __name__ == "__main__":
    main()

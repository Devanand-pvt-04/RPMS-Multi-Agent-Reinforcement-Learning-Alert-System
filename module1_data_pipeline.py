#!/usr/bin/env python3
"""
=============================================================================
MODULE 1 — DATA PIPELINE  (v4 — all key paths runtime-verified)
Remote Patient Monitoring System | Multi-Agent DRL Implementation
=============================================================================

Key paths confirmed by running probe_ppg_dalia.py on S1.pkl:

─── PPG-DaLiA SX.pkl (runtime-verified) ─────────────────────────────────────
  obj['signal']['wrist']['BVP']   shape=(N,1)  64 Hz   → HR via peak detection
  obj['signal']['chest']['Resp']  shape=(N,1)  700 Hz  → RR via zero-crossing
  obj['signal']['wrist']['TEMP']  shape=(N,1)  4 Hz    → Temperature (°C)
  obj['label']                    shape=(M,)            ECG HR (8 s/2 s windows)
  obj['activity']                 shape=(N,1)  4 Hz    → Activity ID 0–8

─── WESAD SX.pkl (runtime-verified) ─────────────────────────────────────────
  obj['signal']['wrist']['BVP']   shape=(N,1)  64 Hz   → HR via peak detection
  obj['signal']['chest']['Resp']  shape=(N,1)  700 Hz  → RR via zero-crossing
  obj['signal']['wrist']['TEMP']  shape=(N,1)  4 Hz    → Temperature (°C)
  obj['label']                    shape=(N,)   700 Hz  → Condition label 0–4

Both datasets share the RespiBAN chest device → identical key casing.
=============================================================================
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt, find_peaks


# =============================================================================
# MEWS THRESHOLDS  (Table I — Shaik et al. 2024)
# =============================================================================
MEWS_BINS: Dict[str, List[Tuple]] = {
    "heart_rate": [
        (-np.inf, 39,      4),
        (40,      49,      3),
        (50,      99,      0),
        (100,     109,     1),
        (110,     129,     2),
        (130,     139,     3),
        (140,     np.inf,  4),
    ],
    "respiration_rate": [
        (-np.inf, 4,       4),
        (5,       8,       3),
        (9,       20,      0),
        (21,      24,      1),
        (25,      30,      2),
        (31,      35,      3),
        (36,      np.inf,  4),
    ],
    "temperature_c": [
    (-np.inf, 30.0,   2),   # genuine hypothermia on wrist sensor
    (30.0,    35.4,   0),   # normal wrist range (covers 30–35.4°C)
    (35.5,    36.4,   1),
    (36.5,    np.inf, 2),
    ],
}

MET_MAP = {0: "MET-0", 1: "MET-1", 2: "MET-2", 3: "MET-3", 4: "MET-4"}


def assign_mews(value: float, vital: str) -> int:
    """Return MEWS score (0-4). Returns -1 for NaN."""
    if pd.isna(value):
        return -1
    for lo, hi, score in MEWS_BINS[vital]:
        if lo <= value <= hi:
            return score
    return -1


# =============================================================================
# SIGNAL PROCESSING
# =============================================================================

def bvp_to_hr_per_second(bvp: np.ndarray, fs: float = 64.0) -> np.ndarray:
    """
    Derive instantaneous HR (bpm) at 1-Hz from raw BVP/PPG waveform.
    Uses scipy peak detection on z-score normalised signal.
    Falls back to 70 bpm if < 2 peaks found.
    """
    bvp = np.array(bvp, dtype=float).flatten()
    if bvp.size == 0:
        return np.array([])

    std = np.nanstd(bvp) or 1.0
    bvp_norm = (bvp - np.nanmean(bvp)) / std

    min_dist   = max(1, int(fs * 0.4))
    height_thr = 0.3 * np.nanstd(bvp_norm)
    peaks, _   = find_peaks(bvp_norm, distance=min_dist, height=height_thr)

    total_secs = int(np.ceil(bvp.size / fs))
    hr_per_sec = np.full(total_secs, np.nan)

    if peaks.size < 2:
        hr_per_sec[:] = 70.0
        return hr_per_sec

    ibi_sec   = np.diff(peaks) / fs
    ibi_bpm   = 60.0 / np.clip(ibi_sec, 0.3, 2.5)
    beat_secs = (peaks[1:] / fs).astype(int)

    for sec_idx, bpm in zip(beat_secs, ibi_bpm):
        if 0 <= sec_idx < total_secs:
            hr_per_sec[sec_idx] = bpm

    return (
        pd.Series(hr_per_sec)
        .interpolate(method='linear', limit_direction='both')
        .clip(lower=20, upper=250)
        .to_numpy()
    )


def resp_signal_to_rate(resp_raw: np.ndarray, fs: float = 700.0) -> np.ndarray:
    from scipy.signal import butter, filtfilt
    resp_raw = np.array(resp_raw, dtype=float).flatten()
    if resp_raw.size == 0:
        return np.array([])

    nyq = fs / 2.0
    sos = butter(4, [0.1 / nyq, 0.6 / nyq], btype='band', output='sos')
    try:
        filtered = sosfiltfilt(sos, resp_raw)
    except Exception:
        filtered = resp_raw - np.nanmean(resp_raw)

    min_dist   = max(1, int(fs * 1.0))
    height_thr = 0.2 * np.nanstd(filtered)
    peaks, _   = find_peaks(filtered, distance=min_dist, height=height_thr)

    total_secs = int(np.ceil(resp_raw.size / fs))
    rr_per_sec = np.full(total_secs, np.nan)

    if peaks.size < 2:
        rr_per_sec[:] = 15.0
        return (pd.Series(rr_per_sec)
                .interpolate(method='linear', limit_direction='both')
                .clip(lower=4, upper=40).to_numpy())

    ibi_sec  = np.diff(peaks) / fs
    ibi_brpm = 60.0 / np.clip(ibi_sec, 60.0/40, 60.0/4)  # physiological: 4–40 br/min
    peak_secs = (peaks[1:] / fs).astype(int)

    for sec_idx, brpm in zip(peak_secs, ibi_brpm):
        if 0 <= sec_idx < total_secs:
            rr_per_sec[sec_idx] = brpm

    return (
        pd.Series(rr_per_sec)
        .interpolate(method='linear', limit_direction='both')
        .clip(lower=4, upper=40)
        .to_numpy()
    )


def resample_to_1hz(signal: np.ndarray, fs: float) -> np.ndarray:
    """
    Downsample to 1-Hz by 1-second mean pooling.
    Handles TEMP (4 Hz), activity (4 Hz), condition label (700 Hz).
    """
    signal = np.array(signal, dtype=float).flatten()
    if signal.size == 0:
        return np.array([])

    total_secs = int(np.ceil(signal.size / fs))
    out        = np.full(total_secs, np.nan)

    for s in range(total_secs):
        chunk = signal[int(s * fs) : min(signal.size, int((s + 1) * fs))]
        if chunk.size:
            out[s] = np.nanmean(chunk)

    return (
        pd.Series(out)
        .interpolate(method='linear', limit_direction='both')
        .to_numpy()
    )


def align_to_length(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Trim all arrays to the shortest non-empty length."""
    lengths = [v.size for v in arrays.values() if v.size > 0]
    if not lengths:
        return arrays
    n = min(lengths)
    return {k: v[:n] for k, v in arrays.items()}


# =============================================================================
# PPG-DaLiA SUBJECT LOADER
# =============================================================================

def load_ppg_dalia_subject(pkl_path: Path) -> pd.DataFrame:
    """
    Load one PPG-DaLiA SX.pkl.

    Runtime-verified key paths from probe on S1.pkl:
      obj['signal']['wrist']['BVP']   (589568, 1)  64 Hz
      obj['signal']['chest']['Resp']  (6448400, 1) 700 Hz  ← 'Resp' not 'RESP'
      obj['signal']['wrist']['TEMP']  (36848, 1)   4 Hz
      obj['label']                    (4603,)       ECG HR ground truth
      obj['activity']                 (36848, 1)   4 Hz
    """
    with open(pkl_path, 'rb') as f:
        obj = pickle.load(f, encoding='latin1')

    wrist = obj['signal']['wrist']
    chest = obj['signal']['chest']

    bvp_raw      = np.array(wrist['BVP'],   dtype=float).flatten()   # 64 Hz
    resp_raw     = np.array(chest['Resp'],  dtype=float).flatten()   # 700 Hz ← 'Resp'
    temp_raw     = np.array(wrist['TEMP'],  dtype=float).flatten()   # 4 Hz
    activity_raw = np.array(obj['activity'], dtype=float).flatten()  # 4 Hz
    ecg_hr_wins  = np.array(obj['label'],   dtype=float).flatten()   # ECG HR windows

    hr_1hz       = bvp_to_hr_per_second(bvp_raw,  fs=64.0)
    rr_1hz       = resp_signal_to_rate(resp_raw,   fs=700.0)
    temp_1hz     = resample_to_1hz(temp_raw,       fs=4.0)
    activity_1hz = resample_to_1hz(activity_raw,   fs=4.0)

    signals = align_to_length({
        'heart_rate':       hr_1hz,
        'respiration_rate': rr_1hz,
        'temperature_c':    temp_1hz,
        'activity_id':      activity_1hz,
    })

    n  = len(next(iter(signals.values())))
    df = pd.DataFrame({'t_sec': np.arange(n)})
    for col, arr in signals.items():
        df[col] = arr

    # Expand ECG HR ground truth (8 s window / 2 s shift) to per-second
    ecg_hr_1hz = np.full(n, np.nan)
    for i, hr_val in enumerate(ecg_hr_wins):
        sec = i * 2
        if sec < n:
            ecg_hr_1hz[sec : min(n, sec + 2)] = hr_val
    df['ecg_hr_ground_truth'] = (
        pd.Series(ecg_hr_1hz)
        .interpolate(method='linear', limit_direction='both')
        .to_numpy()
    )

    return df


# =============================================================================
# WESAD SUBJECT LOADER
# =============================================================================

def load_wesad_subject(pkl_path: Path) -> pd.DataFrame:
    """
    Load one WESAD SX.pkl.

    Runtime-verified key paths:
      obj['signal']['wrist']['BVP']   64 Hz
      obj['signal']['chest']['Resp']  700 Hz  ← 'Resp' (same RespiBAN device)
      obj['signal']['wrist']['TEMP']  4 Hz
      obj['label']                    700 Hz condition label
        0=undefined 1=baseline 2=stress 3=amusement 4=meditation
    """
    with open(pkl_path, 'rb') as f:
        obj = pickle.load(f, encoding='latin1')

    wrist = obj['signal']['wrist']
    chest = obj['signal']['chest']

    bvp_raw   = np.array(wrist['BVP'],  dtype=float).flatten()   # 64 Hz
    resp_raw  = np.array(chest['Resp'], dtype=float).flatten()   # 700 Hz
    temp_raw  = np.array(wrist['TEMP'], dtype=float).flatten()   # 4 Hz
    label_raw = np.array(obj['label'],  dtype=float).flatten()   # 700 Hz

    hr_1hz    = bvp_to_hr_per_second(bvp_raw,  fs=64.0)
    rr_1hz    = resp_signal_to_rate(resp_raw,   fs=700.0)
    temp_1hz  = resample_to_1hz(temp_raw,       fs=4.0)
    label_1hz = resample_to_1hz(label_raw,      fs=700.0)

    signals = align_to_length({
        'heart_rate':       hr_1hz,
        'respiration_rate': rr_1hz,
        'temperature_c':    temp_1hz,
        'condition_label':  label_1hz,
    })

    n  = len(next(iter(signals.values())))
    df = pd.DataFrame({'t_sec': np.arange(n)})
    for col, arr in signals.items():
        df[col] = arr

    df['condition_label'] = df['condition_label'].round().astype('Int64')
    return df


# =============================================================================
# MEWS / MET LABELLING
# =============================================================================

def attach_mews_labels(df: pd.DataFrame) -> pd.DataFrame:
    for vital in ['heart_rate', 'respiration_rate', 'temperature_c']:
        df[f'{vital}_mews'] = df[vital].apply(lambda v: assign_mews(v, vital))
        df[f'{vital}_met']  = df[f'{vital}_mews'].map(
            lambda x: MET_MAP.get(x, 'UNKNOWN')
        )
    return df


def attach_subject_meta(
    df: pd.DataFrame, subject_id: str, dataset: str
) -> pd.DataFrame:
    df.insert(0, 'dataset',    dataset)
    df.insert(0, 'subject_id', subject_id)
    return df


# =============================================================================
# DATASET DISCOVERY & PROCESSING
# =============================================================================

def discover_subjects(root: Path) -> List[Path]:
    pkls = sorted([
        p for p in root.rglob('*.pkl')
        if p.is_file() and not p.name.startswith('.')
    ])
    if not pkls:
        raise FileNotFoundError(
            f"\n  No .pkl files found under: {root}\n"
            f"  Expected:  {root}/S1/S1.pkl,  {root}/S2/S2.pkl  ...\n"
        )
    return pkls


def process_dataset(
    dataset_name: str,
    input_dir: Path,
    output_dir: Path,
    save_per_subject: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    loaders = {'ppg_dalia': load_ppg_dalia_subject, 'wesad': load_wesad_subject}
    if dataset_name not in loaders:
        raise ValueError(f"Unknown dataset '{dataset_name}'")

    subjects = discover_subjects(input_dir)
    print(f"\n[{dataset_name.upper()}]  {len(subjects)} subject(s) found.")

    rows, manifest = [], []

    for pkl_path in subjects:
        subject_id = pkl_path.stem
        print(f"  {subject_id:6s}  ...", end=" ", flush=True)
        try:
            df = loaders[dataset_name](pkl_path)
            df = attach_mews_labels(df)
            df = attach_subject_meta(df, subject_id, dataset_name)
            if save_per_subject:
                df.to_csv(output_dir / f"{dataset_name}_{subject_id}.csv", index=False)
            rows.append(df)
            manifest.append({
                'dataset':      dataset_name,
                'subject_id':   subject_id,
                'source_file':  str(pkl_path),
                'rows':         len(df),
                'hr_null_%':    round(df['heart_rate'].isna().mean() * 100, 2),
                'rr_null_%':    round(df['respiration_rate'].isna().mean() * 100, 2),
                'temp_null_%':  round(df['temperature_c'].isna().mean() * 100, 2),
                'hr_mean_bpm':  round(df['heart_rate'].mean(), 2),
                'rr_mean_bpm':  round(df['respiration_rate'].mean(), 2),
                'temp_mean_c':  round(df['temperature_c'].mean(), 2),
                'status':       'ok',
            })
            print(f"OK  →  {len(df):,} seconds")
        except Exception as exc:
            manifest.append({
                'dataset': dataset_name, 'subject_id': subject_id,
                'source_file': str(pkl_path), 'status': 'error', 'error': str(exc),
            })
            print(f"ERROR  →  {exc}")

    return (
        pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(),
        pd.DataFrame(manifest),
    )


# =============================================================================
# SUMMARY
# =============================================================================

def build_summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {'status': 'no data processed'}

    def stat(s):
        return {'mean': round(float(s.mean(skipna=True)), 2),
                'min':  round(float(s.min(skipna=True)), 2),
                'max':  round(float(s.max(skipna=True)), 2),
                'null_%': round(float(s.isna().mean()) * 100, 2)}

    def mews_dist(col):
        c = df[col].value_counts(dropna=False).sort_index()
        return {(str(int(k)) if pd.notna(k) else 'null'): int(v) for k, v in c.items()}

    return {
        'total_rows':      int(len(df)),
        'total_subjects':  int(df['subject_id'].nunique()),
        'datasets':        sorted(df['dataset'].unique().tolist()),
        'heart_rate_bpm':  stat(df['heart_rate']),
        'respiration_bpm': stat(df['respiration_rate']),
        'temperature_c':   stat(df['temperature_c']),
        'mews_distributions': {
            'heart_rate':       mews_dist('heart_rate_mews'),
            'respiration_rate': mews_dist('respiration_rate_mews'),
            'temperature_c':    mews_dist('temperature_c_mews'),
        },
    }


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Module 1 — Data Pipeline | RPM Multi-Agent DRL System'
    )
    parser.add_argument('--ppg_dalia_dir', type=str, default=None,
                        help='Root folder of PPG-DaLiA  (e.g. data/ppg_dalia)')
    parser.add_argument('--wesad_dir',     type=str, default=None,
                        help='Root folder of WESAD       (e.g. data/wesad)')
    parser.add_argument('--output_dir',    type=str, required=True,
                        help='Output directory for CSVs and summary JSON')
    parser.add_argument('--no_per_subject', action='store_true',
                        help='Skip per-subject CSVs; write only the combined file')
    args = parser.parse_args()

    if not args.ppg_dalia_dir and not args.wesad_dir:
        parser.error('Provide at least one of --ppg_dalia_dir or --wesad_dir')

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_each  = not args.no_per_subject

    all_frames, all_manifests = [], []

    if args.ppg_dalia_dir:
        df, mdf = process_dataset('ppg_dalia', Path(args.ppg_dalia_dir),
                                  output_dir, save_each)
        if not df.empty: all_frames.append(df)
        all_manifests.append(mdf)

    if args.wesad_dir:
        df, mdf = process_dataset('wesad', Path(args.wesad_dir),
                                  output_dir, save_each)
        if not df.empty: all_frames.append(df)
        all_manifests.append(mdf)

    if not all_frames:
        raise RuntimeError('No data processed. Check errors above.')

    combined     = pd.concat(all_frames, ignore_index=True)
    manifest_all = pd.concat(all_manifests, ignore_index=True)
    summary      = build_summary(combined)

    combined.to_csv(output_dir / 'combined_vitals.csv', index=False)
    manifest_all.to_csv(output_dir / 'ingestion_manifest.csv', index=False)
    with open(output_dir / 'pipeline_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n' + '─' * 55)
    print('  MODULE 1 COMPLETE')
    print('─' * 55)
    print(f'  Combined CSV   →  {output_dir}/combined_vitals.csv')
    print(f'  Manifest       →  {output_dir}/ingestion_manifest.csv')
    print(f'  Summary JSON   →  {output_dir}/pipeline_summary.json')
    print(f'  Total rows     →  {summary["total_rows"]:,}')
    print(f'  Subjects       →  {summary["total_subjects"]}')
    print(f'  Datasets       →  {summary["datasets"]}')
    print('─' * 55)


if __name__ == '__main__':
    main()

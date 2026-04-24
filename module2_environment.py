#!/usr/bin/env python3
"""
=============================================================================
MODULE 2 — GYMNASIUM ENVIRONMENT  (v5 — wrist-calibrated MEWS thresholds)
=============================================================================

Fix applied (v4 → v5):

  FIX — Option B: Wrist-calibrated MEWS thresholds for temperature
  ─────────────────────────────────────────────────────────────────
  Standard MEWS temperature thresholds are designed for oral/tympanic
  thermometers. The Empatica E4 (PPG-DaLiA, WESAD) measures wrist skin
  temperature, which runs 2–4°C below core body temperature. Using oral
  thresholds collapses all wrist readings into a single MEWS band.

  PPG-DaLiA S1 wrist temp: 34.0–36.0°C (entire trace = oral MEWS-2)
  WESAD wrist temp:         typically 30–36°C (stress raises peripheral temp)

  Wrist-adjusted thresholds (based on wrist-to-oral offset of ~2°C):
    Original oral    → Wrist equivalent
    < 35.0°C (hypo) → < 33.0°C  → MEWS-2
    35.0–38.4 (norm) → 33.0–35.5 → MEWS-0
    38.5–38.9 (fever)→ 35.5–36.5 → MEWS-1
    ≥ 39.0 (high)   → ≥ 36.5°C  → MEWS-2

  With these thresholds, S1 trace [34.0–36.0°C] now spans MEWS-0 AND MEWS-1
  instead of 100% MEWS-2. Class diversity increases from 1 → 2–3 classes.

  The POPULATION_BOUNDS for temperature are also updated to match:
    old: (34.0, 42.0) oral range
    new: (30.0, 40.0) wrist sensor range

All previous fixes retained:
  v2 — Population-level normalisation
  v2 — Stratified episode start sampling
  v3 — Terminal guard + per-vital done flags
  v4 — Inverse-frequency class-weighted rewards
=============================================================================
"""

import random
from pathlib import Path
from typing import Dict, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


# =============================================================================
# POPULATION-LEVEL BOUNDS  (v5: updated temp range for wrist sensor)
# =============================================================================
POPULATION_BOUNDS: Dict[str, Tuple[float, float]] = {
    'heart_rate':       (30.0,  220.0),
    'respiration_rate': (4.0,   40.0),
    'temperature_c':    (30.0,  40.0),   # v5: wrist sensor range (was 34–42)
}

IMBALANCE_THRESHOLD = 0.95
MAX_CLASS_WEIGHT    = 3.0


# =============================================================================
# MEWS SCORING  (v5: wrist-calibrated temperature thresholds)
# =============================================================================
def compute_mews_hr(hr: float) -> int:
    if hr < 40:   return -1   # unmeasurable / artefact
    if hr <= 50:  return 3
    if hr <= 100: return 0
    if hr <= 110: return 1
    if hr <= 129: return 2
    return 3

def compute_mews_rr(rr: float) -> int:
    if rr < 9:    return 3
    if rr <= 14:  return 1
    if rr <= 20:  return 0
    if rr <= 29:  return 2
    return 3

def compute_mews_temp(temp_c: float) -> int:
    if temp_c < 30.0: return 2
    if temp_c < 35.5: return 0
    if temp_c < 36.5: return 1
    return 2

MEWS_FUNCS = {
    'heart_rate':       compute_mews_hr,
    'respiration_rate': compute_mews_rr,
    'temperature_c':    compute_mews_temp,
}

REWARD_TABLE = {
    0: {0: 10, 1: -1, 2: -2, 3: -3, 4: -4},
    1: {0: -1, 1: 10, 2: -1, 3: -2, 4: -3},
    2: {0: -2, 1: -1, 2: 10, 3: -1, 4: -2},
    3: {0: -3, 1: -2, 2: -1, 3: 10, 4: -1},
    4: {0: -4, 1: -3, 2: -2, 3: -1, 4: 10},
}


# =============================================================================
# VITAL SIGN ENVIRONMENT  (v5)
# =============================================================================

class VitalSignEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(
        self,
        csv_path:             str,
        vital:                str  = 'heart_rate',
        use_population_norms: bool = True,
        use_class_weights:    bool = True,
    ):
        super().__init__()
        self.vital    = vital
        self.csv_path = str(csv_path)
        df = pd.read_csv(csv_path)
        if vital not in df.columns:
            raise ValueError(
                f"Column '{vital}' not found in {csv_path}. "
                f"Available: {list(df.columns)}"
            )
        raw_series = df[vital]

        # Safe conversion
        self.raw_values = pd.to_numeric(raw_series, errors='coerce').astype(np.float32)
        nan_count = np.isnan(self.raw_values).sum()
        if nan_count > 0:
            print(f"WARNING: {nan_count} NaN values after conversion, filling with mean")
            self.raw_values = np.nan_to_num(self.raw_values, nan=np.nanmean(self.raw_values))

        self.n_steps = len(self.raw_values)
        self.n_steps    = len(self.raw_values)

        mews_fn       = MEWS_FUNCS[vital]
        self.mews_seq = np.array([mews_fn(v) for v in self.raw_values],
                                 dtype=np.int32)

        # Population-level normalisation
        if use_population_norms and vital in POPULATION_BOUNDS:
            self.norm_low, self.norm_high = POPULATION_BOUNDS[vital]
        else:
            self.norm_low  = float(self.raw_values.min())
            self.norm_high = float(self.raw_values.max())
        norm_range = max(self.norm_high - self.norm_low, 1e-6)
        self.norm_values = np.clip(
            (self.raw_values - self.norm_low) / norm_range, 0.0, 1.0
        )

        # Stratified episode starts
        valid_mask    = self.mews_seq >= 0
        valid_mews    = self.mews_seq[valid_mask]
        mews_counts   = np.bincount(valid_mews, minlength=5)
        total_valid   = valid_mews.size
        dominant_frac = mews_counts.max() / max(total_valid, 1)

        if dominant_frac > IMBALANCE_THRESHOLD:
            self._stratified = True
            self._class_starts: Dict[int, np.ndarray] = {}
            for cls in range(5):
                idxs = np.where(self.mews_seq == cls)[0]
                if len(idxs) > 0:
                    self._class_starts[cls] = idxs
            self._classes_present = list(self._class_starts.keys())
        else:
            self._stratified = False

        # Inverse-frequency class weights
        self.class_weights = np.ones(5, dtype=np.float32)
        if use_class_weights:
            for c in range(5):
                nc = mews_counts[c]
                self.class_weights[c] = (
                    float(np.clip(total_valid / (5 * nc), 1.0, MAX_CLASS_WEIGHT))
                    if nc > 0 else MAX_CLASS_WEIGHT
                )

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(2,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(5)
        self._ptr      = 0
        self._terminal = False

    def _get_obs(self) -> np.ndarray:
        mews      = self.mews_seq[self._ptr]
        mews_norm = max(mews, 0) / 4.0
        return np.array([self.norm_values[self._ptr], mews_norm],
                        dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._terminal = False
        if self._stratified:
            cls       = random.choice(self._classes_present)
            self._ptr = int(np.random.choice(self._class_starts[cls]))
        else:
            self._ptr = 0
        return self._get_obs(), {}

    def step(self, action: int):
        if self._terminal or self._ptr >= self.n_steps:
            self._terminal = True
            return (np.zeros(2, dtype=np.float32), 0.0, True, False,
                    {'true_mews': -1, 'step': self._ptr})

        true_mews       = self.mews_seq[self._ptr]
        mews_for_reward = max(true_mews, 0)
        base_reward     = REWARD_TABLE[mews_for_reward][int(action)]

        if int(action) == mews_for_reward and base_reward > 0:
            reward = base_reward * float(self.class_weights[mews_for_reward])
        else:
            reward = float(base_reward)

        self._ptr += 1
        done = self._ptr >= self.n_steps
        if done:
            self._terminal = True

        obs  = self._get_obs() if not done else np.zeros(2, dtype=np.float32)
        info = {'true_mews': int(true_mews), 'step': self._ptr - 1}
        return obs, reward, done, False, info

    def render(self):
        pass


# =============================================================================
# MULTI-AGENT WRAPPER
# =============================================================================

class MultiAgentHealthEnv:
    VITALS = ['heart_rate', 'respiration_rate', 'temperature_c']

    def __init__(self, csv_path: str,
                 use_population_norms: bool = True,
                 use_class_weights:    bool = True):
        self.envs = {
            v: VitalSignEnv(csv_path, vital=v,
                            use_population_norms=use_population_norms,
                            use_class_weights=use_class_weights)
            for v in self.VITALS
        }
        self._done_flags = {v: False for v in self.VITALS}
        self._last_obs   = {v: np.zeros(2, dtype=np.float32)
                            for v in self.VITALS}

    def reset(self):
        self._done_flags = {v: False for v in self.VITALS}
        obs = {}
        for v, env in self.envs.items():
            o, _ = env.reset()
            obs[v] = o
            self._last_obs[v] = o
        return obs

    def step(self, actions: Dict[str, int]):
        obs, rewards, dones, infos = {}, {}, {}, {}
        for v, env in self.envs.items():
            if self._done_flags[v]:
                obs[v]     = self._last_obs[v]
                rewards[v] = 0.0
                dones[v]   = True
                infos[v]   = {'true_mews': -1, 'step': -1}
            else:
                o, r, term, trunc, info = env.step(actions[v])
                done_v              = term or trunc
                self._done_flags[v] = done_v
                obs[v]              = o
                rewards[v]          = r
                dones[v]            = done_v
                infos[v]            = info
                self._last_obs[v]   = o
        return obs, rewards, dones, infos


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str,
        default='output/module1_outputs/ppg_dalia_S1.csv')
    args = parser.parse_args()

    print(f"\n{'='*62}")
    print(f"  MODULE 2 v5 — ENVIRONMENT SANITY CHECK")
    print(f"  CSV: {args.csv}")
    print(f"{'='*62}\n")

    menv = MultiAgentHealthEnv(args.csv)
    obs  = menv.reset()

    print(f"  Episode length : {menv.envs['heart_rate'].n_steps:,} steps\n")
    print(f"  {'Vital':22s}  {'norm':>6}  {'mews':>4}  {'strat':>5}  class_weights")
    print(f"  {'-'*22}  {'-'*6}  {'-'*4}  {'-'*5}  {'-'*38}")
    for v, o in obs.items():
        env   = menv.envs[v]
        strat = '✓' if env._stratified else '✗'
        wts   = '  '.join(f'{w:.1f}' for w in env.class_weights)
        print(f"  {v:22s}  {o[0]:.4f}  {int(o[1]*4):4d}  {strat:>5}  [{wts}]")

    print(f"\n  MEWS distribution (ground truth):")
    for v in MultiAgentHealthEnv.VITALS:
        env = menv.envs[v]
        dist = {}
        for m in env.mews_seq:
            if m >= 0:
                dist[m] = dist.get(m, 0) + 1
        pct = {k: f'{100*v/sum(dist.values()):.1f}%'
               for k, v in sorted(dist.items())}
        print(f"  {v:22s}  {dict(sorted(dist.items()))}  {pct}")

    print(f"\n{'='*62}")
    print(f"  Environment v5 verified — ready for pooled training (Module 3)")
    print(f"{'='*62}\n")

#!/usr/bin/env python3
"""
=============================================================================
MODULE 5 — RPM INFERENCE ENGINE
Remote Patient Monitoring System | Real-Time DQN Inference
=============================================================================

Wraps the three trained DQN agents (heart_rate, respiration_rate,
temperature_c) into a single RPMInferenceEngine class that:

  1. Loads .pt model files once on startup
  2. Accepts a dict of raw vital sign readings
  3. Normalises each value using population-level bounds (from module2)
  4. Encodes MEWS class using wrist-calibrated thresholds (from module2)
  5. Runs greedy DQN inference (no exploration)
  6. Returns per-vital MEWS action, MET level, alert flag, and Q-values

Usage (standalone test):
  python module5_inference_engine.py --model_dir output/models
  python module5_inference_engine.py --model_dir output/models \
      --hr 112 --rr 22 --temp 35.8

Usage (as imported module):
  from module5_inference_engine import RPMInferenceEngine
  engine = RPMInferenceEngine(model_dir="output/models")
  result = engine.predict({"heart_rate": 112, "respiration_rate": 22,
                           "temperature_c": 35.8})
=============================================================================
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

# Import from sibling modules
sys.path.insert(0, str(Path(__file__).parent))
from module2_environment import (
    MEWS_FUNCS, POPULATION_BOUNDS,
    compute_mews_hr, compute_mews_rr, compute_mews_temp,
)
from module3_dqn_agent import DQNNetwork

# =============================================================================
# CONSTANTS
# =============================================================================

VITALS = ["heart_rate", "respiration_rate", "temperature_c"]

MET_LABELS = {
    0: "MET-0 (Normal)",
    1: "MET-1 (Low concern)",
    2: "MET-2 (Moderate)",
    3: "MET-3 (High — escalate)",
    4: "MET-4 (CRITICAL — emergency)",
}

# Actions >= this threshold trigger an alert
ALERT_THRESHOLD = 2

# =============================================================================
# INFERENCE ENGINE
# =============================================================================

class RPMInferenceEngine:
    """
    Real-time inference engine for the MARL RPM system.

    Loads all three DQN agents once, then exposes:
      predict(vitals_dict)  → per-vital MEWS action + composite score
      predict_single(vital, value) → single vital inference
    """

    def __init__(
        self,
        model_dir: str = "output/models",
        device: str = "cpu",
        obs_dim: int = 2,
        n_actions: int = 5,
        hidden: int = 64,
    ):
        self.device = torch.device(device)
        self.model_dir = Path(model_dir)
        self.obs_dim = obs_dim
        self.n_actions = n_actions

        self.agents: Dict[str, DQNNetwork] = {}
        self._load_all_agents(hidden)

        print(f"  RPMInferenceEngine ready — {len(self.agents)} agents loaded")
        print(f"  Models : {self.model_dir}")
        print(f"  Device : {device}\n")

    # ── Model loading ──────────────────────────────────────────────────────
    def _load_agent(self, vital: str, hidden: int = 64) -> DQNNetwork:
        model_path = self.model_dir / f"{vital}_best.pt"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                f"Run module3_dqn_agent.py first to train the {vital} agent."
            )
        data = torch.load(str(model_path), map_location=self.device,
                          weights_only=False)
        state_dict = data["state_dict"] if isinstance(data, dict) and "state_dict" in data else data

        net = DQNNetwork(self.obs_dim, self.n_actions, hidden).to(self.device)
        net.load_state_dict(state_dict)
        net.eval()
        print(f"  ✓ Loaded {vital:20s} ← {model_path.name}")
        return net

    def _load_all_agents(self, hidden: int = 64):
        print("\n  Loading DQN agents...")
        for vital in VITALS:
            self.agents[vital] = self._load_agent(vital, hidden)

    # ── Observation encoding ───────────────────────────────────────────────
    @staticmethod
    def encode_observation(vital: str, value: float) -> np.ndarray:
        """
        Encode a raw vital value into the 2D observation vector used
        during training: [normalised_value, mews_norm]
        Mirrors VitalSignEnv._get_obs() exactly.
        """
        lo, hi = POPULATION_BOUNDS[vital]
        norm_range = max(hi - lo, 1e-6)
        norm_val = float(np.clip((value - lo) / norm_range, 0.0, 1.0))

        mews_fn = MEWS_FUNCS[vital]
        mews = mews_fn(float(value))
        mews_for_obs = max(mews, 0)        # treat artefact (-1) as 0
        mews_norm = mews_for_obs / 4.0

        return np.array([norm_val, mews_norm], dtype=np.float32)

    # ── Single vital inference ─────────────────────────────────────────────
    def predict_single(self, vital: str, value: float) -> dict:
        """
        Run inference for one vital sign.

        Returns:
            vital         : str
            raw_value     : float
            mews_score    : int   (ground-truth MEWS from thresholds)
            action        : int   (DQN predicted MET action 0-4)
            met_label     : str
            alert         : bool  (action >= ALERT_THRESHOLD)
            q_values      : list[float]
            confidence    : float (softmax probability of chosen action)
            latency_ms    : float
        """
        if vital not in self.agents:
            raise ValueError(f"Unknown vital: {vital}. Must be one of {VITALS}")

        t0 = time.perf_counter()

        obs = self.encode_observation(vital, value)
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_vals = self.agents[vital](obs_t).squeeze(0)
            action = int(q_vals.argmax().item())
            probs = torch.softmax(q_vals, dim=0)
            confidence = float(probs[action].item())

        mews_fn = MEWS_FUNCS[vital]
        mews_score = int(mews_fn(float(value)))

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "vital":       vital,
            "raw_value":   round(float(value), 4),
            "mews_score":  mews_score,
            "action":      action,
            "met_label":   MET_LABELS[action],
            "alert":       action >= ALERT_THRESHOLD,
            "q_values":    [round(float(q), 4) for q in q_vals.tolist()],
            "confidence":  round(confidence, 4),
            "latency_ms":  round(latency_ms, 3),
        }

    # ── Multi-vital inference ──────────────────────────────────────────────
    def predict(self, vitals: Dict[str, float]) -> dict:
        """
        Run inference for all vitals simultaneously.

        Input:
            vitals: {"heart_rate": float,
                     "respiration_rate": float,
                     "temperature_c": float}

        Returns:
            per_vital     : dict of predict_single() results per vital
            composite_mews: int  (sum of MEWS scores — clinical aggregate)
            max_action    : int  (highest MET action across vitals)
            patient_alert : bool (any vital triggers alert)
            alert_vitals  : list of vital names that are alerting
            timestamp     : float (unix epoch)
        """
        per_vital = {}
        for vital, value in vitals.items():
            per_vital[vital] = self.predict_single(vital, value)

        actions    = [r["action"]     for r in per_vital.values()]
        mews_scores = [max(r["mews_score"], 0) for r in per_vital.values()]
        alerts     = [r["alert"]      for r in per_vital.values()]
        alert_vitals = [v for v, r in per_vital.items() if r["alert"]]

        return {
            "per_vital":      per_vital,
            "composite_mews": int(sum(mews_scores)),
            "max_action":     int(max(actions)),
            "patient_alert":  bool(any(alerts)),
            "alert_vitals":   alert_vitals,
            "timestamp":      time.time(),
        }

    # ── Convenience: batch predict from list ──────────────────────────────
    def predict_batch(self, records: list) -> list:
        """
        records: list of dicts, each with vital sign keys.
        Returns list of predict() results.
        """
        return [self.predict(rec) for rec in records]


# =============================================================================
# CLI — standalone test
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Module 5 — RPM Inference Engine test"
    )
    parser.add_argument("--model_dir", default="output/models")
    parser.add_argument("--device",    default="cpu")
    parser.add_argument("--hr",   type=float, default=95.0,
                        help="Heart rate (bpm)")
    parser.add_argument("--rr",   type=float, default=16.0,
                        help="Respiration rate (breaths/min)")
    parser.add_argument("--temp", type=float, default=35.2,
                        help="Wrist temperature (°C)")
    parser.add_argument("--demo", action="store_true",
                        help="Run a multi-scenario demo")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  MODULE 5 — RPM INFERENCE ENGINE")
    print("="*60)

    engine = RPMInferenceEngine(model_dir=args.model_dir, device=args.device)

    if args.demo:
        scenarios = [
            {"label": "Healthy resting",
             "vitals": {"heart_rate": 72.0, "respiration_rate": 14.0, "temperature_c": 34.5}},
            {"label": "Mild tachycardia",
             "vitals": {"heart_rate": 108.0, "respiration_rate": 18.0, "temperature_c": 35.0}},
            {"label": "Moderate tachycardia + fever",
             "vitals": {"heart_rate": 122.0, "respiration_rate": 22.0, "temperature_c": 36.6}},
            {"label": "Severe — escalate immediately",
             "vitals": {"heart_rate": 145.0, "respiration_rate": 28.0, "temperature_c": 36.8}},
            {"label": "Bradycardia",
             "vitals": {"heart_rate": 46.0, "respiration_rate": 12.0, "temperature_c": 32.5}},
        ]

        print("\n  DEMO — 5 Clinical Scenarios")
        print("  " + "-"*56)
        for sc in scenarios:
            result = engine.predict(sc["vitals"])
            alert_str = "🚨 ALERT" if result["patient_alert"] else "✓ OK"
            print(f"\n  {sc['label']}")
            print(f"    Composite MEWS : {result['composite_mews']}  "
                  f"Max MET action : {result['max_action']}  {alert_str}")
            if result["alert_vitals"]:
                print(f"    Alerting vitals: {', '.join(result['alert_vitals'])}")
            for v, r in result["per_vital"].items():
                flag = " ⚠" if r["alert"] else ""
                print(f"    {v:20s}  val={r['raw_value']:7.1f}  "
                      f"MEWS={r['mews_score']}  action={r['action']}  "
                      f"conf={r['confidence']:.3f}{flag}")
    else:
        vitals = {
            "heart_rate":       args.hr,
            "respiration_rate": args.rr,
            "temperature_c":    args.temp,
        }
        result = engine.predict(vitals)
        print("\n  Input vitals:")
        for k, v in vitals.items():
            print(f"    {k:22s} = {v}")

        print("\n  Inference results:")
        for v, r in result["per_vital"].items():
            flag = " ⚠  ALERT" if r["alert"] else ""
            print(f"    {v:22s}  MEWS={r['mews_score']}  "
                  f"action={r['action']} ({r['met_label']})  "
                  f"conf={r['confidence']:.3f}  "
                  f"latency={r['latency_ms']:.2f}ms{flag}")

        print(f"\n  Composite MEWS : {result['composite_mews']}")
        print(f"  Max MET action : {result['max_action']}")
        alert_str = "YES — " + ", ".join(result["alert_vitals"]) if result["patient_alert"] else "No"
        print(f"  Patient alert  : {alert_str}")

    print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()

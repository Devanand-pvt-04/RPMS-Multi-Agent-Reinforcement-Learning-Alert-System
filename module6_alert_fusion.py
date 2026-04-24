#!/usr/bin/env python3
"""
=============================================================================
MODULE 6 -- ALERT FUSION & ESCALATION LAYER  (v2 -- ASCII-safe)
Remote Patient Monitoring System | Composite MEWS + MET Escalation Logic
=============================================================================
Fix v1->v2:
  - All unicode symbols (>= <= -> -- ) replaced with ASCII equivalents
    so triggered_rule strings survive Windows cp1252 CSV encoding.

Clinical escalation rules:
  Rule 1 -- ANY single vital action >= 3  -> immediate escalation
  Rule 2 -- Composite MEWS >= 5           -> auto escalate
  Rule 3 -- Two or more vitals action >= 2 -> moderate escalation
  Rule 4 -- Single vital action == 2
  Rule 5 -- Single vital action == 1
  Sustained upgrade: same vital alerts for N consecutive readings
=============================================================================
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

ESCALATION_LEVELS = {
    0: "NORMAL      -- Continue routine monitoring",
    1: "LOW         -- Increase monitoring frequency",
    2: "MODERATE    -- Notify ward nurse",
    3: "HIGH        -- Contact MET team",
    4: "CRITICAL    -- Activate emergency response",
}

LEVEL_COLOURS = {0: "green", 1: "yellow", 2: "orange", 3: "red", 4: "darkred"}


@dataclass
class PatientDecision:
    timestamp:         float
    escalation_level:  int
    escalation_label:  str
    patient_alert:     bool
    alert_vitals:      List[str]
    composite_mews:    int
    max_action:        int
    triggered_rule:    str
    cooperative_score: float
    per_vital:         Dict
    sustained_alerts:  Dict[str, int] = field(default_factory=dict)
    colour:            str = "green"
    recommendation:    str = ""


class AlertFusionLayer:
    """
    Stateful fusion layer.
    Applies clinical escalation rules to Module 5 predict() output.
    Tracks sustained alerts across a rolling window.
    Computes cooperative confidence score (weighted agent agreement).
    """

    def __init__(
        self,
        sustained_window:   int   = 5,
        sustained_upgrade:  int   = 1,
        composite_thresh:   int   = 5,
        confidence_weights: Optional[Dict[str, float]] = None,
    ):
        self.sustained_window  = sustained_window
        self.sustained_upgrade = sustained_upgrade
        self.composite_thresh  = composite_thresh
        self.conf_weights = confidence_weights or {
            "heart_rate":       0.45,
            "respiration_rate": 0.35,
            "temperature_c":    0.20,
        }
        self._alert_history: Dict[str, deque] = {
            v: deque(maxlen=sustained_window)
            for v in ["heart_rate", "respiration_rate", "temperature_c"]
        }

    def _apply_rules(self, per_vital, composite_mews, max_action, alert_vitals):
        for vital, r in per_vital.items():
            if r["action"] >= 3:
                lvl = 3 if r["action"] == 3 else 4
                return lvl, f"Rule 1: {vital} action={r['action']} (MET>=3)"

        if composite_mews >= self.composite_thresh:
            return 3, f"Rule 2: Composite MEWS={composite_mews} >= {self.composite_thresh}"

        moderate_count = sum(1 for r in per_vital.values() if r["action"] >= 2)
        if moderate_count >= 2:
            return 2, f"Rule 3: {moderate_count} vitals with action>=2"

        if max_action == 2:
            return 2, f"Rule 4: max action=2 ({', '.join(alert_vitals)})"

        if max_action == 1:
            return 1, "Rule 5: max action=1 -- low concern"

        return 0, "All vitals normal"

    def _update_sustained(self, per_vital):
        counts = {}
        for vital, r in per_vital.items():
            self._alert_history[vital].append(r["alert"])
            counts[vital] = sum(self._alert_history[vital])
        return counts

    def _sustained_upgrade(self, sustained, level):
        for vital, count in sustained.items():
            if count >= self.sustained_window:
                new_level = min(level + self.sustained_upgrade, 4)
                if new_level > level:
                    return new_level, (
                        f"Sustained: {vital} alerted "
                        f"{count}/{self.sustained_window} readings"
                    )
        return level, ""

    def _cooperative_score(self, per_vital):
        score = sum(
            self.conf_weights.get(v, 0.33) * r["confidence"]
            for v, r in per_vital.items()
        )
        total_weight = sum(self.conf_weights.get(v, 0.33) for v in per_vital)
        return round(score / max(total_weight, 1e-6), 4)

    def evaluate(self, predict_result: dict) -> PatientDecision:
        per_vital      = predict_result["per_vital"]
        composite_mews = predict_result["composite_mews"]
        max_action     = predict_result["max_action"]
        alert_vitals   = predict_result["alert_vitals"]
        patient_alert  = predict_result["patient_alert"]

        level, rule = self._apply_rules(
            per_vital, composite_mews, max_action, alert_vitals
        )
        sustained = self._update_sustained(per_vital)
        level, upgrade_note = self._sustained_upgrade(sustained, level)
        if upgrade_note:
            rule = upgrade_note

        coop_score = self._cooperative_score(per_vital)
        recommendation = self._build_recommendation(
            level, alert_vitals, per_vital, coop_score
        )

        return PatientDecision(
            timestamp         = predict_result.get("timestamp", time.time()),
            escalation_level  = level,
            escalation_label  = ESCALATION_LEVELS[level],
            patient_alert     = level >= 2,
            alert_vitals      = alert_vitals,
            composite_mews    = composite_mews,
            max_action        = max_action,
            triggered_rule    = rule,
            cooperative_score = coop_score,
            per_vital         = per_vital,
            sustained_alerts  = sustained,
            colour            = LEVEL_COLOURS[level],
            recommendation    = recommendation,
        )

    def _build_recommendation(self, level, alert_vitals, per_vital, coop_score):
        if level == 0:
            return "Patient stable. Continue scheduled monitoring."
        if level == 1:
            return (
                f"Mild deviation in {', '.join(alert_vitals) or 'vitals'}. "
                f"Increase check frequency to every 30 minutes."
            )
        if level == 2:
            vitals_str = ", ".join(
                f"{v} (MEWS {r['mews_score']})"
                for v, r in per_vital.items() if r["alert"]
            )
            return (
                f"Moderate concern: {vitals_str}. "
                f"Notify ward nurse. Re-assess in 15 minutes. "
                f"Agent confidence: {coop_score:.1%}"
            )
        if level == 3:
            return (
                "HIGH PRIORITY: Contact MET team immediately. "
                f"Vitals: {', '.join(alert_vitals)}. "
                f"Agent confidence: {coop_score:.1%}"
            )
        return (
            "CRITICAL EMERGENCY: Activate emergency response NOW. "
            f"All available personnel to bedside. "
            f"Agent confidence: {coop_score:.1%}"
        )

    def reset(self):
        for v in self._alert_history:
            self._alert_history[v].clear()


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from module5_inference_engine import RPMInferenceEngine

    print("\n" + "="*60)
    print("  MODULE 6 v2 -- ALERT FUSION LAYER TEST")
    print("="*60)

    engine = RPMInferenceEngine(model_dir="output/models")
    fusion = AlertFusionLayer()

    scenarios = [
        {"label": "Normal",
         "vitals": {"heart_rate": 72.0, "respiration_rate": 14.0, "temperature_c": 34.5}},
        {"label": "Low concern",
         "vitals": {"heart_rate": 108.0, "respiration_rate": 18.0, "temperature_c": 35.1}},
        {"label": "Moderate",
         "vitals": {"heart_rate": 118.0, "respiration_rate": 23.0, "temperature_c": 35.8}},
        {"label": "High -- escalate",
         "vitals": {"heart_rate": 132.0, "respiration_rate": 26.0, "temperature_c": 36.7}},
        {"label": "Critical",
         "vitals": {"heart_rate": 148.0, "respiration_rate": 32.0, "temperature_c": 36.9}},
    ]
    print()
    for sc in scenarios:
        result   = engine.predict(sc["vitals"])
        decision = fusion.evaluate(result)
        print(f"  [{sc['label']:20s}]  Level {decision.escalation_level}  "
              f"CoopScore={decision.cooperative_score:.3f}")
        print(f"    {decision.escalation_label}")
        print(f"    Rule : {decision.triggered_rule}")
        print(f"    Rec  : {decision.recommendation[:80]}")
        print()
    print("="*60 + "\n")

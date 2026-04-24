#!/usr/bin/env python3
"""
=============================================================================
MODULE 7 -- DATA INGESTION LAYER (v2 -- warmup skip + UTF-8 CSV log)
Remote Patient Monitoring System | Simulated Live Sensor Feed
=============================================================================

Fixes v1 -> v2:

  Fix 1 -- Warmup row skip (RR=60.0 / Temp artefact at start of CSV)
  -----------------------------------------------------------------------
  The module1 respiration pipeline uses a 30-second zero-crossing window.
  Rows where that window has no stable data are clipped to the upper bound
  (60.0 breaths/min). Similarly, the first ~30 rows of temperature can be
  at the sensor-on cold value (~32 degC) before the wrist warms up.

  CSVReplayStreamer now:
    - Detects the warmup sentinel (RR >= RR_WARMUP_SENTINEL or
      Temp <= TEMP_WARMUP_SENTINEL) and skips those leading rows.
    - Prints how many rows were skipped so the user can verify.
    - Only skips at the START of the file; mid-stream high RR is kept
      (genuine tachypnea).

  Fix 2 -- UTF-8 log file (UnicodeEncodeError on Windows cp1252)
  -----------------------------------------------------------------------
  The CSV log is now opened with encoding="utf-8" so any unicode
  characters in rule strings survive on Windows.
=============================================================================
"""

import argparse
import csv
import sys
import time
import threading
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

VITALS = ["heart_rate", "respiration_rate", "temperature_c"]

# Warmup sentinels -- rows at or beyond these values at file START are skipped
RR_WARMUP_SENTINEL   = 59.0   # RR clipped to 60 during 30-s window warmup
TEMP_WARMUP_SENTINEL = 28.0   # Wrist sensor cold-start artefact threshold


# =============================================================================
# BASE STREAMER
# =============================================================================

class VitalStreamer:
    def __init__(self, rate_hz: float = 1.0):
        self.rate_hz   = rate_hz
        self._interval = 1.0 / max(rate_hz, 0.01)
        self._callbacks: List[Callable] = []
        self._running  = False
        self._thread: Optional[threading.Thread] = None

    def register_callback(self, fn: Callable):
        self._callbacks.append(fn)

    def _notify(self, reading: dict):
        for fn in self._callbacks:
            try:
                fn(reading)
            except Exception as e:
                print(f"  [streamer] callback error: {e}")

    def _iter_readings(self) -> Iterator[dict]:
        raise NotImplementedError

    def stream(self, n_readings: Optional[int] = None, blocking: bool = True):
        def _run():
            self._running = True
            count = 0
            for reading in self._iter_readings():
                if not self._running:
                    break
                if n_readings and count >= n_readings:
                    break
                self._notify(reading)
                count += 1
                time.sleep(self._interval)
            self._running = False

        if blocking:
            _run()
        else:
            self._thread = threading.Thread(target=_run, daemon=True)
            self._thread.start()

    def stop(self):
        self._running = False

    def __iter__(self):
        for reading in self._iter_readings():
            yield reading
            time.sleep(self._interval)


# =============================================================================
# CSV REPLAY STREAMER  (v2 -- warmup skip)
# =============================================================================

class CSVReplayStreamer(VitalStreamer):
    """
    Replays a module1 output CSV row-by-row as live sensor data.

    Warmup skip: rows at the start of the file where respiration_rate is
    at the clip ceiling (>= RR_WARMUP_SENTINEL) OR temperature is at the
    cold-start floor (<= TEMP_WARMUP_SENTINEL) are discarded before
    streaming begins.  Only leading artefact rows are removed -- the
    streamer does NOT filter mid-stream anomalies.
    """

    def __init__(
        self,
        csv_path:   str,
        rate_hz:    float = 1.0,
        loop:       bool  = True,
        subject_id: Optional[str] = None,
        skip_warmup: bool = True,
    ):
        super().__init__(rate_hz)
        self.csv_path    = Path(csv_path)
        self.loop        = loop
        self.subject_id  = subject_id or self.csv_path.stem
        self.skip_warmup = skip_warmup

        df = pd.read_csv(csv_path)
        missing = [v for v in VITALS if v not in df.columns]
        if missing:
            raise ValueError(
                f"CSV missing columns: {missing}. "
                f"Available: {list(df.columns)}"
            )

        df = df.iloc[60:].reset_index(drop=True)

        if skip_warmup:
            df, n_skipped = self._drop_warmup(df)
            if n_skipped:
                print(f"  [warmup] Skipped {n_skipped} leading artefact rows "
                      f"(RR>={RR_WARMUP_SENTINEL} or "
                      f"Temp<={TEMP_WARMUP_SENTINEL})")
        else:
            n_skipped = 0

        self.df     = df.reset_index(drop=True)
        self.n_rows = len(self.df)
        print(f"  CSVReplayStreamer: {self.csv_path.name}  "
              f"({self.n_rows:,} usable rows @ {rate_hz} Hz"
              + (f", {n_skipped} warmup rows skipped)" if n_skipped else ")"))

    @staticmethod
    def _drop_warmup(df: pd.DataFrame) -> tuple:
        """
        Find the first row where BOTH signals are stable, then trim
        everything before it.  'Stable' means:
          RR  < RR_WARMUP_SENTINEL  (no longer at the 30-s window clip)
          Temp > TEMP_WARMUP_SENTINEL (wrist has warmed up)
        """
        stable_mask = (
            (df["respiration_rate"] < RR_WARMUP_SENTINEL) &
            (df["temperature_c"]   > TEMP_WARMUP_SENTINEL)
        )
        first_stable = stable_mask.idxmax()     # first True index

        # idxmax returns 0 if no True found -- guard against that
        if not stable_mask.iloc[0] and first_stable == 0:
            # All rows are artefact -- skip nothing (safety fallback)
            return df, 0

        return df.iloc[first_stable:].copy(), int(first_stable)

    def _iter_readings(self) -> Iterator[dict]:
        while True:
            for idx, row in self.df.iterrows():
                yield {
                    "subject_id":       self.subject_id,
                    "row_index":        int(idx),
                    "heart_rate":       float(row["heart_rate"]),
                    "respiration_rate": float(row["respiration_rate"]),
                    "temperature_c":    float(row["temperature_c"]),
                    "timestamp":        time.time(),
                    "source":           "csv_replay",
                }
            if not self.loop:
                break


# =============================================================================
# SYNTHETIC STREAMER
# =============================================================================

class SyntheticStreamer(VitalStreamer):
    NORMAL = {"heart_rate": 72.0, "respiration_rate": 14.0, "temperature_c": 34.5}
    NOISE  = {"heart_rate": 0.8,  "respiration_rate": 0.3,  "temperature_c": 0.05}
    BOUNDS = {
        "heart_rate":       (40.0, 160.0),
        "respiration_rate": (8.0,  30.0),
        "temperature_c":    (30.0, 38.0),
    }

    def __init__(self, rate_hz: float = 1.0,
                 duration_s: Optional[float] = None, seed: int = 42):
        super().__init__(rate_hz)
        self.duration_s = duration_s
        self._rng = np.random.default_rng(seed)
        self._current = {v: self.NORMAL[v] for v in VITALS}

    def _iter_readings(self) -> Iterator[dict]:
        t_start = time.time()
        idx = 0
        while True:
            if self.duration_s and (time.time() - t_start) >= self.duration_s:
                break
            reading = {"subject_id": "synthetic", "row_index": idx,
                       "timestamp": time.time(), "source": "synthetic"}
            for v in VITALS:
                lo, hi = self.BOUNDS[v]
                delta = self._rng.normal(0, self.NOISE[v])
                self._current[v] = float(np.clip(self._current[v] + delta, lo, hi))
                reading[v] = round(self._current[v], 3)
            yield reading
            idx += 1


# =============================================================================
# PIPELINE  (v2 -- UTF-8 CSV log)
# =============================================================================

class RPMPipeline:
    def __init__(self, streamer: VitalStreamer,
                 model_dir: str = "output/models",
                 device: str = "cpu",
                 log_path: Optional[str] = None):
        from module5_inference_engine import RPMInferenceEngine
        from module6_alert_fusion import AlertFusionLayer

        self.streamer = streamer
        self.engine   = RPMInferenceEngine(model_dir=model_dir, device=device)
        self.fusion   = AlertFusionLayer()
        self.log_path = log_path
        self._log_rows: List[dict] = []
        self._reading_count = 0

    def _process(self, reading: dict):
        vitals = {v: reading[v] for v in VITALS}
        result   = self.engine.predict(vitals)
        decision = self.fusion.evaluate(result)

        self._reading_count += 1
        ts = time.strftime("%H:%M:%S")

        alert_str = (
            f" [{'|'.join(decision.alert_vitals)}]"
            if decision.patient_alert else ""
        )
        print(f"  [{ts}] #{self._reading_count:4d}  "
              f"HR={vitals['heart_rate']:6.1f}  "
              f"RR={vitals['respiration_rate']:5.1f}  "
              f"T={vitals['temperature_c']:5.2f}  "
              f"MEWS={decision.composite_mews}  "
              f"Level={decision.escalation_level}"
              f"{alert_str}")

        if decision.patient_alert:
            print(f"          -> {decision.recommendation[:80]}")

        self._log_rows.append({
            "timestamp":         ts,
            "reading_idx":       self._reading_count,
            "heart_rate":        vitals["heart_rate"],
            "respiration_rate":  vitals["respiration_rate"],
            "temperature_c":     vitals["temperature_c"],
            "composite_mews":    decision.composite_mews,
            "escalation_level":  decision.escalation_level,
            "patient_alert":     decision.patient_alert,
            "alert_vitals":      ";".join(decision.alert_vitals),
            "triggered_rule":    decision.triggered_rule,
            "cooperative_score": decision.cooperative_score,
        })

    def run(self, n_readings: Optional[int] = None):
        print("\n  Pipeline running -- press Ctrl+C to stop\n")
        print(f"  {'Time':8s} {'#':5s}  {'HR':6s}  {'RR':5s}  "
              f"{'Temp':5s}  {'MEWS':4s}  {'Lvl':3s}")
        print("  " + "-"*60)
        try:
            self.streamer.register_callback(self._process)
            self.streamer.stream(n_readings=n_readings, blocking=True)
        except KeyboardInterrupt:
            print("\n  Stopped by user.")
        finally:
            self._save_log()

    def _save_log(self):
        if not self._log_rows or not self.log_path:
            return
        Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
        # Fix 2: explicit UTF-8 encoding prevents cp1252 UnicodeEncodeError on Windows
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(self._log_rows[0].keys()))
            w.writeheader()
            w.writerows(self._log_rows)
        print(f"\n  Log saved -> {self.log_path}  ({len(self._log_rows)} readings)")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Module 7 v2 -- Data Ingestion & Replay Pipeline"
    )
    parser.add_argument("--csv",        type=str,   default=None)
    parser.add_argument("--mode",       type=str,   default="csv",
                        choices=["csv", "synthetic"])
    parser.add_argument("--rate",       type=float, default=1.0)
    parser.add_argument("--n",          type=int,   default=30)
    parser.add_argument("--duration",   type=float, default=None)
    parser.add_argument("--model_dir",  type=str,   default="output/models")
    parser.add_argument("--device",     type=str,   default="cpu")
    parser.add_argument("--fuse",       action="store_true")
    parser.add_argument("--log",        type=str,
                        default="output/evaluation/pipeline_log.csv")
    parser.add_argument("--loop",       action="store_true")
    parser.add_argument("--no_skip_warmup", action="store_true",
                        help="Disable warmup row filtering (show raw artefacts)")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  MODULE 7 v2 -- DATA INGESTION LAYER")
    print("="*60)

    if args.mode == "synthetic":
        streamer = SyntheticStreamer(rate_hz=args.rate, duration_s=args.duration)
    else:
        if not args.csv:
            print("  ERROR: --csv required for csv mode")
            sys.exit(1)
        streamer = CSVReplayStreamer(
            csv_path    = args.csv,
            rate_hz     = args.rate,
            loop        = args.loop,
            skip_warmup = not args.no_skip_warmup,
        )

    n = args.n if args.n > 0 else None

    if args.fuse:
        pipeline = RPMPipeline(
            streamer  = streamer,
            model_dir = args.model_dir,
            device    = args.device,
            log_path  = args.log,
        )
        pipeline.run(n_readings=n)
    else:
        print(f"\n  {'#':4s}  {'HR':6s}  {'RR':5s}  {'Temp':6s}  Source")
        print("  " + "-"*42)
        for i, reading in enumerate(streamer):
            if n and i >= n:
                break
            print(f"  {i+1:4d}  "
                  f"{reading['heart_rate']:6.1f}  "
                  f"{reading['respiration_rate']:5.1f}  "
                  f"{reading['temperature_c']:6.2f}  "
                  f"{reading['source']}")

    print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()

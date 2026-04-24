#!/usr/bin/env python3
"""
=============================================================================
MODULE 8 — FastAPI BACKEND
Remote Patient Monitoring System | REST API Server
=============================================================================

Exposes the RPM inference pipeline as a REST API.

Endpoints:
  POST /predict          — single reading inference
  POST /predict/batch    — batch of readings
  GET  /stream           — Server-Sent Events live stream (from CSV replay)
  GET  /history          — last N decisions from in-memory log
  GET  /status           — server health + model info
  GET  /vitals/ranges    — MEWS threshold reference

Install dependencies:
  pip install fastapi uvicorn sse-starlette

Run:
  python module8_api_server.py
  python module8_api_server.py --model_dir output/models --port 8000
  python module8_api_server.py --stream_csv output/module1_outputs/ppg_dalia_S1.csv

Access:
  API docs  → http://localhost:8000/docs
  Dashboard → run module9_dashboard.py separately
=============================================================================
"""

import argparse
import asyncio
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent))

# FastAPI — graceful import error
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel, Field
    import uvicorn
    _FASTAPI_OK = True
except ImportError:
    _FASTAPI_OK = False
    print("  FastAPI not installed. Run: pip install fastapi uvicorn sse-starlette")

from module5_inference_engine import RPMInferenceEngine
from module6_alert_fusion import AlertFusionLayer, PatientDecision


# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class VitalsInput(BaseModel):
    heart_rate:       float = Field(..., ge=20,  le=300, description="BPM")
    respiration_rate: float = Field(..., ge=2,   le=60,  description="breaths/min")
    temperature_c:    float = Field(..., ge=25,  le=45,  description="Wrist °C")
    subject_id:       Optional[str] = Field(None, description="Patient/subject ID")
    timestamp:        Optional[float] = Field(None, description="Unix epoch")

class BatchVitalsInput(BaseModel):
    readings: List[VitalsInput]

class PredictResponse(BaseModel):
    subject_id:        Optional[str]
    timestamp:         float
    escalation_level:  int
    escalation_label:  str
    patient_alert:     bool
    alert_vitals:      List[str]
    composite_mews:    int
    max_action:        int
    triggered_rule:    str
    cooperative_score: float
    recommendation:    str
    per_vital:         Dict
    colour:            str


# =============================================================================
# APP FACTORY
# =============================================================================

def create_app(
    model_dir: str = "output/models",
    device: str = "cpu",
    history_size: int = 500,
    stream_csv: Optional[str] = None,
    stream_rate_hz: float = 1.0,
) -> "FastAPI":

    if not _FASTAPI_OK:
        raise ImportError("FastAPI required: pip install fastapi uvicorn")

    app = FastAPI(
        title="RPM Multi-Agent DRL System",
        description="Real-time Remote Patient Monitoring using Multi-Agent DQN",
        version="1.0.0",
    )

    # CORS — allow dashboard on any port
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Load models once at startup
    engine  = RPMInferenceEngine(model_dir=model_dir, device=device)
    fusion  = AlertFusionLayer()
    history: deque = deque(maxlen=history_size)

    # ── Helper ──────────────────────────────────────────────────────────
    def _run_inference(reading: VitalsInput) -> PredictResponse:
        vitals = {
            "heart_rate":       reading.heart_rate,
            "respiration_rate": reading.respiration_rate,
            "temperature_c":    reading.temperature_c,
        }
        result   = engine.predict(vitals)
        decision = fusion.evaluate(result)

        resp = PredictResponse(
            subject_id        = reading.subject_id,
            timestamp         = reading.timestamp or result["timestamp"],
            escalation_level  = decision.escalation_level,
            escalation_label  = decision.escalation_label,
            patient_alert     = decision.patient_alert,
            alert_vitals      = decision.alert_vitals,
            composite_mews    = decision.composite_mews,
            max_action        = decision.max_action,
            triggered_rule    = decision.triggered_rule,
            cooperative_score = decision.cooperative_score,
            recommendation    = decision.recommendation,
            per_vital         = decision.per_vital,
            colour            = decision.colour,
        )
        history.append(resp.dict())
        return resp

    # ── Endpoints ────────────────────────────────────────────────────────

    @app.get("/status")
    def status():
        return {
            "status":      "ok",
            "model_dir":   model_dir,
            "device":      device,
            "agents":      list(engine.agents.keys()),
            "history_len": len(history),
            "time":        time.time(),
        }

    @app.get("/vitals/ranges")
    def vitals_ranges():
        return {
            "heart_rate": {
                "MEWS-0": "51–100 bpm (normal)",
                "MEWS-1": "101–110 bpm (mild tachy)",
                "MEWS-2": "111–129 bpm (moderate)",
                "MEWS-3": "40–50 or ≥130 bpm (severe)",
            },
            "respiration_rate": {
                "MEWS-0": "15–20 breaths/min (normal)",
                "MEWS-1": "9–14 breaths/min",
                "MEWS-2": "21–29 breaths/min",
                "MEWS-3": "<9 or ≥30 breaths/min",
            },
            "temperature_c": {
                "MEWS-0": "33.0–35.4°C wrist (normal core equiv.)",
                "MEWS-1": "35.5–36.4°C wrist (low-grade fever equiv.)",
                "MEWS-2": "<33.0 or ≥36.5°C wrist (hypo/fever equiv.)",
            },
            "note": "Wrist-calibrated thresholds (−2°C offset from oral MEWS)"
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(reading: VitalsInput):
        try:
            return _run_inference(reading)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/predict/batch")
    def predict_batch(batch: BatchVitalsInput):
        results = []
        for reading in batch.readings:
            try:
                results.append(_run_inference(reading).dict())
            except Exception as e:
                results.append({"error": str(e)})
        return {"count": len(results), "results": results}

    @app.get("/history")
    def get_history(n: int = 50):
        items = list(history)
        return {"count": len(items), "history": items[-n:]}

    @app.get("/stream")
    async def stream_vitals(n: int = 100, rate_hz: float = stream_rate_hz):
        """
        Server-Sent Events endpoint.
        Replays CSV or generates synthetic vitals and streams decisions.
        """
        if stream_csv:
            from module7_data_ingestion import CSVReplayStreamer
            streamer = CSVReplayStreamer(stream_csv, rate_hz=rate_hz, loop=True)
        else:
            from module7_data_ingestion import SyntheticStreamer
            streamer = SyntheticStreamer(rate_hz=rate_hz)

        import json

        async def event_generator():
            count = 0
            interval = 1.0 / max(rate_hz, 0.1)
            for reading in streamer:
                if count >= n:
                    break
                vitals = {
                    "heart_rate":       reading["heart_rate"],
                    "respiration_rate": reading["respiration_rate"],
                    "temperature_c":    reading["temperature_c"],
                }
                result   = engine.predict(vitals)
                decision = fusion.evaluate(result)
                payload  = {
                    "reading_idx":      count,
                    "vitals":           vitals,
                    "escalation_level": decision.escalation_level,
                    "patient_alert":    decision.patient_alert,
                    "composite_mews":   decision.composite_mews,
                    "alert_vitals":     decision.alert_vitals,
                    "colour":           decision.colour,
                    "timestamp":        reading["timestamp"],
                }
                yield f"data: {json.dumps(payload)}\n\n"
                count += 1
                await asyncio.sleep(interval)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
        )

    return app


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Module 8 — FastAPI RPM Backend Server"
    )
    parser.add_argument("--model_dir",  default="output/models")
    parser.add_argument("--device",     default="cpu")
    parser.add_argument("--port",       type=int,   default=8000)
    parser.add_argument("--host",       default="127.0.0.1")
    parser.add_argument("--stream_csv", default=None,
                        help="CSV to stream from /stream endpoint")
    parser.add_argument("--stream_rate", type=float, default=1.0)
    parser.add_argument("--history",    type=int,   default=500)
    args = parser.parse_args()

    if not _FASTAPI_OK:
        print("Install: pip install fastapi uvicorn sse-starlette")
        sys.exit(1)

    app = create_app(
        model_dir     = args.model_dir,
        device        = args.device,
        history_size  = args.history,
        stream_csv    = args.stream_csv,
        stream_rate_hz = args.stream_rate,
    )

    print("\n" + "="*60)
    print("  MODULE 8 — RPM API SERVER")
    print(f"  URL  : http://{args.host}:{args.port}")
    print(f"  Docs : http://{args.host}:{args.port}/docs")
    print("="*60 + "\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

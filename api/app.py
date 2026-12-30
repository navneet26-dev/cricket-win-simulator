"""FastAPI service for chase win probability & what-if checks."""

from __future__ import annotations
import json
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.simulator import predict_win_prob, simulate_what_if

ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "win_prob_lgb.joblib"
PRIORS_PATH = ARTIFACT_DIR / "venue_priors.json"

app = FastAPI(title="Cricket Chase Win Probability API", version="0.1.0")

_model = None
_priors = {"__default__": 168.0}


def _load_artifacts():
    global _model, _priors
    if _model is None and MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
    if PRIORS_PATH.exists():
        _priors = json.loads(PRIORS_PATH.read_text(encoding="utf-8"))
    return _model, _priors


class MatchState(BaseModel):
    over: int = Field(..., ge=0, le=19)
    ball: int = Field(..., ge=0, le=6)
    target: int = Field(..., ge=50, le=320)
    runs_scored_so_far: int = Field(..., ge=0, le=320)
    wickets_fallen: int = Field(..., ge=0, le=10)
    venue: str = "__default__"


class SimulationRequest(MatchState):
    extra_balls: int = Field(12, ge=1, le=60)
    extra_runs: int = Field(18, ge=0, le=120)
    extra_wickets: int = Field(1, ge=0, le=9)
    n_rollouts: int = Field(1000, ge=100, le=5000)


@app.get("/health")
def health():
    model, _ = _load_artifacts()
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(state: MatchState):
    model, priors = _load_artifacts()
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact missing; run src/train.py first.")
    prob = predict_win_prob(model, state.model_dump(), priors)
    return {"win_probability": prob, "venue_par_used": priors.get(state.venue, priors["__default__"])}


@app.post("/simulate")
def simulate(req: SimulationRequest):
    model, priors = _load_artifacts()
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact missing; run src/train.py first.")
    state = req.model_dump()
    return simulate_what_if(
        model=model,
        state=state,
        venue_priors=priors,
        extra_balls=req.extra_balls,
        extra_runs=req.extra_runs,
        extra_wickets=req.extra_wickets,
        n_rollouts=req.n_rollouts,
    )

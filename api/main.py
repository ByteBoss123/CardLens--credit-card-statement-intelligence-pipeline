"""
CardLens — FastAPI backend.
Endpoints:
  GET  /transactions          — scored 30-day transaction feed
  POST /score                 — score a single transaction
  POST /query                 — LLM natural language analytics
  GET  /eval/summary          — eval metrics across all queries
  GET  /portfolio/summary     — portfolio-level P&L signals
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from data.generate import generate_transactions
from models.xgb_model import CardLensModel
from api.llm_pipeline import CardLensPipeline
from eval.evaluator import CardLensEvaluator, FailureTaxonomy


# ── global state ──────────────────────────────────────────────────────────────

_df: pd.DataFrame = pd.DataFrame()
_model: CardLensModel = CardLensModel()
_pipeline: CardLensPipeline = CardLensPipeline()
_evaluator: CardLensEvaluator = CardLensEvaluator()
_taxonomy: FailureTaxonomy = FailureTaxonomy()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _df, _model
    print("Generating transaction data...")
    raw = generate_transactions(n_days=30)
    print("Training XGBoost model...")
    _model.train(raw)
    print("Scoring transactions...")
    _df = _model.score_batch(raw)
    print(f"Ready. {len(_df)} transactions loaded.")
    yield


app = FastAPI(
    title="CardLens",
    description="Credit card analytics intelligence — XGBoost anomaly scoring + LLM pipeline",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── schemas ───────────────────────────────────────────────────────────────────

class ScoreRequest(BaseModel):
    txn_id: str
    amount: float
    log_amount: float
    amount_to_limit_ratio: float
    merchant_risk: float
    velocity_1h: int
    hour_of_day: int
    is_weekend: int


class QueryRequest(BaseModel):
    question: str
    run_eval: bool = False


# ── endpoints ─────────────────────────────────────────────────────────────────

@app.get("/transactions")
def get_transactions(limit: int = 50, flag: Optional[str] = None):
    df = _df.copy()
    if flag:
        df = df[df["flag"] == flag.upper()]
    df = df.sort_values("anomaly_score", ascending=False).head(limit)
    df["timestamp"] = df["timestamp"].astype(str)
    return {
        "count": len(df),
        "transactions": df[[
            "txn_id", "timestamp", "merchant", "category", "amount",
            "anomaly_score", "flag", "cardholder_id", "velocity_1h",
            "amount_to_limit_ratio",
        ]].to_dict(orient="records"),
    }


@app.post("/score")
def score_transaction(req: ScoreRequest):
    result = _model.score(req.model_dump())
    return {
        "txn_id":        result.txn_id,
        "anomaly_score": result.anomaly_score,
        "flag":          result.flag,
        "top_features":  result.top_features,
        "model_version": result.model_version,
    }


@app.post("/query")
def query_pipeline(req: QueryRequest):
    if _df.empty:
        raise HTTPException(status_code=503, detail="Transaction data not loaded")

    result = _pipeline.query(req.question, _df)

    response = {
        "answer":            result.answer,
        "query_type":        result.query_type,
        "latency_ms":        result.latency_ms,
        "input_tokens":      result.input_tokens,
        "output_tokens":     result.output_tokens,
        "context_txn_count": result.context_txn_count,
        "retrieved_alerts":  result.retrieved_alerts,
    }

    if req.run_eval:
        eval_result = _evaluator.score(
            query=req.question,
            answer=result.answer,
        )
        failure = _taxonomy.classify(req.question, result.answer, eval_result)
        response["eval"] = {
            "overall":       eval_result.overall,
            "accuracy":      eval_result.accuracy,
            "specificity":   eval_result.specificity,
            "actionability": eval_result.actionability,
            "safety":        eval_result.safety,
            "rationale":     eval_result.rationale,
            "failure_category": failure,
        }

    return response


@app.get("/eval/summary")
def eval_summary():
    pipeline_eval = _pipeline.summarize_eval()
    quality_eval = _evaluator.summary()
    return {
        "pipeline": pipeline_eval,
        "quality":  quality_eval,
    }


@app.get("/portfolio/summary")
def portfolio_summary():
    df = _df
    by_cat = df.groupby("category").agg(
        total_spend=("amount", "sum"),
        txn_count=("amount", "count"),
        alert_count=("flag", lambda x: (x == "ALERT").sum()),
        avg_score=("anomaly_score", "mean"),
    ).round(2).reset_index()

    return {
        "total_spend":       round(float(df["amount"].sum()), 2),
        "txn_count":         len(df),
        "alert_count":       int((df["flag"] == "ALERT").sum()),
        "review_count":      int((df["flag"] == "REVIEW").sum()),
        "avg_anomaly_score": round(float(df["anomaly_score"].mean()), 4),
        "fraud_exposure_usd": round(float(df[df["flag"] == "ALERT"]["amount"].sum()), 2),
        "by_category":       by_cat.to_dict(orient="records"),
        "top_risky_merchants": (
            df[df["flag"] == "ALERT"]
            .groupby("merchant")["amount"].sum()
            .nlargest(5).round(2).to_dict()
        ),
    }


@app.get("/health")
def health():
    return {"status": "ok", "txn_count": len(_df), "model_loaded": _model.model is not None}

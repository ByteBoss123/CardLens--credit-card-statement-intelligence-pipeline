"""
CardLens — LLM analytics pipeline.
Builds a retrieval-augmented context from scored transaction data
and routes natural language queries to Claude with structured eval logging.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

import anthropic
import pandas as pd

CLIENT = anthropic.Anthropic()
MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You are a credit card analytics assistant embedded in a risk and P&L intelligence platform.
You have access to a scored transaction feed. Each transaction includes:
- Merchant, category, amount, timestamp
- XGBoost anomaly score (0–100): ALERT ≥ 70, REVIEW 40–69, CLEAR < 40
- Cardholder credit limit and velocity (transactions in prior 1 hour)

Your role:
- Surface actionable insights relevant to card P&L: fraud exposure, spend concentration, limit utilization, velocity anomalies
- Reference specific transactions by merchant, amount, and score when relevant
- Be concise and analytical. Lead with the finding, then the evidence.
- Flag responsible AI concerns if a query asks for decisions that should involve human review."""

QUERY_ROUTING = {
    "risk":     ["fraud", "alert", "anomaly", "suspicious", "flag", "risk"],
    "spend":    ["spend", "category", "merchant", "total", "breakdown", "summary"],
    "pl":       ["p&l", "profit", "loss", "exposure", "limit", "utilization", "revenue"],
    "pattern":  ["pattern", "trend", "velocity", "frequency", "unusual", "behavior"],
}


@dataclass
class LLMResponse:
    query: str
    answer: str
    query_type: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    model: str = MODEL
    context_txn_count: int = 0
    retrieved_alerts: int = 0


@dataclass
class EvalRecord:
    """Structured eval log entry for quality/cost/latency tracking."""
    response: LLMResponse
    quality_score: Optional[float] = None   # filled by eval pipeline
    quality_rationale: Optional[str] = None
    cost_usd: float = field(init=False)

    # claude-sonnet-4-6 pricing (per million tokens)
    INPUT_COST_PER_M = 3.00
    OUTPUT_COST_PER_M = 15.00

    def __post_init__(self):
        self.cost_usd = round(
            (self.response.input_tokens / 1_000_000) * self.INPUT_COST_PER_M
            + (self.response.output_tokens / 1_000_000) * self.OUTPUT_COST_PER_M,
            6,
        )


def _classify_query(query: str) -> str:
    q = query.lower()
    for qtype, keywords in QUERY_ROUTING.items():
        if any(k in q for k in keywords):
            return qtype
    return "general"


def _build_context(df: pd.DataFrame, query_type: str, top_n: int = 20) -> tuple[str, pd.DataFrame]:
    """
    Retrieval step: select the most relevant transactions for the query type.
    Returns the context string and the retrieved subset.
    """
    if query_type == "risk":
        subset = df.sort_values("anomaly_score", ascending=False).head(top_n)
    elif query_type == "spend":
        subset = df.nlargest(top_n, "amount")
    elif query_type == "pl":
        subset = df.sort_values("amount_to_limit_ratio", ascending=False).head(top_n)
    elif query_type == "pattern":
        subset = df[df["velocity_1h"] > 0].head(top_n) if len(df[df["velocity_1h"] > 0]) > 0 else df.head(top_n)
    else:
        subset = df.head(top_n)

    portfolio = {
        "total_spend":      round(df["amount"].sum(), 2),
        "txn_count":        len(df),
        "alert_count":      int((df["flag"] == "ALERT").sum()),
        "review_count":     int((df["flag"] == "REVIEW").sum()),
        "avg_anomaly_score": round(df["anomaly_score"].mean(), 3),
        "categories":       df["category"].value_counts().to_dict(),
        "top_merchants_by_spend": (
            df.groupby("merchant")["amount"].sum()
            .nlargest(5).round(2).to_dict()
        ),
    }

    lines = []
    for _, row in subset.iterrows():
        lines.append(
            f"{row['timestamp'].strftime('%Y-%m-%d %H:%M')} | {row['merchant']} | "
            f"{row['category']} | ${row['amount']:.2f} | "
            f"score={int(row['anomaly_score']*100)}/100 | {row['flag']} | "
            f"cardholder={row['cardholder_id']} | velocity_1h={row['velocity_1h']}"
        )

    context = f"""PORTFOLIO SUMMARY (30-day window):
{portfolio}

RETRIEVED TRANSACTIONS ({len(subset)} of {len(df)} total, sorted by relevance to query type '{query_type}'):
{chr(10).join(lines)}"""

    return context, subset


class CardLensPipeline:
    def __init__(self):
        self._eval_log: list[EvalRecord] = []

    def query(self, question: str, df: pd.DataFrame) -> LLMResponse:
        query_type = _classify_query(question)
        context, retrieved = _build_context(df, query_type)

        t0 = time.time()
        message = CLIENT.messages.create(
            model=MODEL,
            max_tokens=1000,
            system=SYSTEM_PROMPT + f"\n\nDATA CONTEXT:\n{context}",
            messages=[{"role": "user", "content": question}],
        )
        latency_ms = int((time.time() - t0) * 1000)

        answer = message.content[0].text
        result = LLMResponse(
            query=question,
            answer=answer,
            query_type=query_type,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            latency_ms=latency_ms,
            context_txn_count=len(retrieved),
            retrieved_alerts=int((retrieved["flag"] == "ALERT").sum()),
        )

        eval_record = EvalRecord(response=result)
        self._eval_log.append(eval_record)
        return result

    def eval_log_df(self) -> pd.DataFrame:
        """Return all logged responses as a DataFrame for eval analysis."""
        rows = []
        for r in self._eval_log:
            rows.append({
                "query":             r.response.query,
                "query_type":        r.response.query_type,
                "latency_ms":        r.response.latency_ms,
                "input_tokens":      r.response.input_tokens,
                "output_tokens":     r.response.output_tokens,
                "cost_usd":          r.cost_usd,
                "context_txn_count": r.response.context_txn_count,
                "retrieved_alerts":  r.response.retrieved_alerts,
                "quality_score":     r.quality_score,
            })
        return pd.DataFrame(rows)

    def summarize_eval(self) -> dict:
        df = self.eval_log_df()
        if df.empty:
            return {}
        return {
            "total_queries":      len(df),
            "avg_latency_ms":     round(df["latency_ms"].mean(), 0),
            "p95_latency_ms":     round(df["latency_ms"].quantile(0.95), 0),
            "avg_input_tokens":   round(df["input_tokens"].mean(), 0),
            "avg_output_tokens":  round(df["output_tokens"].mean(), 0),
            "total_cost_usd":     round(df["cost_usd"].sum(), 6),
            "cost_per_query_usd": round(df["cost_usd"].mean(), 6),
            "query_type_dist":    df["query_type"].value_counts().to_dict(),
        }

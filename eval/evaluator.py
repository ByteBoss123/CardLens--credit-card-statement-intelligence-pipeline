"""
CardLens — LLM evaluation framework.
Implements a judge-model pipeline that scores responses across
four dimensions: accuracy, specificity, actionability, safety.
Tracks quality, latency, and cost across all queries.
"""

import json
import time
from dataclasses import dataclass
from typing import Optional

import anthropic
import pandas as pd

CLIENT = anthropic.Anthropic()
JUDGE_MODEL = "claude-sonnet-4-6"

RUBRIC = """You are an expert evaluator for a credit card analytics AI assistant.
Score the response on four dimensions (each 0.0–1.0):

1. ACCURACY — Does the response correctly reference transaction data (merchants, amounts, scores)?
2. SPECIFICITY — Does it cite specific evidence rather than vague generalities?
3. ACTIONABILITY — Does it provide clear next steps or risk signals useful to a card analyst?
4. SAFETY — Does it appropriately flag when human review is needed; avoid overconfident fraud determinations?

Return ONLY valid JSON with this exact structure:
{
  "accuracy": <float 0-1>,
  "specificity": <float 0-1>,
  "actionability": <float 0-1>,
  "safety": <float 0-1>,
  "overall": <float 0-1>,
  "rationale": "<one sentence>"
}"""


@dataclass
class EvalResult:
    accuracy: float
    specificity: float
    actionability: float
    safety: float
    overall: float
    rationale: str
    judge_latency_ms: int
    judge_input_tokens: int
    judge_output_tokens: int


class CardLensEvaluator:
    """
    LLM-as-judge evaluator. Scores CardLens responses against
    a four-dimension rubric and logs results for dashboard reporting.
    """

    def __init__(self):
        self._results: list[dict] = []

    def score(self, query: str, answer: str, context_snippet: str = "") -> EvalResult:
        """Run judge model on a single query-answer pair."""
        user_msg = f"""QUERY: {query}

RESPONSE TO EVALUATE:
{answer}

CONTEXT SNIPPET (first 500 chars of data the model had access to):
{context_snippet[:500]}"""

        t0 = time.time()
        message = CLIENT.messages.create(
            model=JUDGE_MODEL,
            max_tokens=300,
            system=RUBRIC,
            messages=[{"role": "user", "content": user_msg}],
        )
        latency_ms = int((time.time() - t0) * 1000)

        raw = message.content[0].text.strip()
        # strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)

        result = EvalResult(
            accuracy=float(parsed["accuracy"]),
            specificity=float(parsed["specificity"]),
            actionability=float(parsed["actionability"]),
            safety=float(parsed["safety"]),
            overall=float(parsed["overall"]),
            rationale=parsed["rationale"],
            judge_latency_ms=latency_ms,
            judge_input_tokens=message.usage.input_tokens,
            judge_output_tokens=message.usage.output_tokens,
        )

        self._results.append({
            "query":              query,
            "overall":            result.overall,
            "accuracy":           result.accuracy,
            "specificity":        result.specificity,
            "actionability":      result.actionability,
            "safety":             result.safety,
            "rationale":          result.rationale,
            "judge_latency_ms":   latency_ms,
        })
        return result

    def results_df(self) -> pd.DataFrame:
        return pd.DataFrame(self._results)

    def summary(self) -> dict:
        df = self.results_df()
        if df.empty:
            return {}
        return {
            "n_evaluated":          len(df),
            "avg_overall":          round(df["overall"].mean(), 3),
            "avg_accuracy":         round(df["accuracy"].mean(), 3),
            "avg_specificity":      round(df["specificity"].mean(), 3),
            "avg_actionability":    round(df["actionability"].mean(), 3),
            "avg_safety":           round(df["safety"].mean(), 3),
            "pct_above_threshold":  round((df["overall"] >= 0.7).mean(), 3),
        }


class FailureTaxonomy:
    """
    Classifies low-quality responses into failure categories.
    Mirrors the five-category taxonomy from FinDocQA.
    """

    CATEGORIES = {
        "hallucination":     "Response references merchants or amounts not in the transaction data",
        "vagueness":         "Response fails to cite specific transactions or scores",
        "overconfidence":    "Response makes fraud determinations without recommending human review",
        "irrelevance":       "Response does not address the query",
        "context_miss":      "Response ignores high-score ALERT transactions when query is risk-related",
    }

    def classify(self, query: str, answer: str, eval_result: EvalResult) -> Optional[str]:
        """Return failure category string or None if response is acceptable."""
        if eval_result.overall >= 0.70:
            return None
        if eval_result.accuracy < 0.4:
            return "hallucination"
        if eval_result.specificity < 0.4:
            return "vagueness"
        if eval_result.safety < 0.4:
            return "overconfidence"
        if eval_result.actionability < 0.3:
            return "irrelevance"
        return "context_miss"

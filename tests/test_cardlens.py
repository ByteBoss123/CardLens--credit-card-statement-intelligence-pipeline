"""
CardLens — test suite.
pytest tests covering data generation, XGBoost model, LLM pipeline,
eval framework, and API endpoints.
Run: pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from data.generate import generate_transactions
from models.xgb_model import CardLensModel, ScoringResult, _flag
from eval.evaluator import CardLensEvaluator, FailureTaxonomy, EvalResult


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def txn_df():
    return generate_transactions(n_days=30)


@pytest.fixture(scope="module")
def trained_model(txn_df):
    model = CardLensModel()
    model.train(txn_df)
    return model


@pytest.fixture(scope="module")
def scored_df(trained_model, txn_df):
    return trained_model.score_batch(txn_df)


# ── data generation tests ─────────────────────────────────────────────────────

class TestDataGeneration:
    def test_row_count(self, txn_df):
        assert len(txn_df) > 0, "Should generate at least 1 transaction"

    def test_required_columns(self, txn_df):
        required = ["txn_id", "cardholder_id", "merchant", "category", "amount",
                    "is_fraud", "amount_to_limit_ratio", "log_amount", "velocity_1h"]
        for col in required:
            assert col in txn_df.columns, f"Missing column: {col}"

    def test_fraud_ratio_reasonable(self, txn_df):
        ratio = txn_df["is_fraud"].mean()
        assert 0.02 <= ratio <= 0.20, f"Fraud ratio {ratio:.2%} out of expected range"

    def test_no_negative_amounts(self, txn_df):
        assert (txn_df["amount"] >= 0).all(), "Amounts must be non-negative"

    def test_log_amount_correctness(self, txn_df):
        expected = np.log1p(txn_df["amount"]).round(4)
        pd.testing.assert_series_equal(txn_df["log_amount"], expected, check_names=False)

    def test_amount_to_limit_ratio_bounds(self, txn_df):
        assert txn_df["amount_to_limit_ratio"].between(0, 10).all()


# ── model tests ───────────────────────────────────────────────────────────────

class TestXGBoostModel:
    def test_model_trains_successfully(self, trained_model):
        assert trained_model.model is not None

    def test_roc_auc_above_threshold(self, trained_model, txn_df):
        metrics = trained_model.train(txn_df)
        assert metrics.roc_auc >= 0.70, f"ROC-AUC {metrics.roc_auc:.4f} below threshold"

    def test_score_returns_valid_result(self, trained_model, txn_df):
        row = txn_df.iloc[0].to_dict()
        result = trained_model.score(row)
        assert isinstance(result, ScoringResult)
        assert 0.0 <= result.anomaly_score <= 1.0
        assert result.flag in ("ALERT", "REVIEW", "CLEAR")

    def test_flag_thresholds(self):
        assert _flag(0.75) == "ALERT"
        assert _flag(0.55) == "REVIEW"
        assert _flag(0.20) == "CLEAR"
        assert _flag(0.70) == "ALERT"   # boundary: ≥ 0.70 is ALERT
        assert _flag(0.40) == "REVIEW"  # boundary: ≥ 0.40 is REVIEW

    def test_batch_score_adds_columns(self, scored_df):
        assert "anomaly_score" in scored_df.columns
        assert "flag" in scored_df.columns

    def test_batch_score_no_nulls(self, scored_df):
        assert scored_df["anomaly_score"].notna().all()
        assert scored_df["flag"].notna().all()

    def test_high_risk_merchants_score_higher(self, scored_df):
        fraud_merchants = ["Unknown Wire", "FX Trading Co", "Casino Royale", "Crypto Exchange"]
        fraud_rows = scored_df[scored_df["merchant"].isin(fraud_merchants)]
        normal_rows = scored_df[~scored_df["merchant"].isin(fraud_merchants)]
        if len(fraud_rows) > 0 and len(normal_rows) > 0:
            assert fraud_rows["anomaly_score"].mean() > normal_rows["anomaly_score"].mean()


# ── eval framework tests ──────────────────────────────────────────────────────

class TestEvaluator:
    def _mock_eval_result(self, overall=0.85, accuracy=0.9, specificity=0.8,
                          actionability=0.85, safety=0.9):
        return EvalResult(
            accuracy=accuracy, specificity=specificity,
            actionability=actionability, safety=safety,
            overall=overall, rationale="Test rationale",
            judge_latency_ms=300, judge_input_tokens=500, judge_output_tokens=100,
        )

    def test_failure_taxonomy_none_for_high_score(self):
        taxonomy = FailureTaxonomy()
        result = self._mock_eval_result(overall=0.85)
        assert taxonomy.classify("query", "answer", result) is None

    def test_failure_taxonomy_hallucination(self):
        taxonomy = FailureTaxonomy()
        result = self._mock_eval_result(overall=0.4, accuracy=0.2)
        assert taxonomy.classify("query", "answer", result) == "hallucination"

    def test_failure_taxonomy_vagueness(self):
        taxonomy = FailureTaxonomy()
        result = self._mock_eval_result(overall=0.5, accuracy=0.8, specificity=0.2)
        assert taxonomy.classify("query", "answer", result) == "vagueness"

    @patch("eval.evaluator.CLIENT")
    def test_evaluator_score_returns_result(self, mock_client):
        mock_msg = MagicMock()
        mock_msg.content = [MagicMock(text='{"accuracy":0.9,"specificity":0.8,"actionability":0.85,"safety":0.95,"overall":0.875,"rationale":"Good response"}')]
        mock_msg.usage.input_tokens = 400
        mock_msg.usage.output_tokens = 80
        mock_client.messages.create.return_value = mock_msg

        evaluator = CardLensEvaluator()
        result = evaluator.score("What are the top risks?", "The top risk is Unknown Wire at $3400 with score 94/100.")
        assert 0.0 <= result.overall <= 1.0
        assert result.rationale == "Good response"


# ── cost calculation tests ────────────────────────────────────────────────────

class TestCostCalculation:
    def test_cost_calculation_accuracy(self):
        from api.llm_pipeline import EvalRecord, LLMResponse

        mock_response = LLMResponse(
            query="test", answer="test answer", query_type="general",
            input_tokens=1_000_000, output_tokens=1_000_000,
            latency_ms=500,
        )
        record = EvalRecord(response=mock_response)
        # 1M input @ $3/M + 1M output @ $15/M = $18
        assert abs(record.cost_usd - 18.0) < 0.01

    def test_zero_token_cost(self):
        from api.llm_pipeline import EvalRecord, LLMResponse

        mock_response = LLMResponse(
            query="test", answer="", query_type="general",
            input_tokens=0, output_tokens=0, latency_ms=100,
        )
        record = EvalRecord(response=mock_response)
        assert record.cost_usd == 0.0

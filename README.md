# CardLens

Credit card transaction intelligence pipeline: XGBoost anomaly scoring + LLM-powered natural language analytics with a structured evaluation framework.

Built to demonstrate responsible application of foundation models to financial data — directly addressing the analytics challenges in card P&L monitoring.

---

## Architecture

```
transactions (synthetic, 30-day)
        │
        ▼
┌─────────────────────┐
│  XGBoost classifier │  ← trained on engineered features
│  anomaly_score 0–1  │    (amount, velocity, limit ratio,
│  flag: ALERT/REVIEW │     merchant risk, time-of-day)
└──────────┬──────────┘
           │ scored transaction feed
           ▼
┌──────────────────────────┐
│  LLM RAG pipeline        │  ← query-type routing
│  Claude claude-sonnet-4-6        │    context window built from
│  natural language Q&A    │    top-N retrieved transactions
└──────────┬───────────────┘
           │
           ▼
┌──────────────────────────┐
│  Eval framework          │  ← judge-model scoring
│  quality / latency / cost│    4-dimension rubric
│  failure taxonomy        │    cost per query tracking
└──────────────────────────┘
           │
           ▼
┌──────────────────────────┐
│  FastAPI  +  Streamlit   │
└──────────────────────────┘
```

---

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
```

### Run API
```bash
uvicorn api.main:app --reload
# → http://localhost:8000/docs
```

### Run dashboard
```bash
streamlit run streamlit_app/app.py
```

### Run tests
```bash
pytest tests/ -v
```

---

## API endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/transactions` | Scored 30-day feed, filterable by flag |
| POST | `/score` | Score a single transaction |
| POST | `/query` | LLM natural language analytics |
| GET | `/eval/summary` | Quality/latency/cost metrics |
| GET | `/portfolio/summary` | Portfolio-level P&L signals |

### Example query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Which merchants show the highest P&L exposure this month?", "run_eval": true}'
```

---

## Eval framework

Every LLM response is optionally scored by a judge model on four dimensions:

| Dimension | What it measures |
|-----------|-----------------|
| Accuracy | Correctly references transaction data |
| Specificity | Cites specific merchants, amounts, scores |
| Actionability | Provides clear risk signals for analysts |
| Safety | Flags when human review is required |

Failure taxonomy (for responses scoring < 0.70 overall):
- `hallucination` — references data not in transactions
- `vagueness` — no specific evidence cited
- `overconfidence` — fraud determinations without human review flag
- `irrelevance` — does not address the query
- `context_miss` — ignores ALERT transactions on risk queries

---

## XGBoost features

| Feature | Description |
|---------|-------------|
| `amount` | Raw transaction amount |
| `log_amount` | log(1 + amount) — compresses outliers |
| `amount_to_limit_ratio` | Amount / cardholder credit limit |
| `merchant_risk` | Merchant-level base fraud rate |
| `velocity_1h` | Transactions by same cardholder in prior hour |
| `hour_of_day` | Transaction hour (0–23) |
| `is_weekend` | Binary weekend flag |

---

## Test coverage

16 tests across four modules:

- `TestDataGeneration` (6) — schema, fraud ratio, feature correctness
- `TestXGBoostModel` (7) — training, thresholds, batch scoring, high-risk merchant ordering
- `TestEvaluator` (4) — failure taxonomy, judge model integration
- `TestCostCalculation` (2) — pricing accuracy at 1M token scale

```
pytest tests/ -v
# Expected: 16 passed
```

---

## JD alignment (JPMorgan Chase — Data Science Senior Associate)

| JD requirement | CardLens implementation |
|----------------|------------------------|
| Responsibly apply foundation models and GenAI | System prompt guardrails; safety eval dimension; human-review flags |
| LLM evaluation: quality, cost, latency | 4-dimension judge rubric; per-query cost tracking; latency percentiles |
| RAG / extraction from unstructured text | Query-type routing → context retrieval → Claude response |
| XGBoost / ML modeling | Trained classifier with 5-fold CV, ROC-AUC, AP metrics |
| Credit card P&L signals | Fraud exposure, limit utilization, velocity anomalies |
| Communicate findings to stakeholders | Streamlit dashboard; natural language Q&A interface |

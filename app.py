"""
CardLens — Streamlit dashboard.
Run: streamlit run streamlit_app/app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import time
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from data.generate import generate_transactions
from models.xgb_model import CardLensModel
from api.llm_pipeline import CardLensPipeline
from eval.evaluator import CardLensEvaluator, FailureTaxonomy

st.set_page_config(page_title="CardLens", page_icon="💳", layout="wide")

@st.cache_resource
def load_pipeline():
    raw = generate_transactions(n_days=30)
    model = CardLensModel()
    model.train(raw)
    df = model.score_batch(raw)
    pipeline = CardLensPipeline()
    evaluator = CardLensEvaluator()
    taxonomy = FailureTaxonomy()
    return df, model, pipeline, evaluator, taxonomy

with st.spinner("Loading CardLens — training XGBoost model..."):
    df, model, pipeline, evaluator, taxonomy = load_pipeline()

# ── sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("CardLens")
st.sidebar.caption("Credit card analytics intelligence")
flag_filter = st.sidebar.selectbox("Filter by flag", ["All", "ALERT", "REVIEW", "CLEAR"])
run_eval = st.sidebar.toggle("Run LLM eval on queries", value=False)
st.sidebar.divider()
st.sidebar.markdown("**Stack**")
st.sidebar.markdown("XGBoost · FastAPI · Anthropic API · Streamlit")

# ── portfolio metrics ─────────────────────────────────────────────────────────
st.title("CardLens — Card Analytics Intelligence")
alerts = (df["flag"] == "ALERT").sum()
reviews = (df["flag"] == "REVIEW").sum()
fraud_exposure = df[df["flag"] == "ALERT"]["amount"].sum()
avg_score = df["anomaly_score"].mean()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total spend", f"${df['amount'].sum():,.0f}")
c2.metric("Transactions", len(df))
c3.metric("Alerts", alerts, delta=f"{alerts/len(df):.1%} of txns", delta_color="inverse")
c4.metric("Fraud exposure", f"${fraud_exposure:,.0f}")
c5.metric("Avg anomaly score", f"{avg_score*100:.0f}/100")

st.divider()

# ── transaction table ─────────────────────────────────────────────────────────
col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("Transaction feed")
    display_df = df if flag_filter == "All" else df[df["flag"] == flag_filter]
    display_df = display_df.sort_values("anomaly_score", ascending=False)

    def color_flag(val):
        colors = {"ALERT": "background-color:#FCEBEB;color:#A32D2D",
                  "REVIEW": "background-color:#FAEEDA;color:#854F0B",
                  "CLEAR": "background-color:#EAF3DE;color:#3B6D11"}
        return colors.get(val, "")

    show_cols = ["txn_id", "merchant", "category", "amount", "anomaly_score", "flag"]
    styled = (
        display_df[show_cols]
        .head(20)
        .style
        .applymap(color_flag, subset=["flag"])
        .format({"amount": "${:.2f}", "anomaly_score": "{:.3f}"})
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Spend by category")
    cat_df = df.groupby("category")["amount"].sum().reset_index().sort_values("amount", ascending=False)
    fig = px.bar(cat_df, x="amount", y="category", orientation="h",
                 color_discrete_sequence=["#378ADD"])
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=320,
                      xaxis_title="", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Flag distribution")
    flag_counts = df["flag"].value_counts()
    colors = {"ALERT": "#E24B4A", "REVIEW": "#EF9F27", "CLEAR": "#1D9E75"}
    fig2 = go.Figure(go.Pie(
        labels=flag_counts.index, values=flag_counts.values,
        marker_colors=[colors.get(l, "#888") for l in flag_counts.index],
        hole=0.4,
    ))
    fig2.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=200, showlegend=True)
    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ── LLM analytics panel ───────────────────────────────────────────────────────
st.subheader("Natural language analytics")

PRESETS = [
    "What are the highest-risk transactions this month?",
    "Summarize spend patterns by category",
    "Which merchants represent the most P&L exposure?",
    "Are there any velocity anomalies I should investigate?",
    "What is the overall fraud exposure and which cardholders are involved?",
]
selected = st.selectbox("Preset queries", ["— custom query —"] + PRESETS)
question = st.text_input("Question", value="" if selected == "— custom query —" else selected)

if st.button("Run pipeline ↗", type="primary") and question:
    with st.spinner("Running LLM pipeline..."):
        t0 = time.time()
        result = pipeline.query(question, df)

    st.markdown("**Answer**")
    st.info(result.answer)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latency", f"{result.latency_ms}ms")
    m2.metric("Input tokens", f"{result.input_tokens:,}")
    m3.metric("Output tokens", f"{result.output_tokens:,}")
    m4.metric("Query type", result.query_type)

    if run_eval:
        with st.spinner("Running eval judge..."):
            eval_result = evaluator.score(question, result.answer)
            failure = taxonomy.classify(question, result.answer, eval_result)

        st.markdown("**Eval scores**")
        e1, e2, e3, e4, e5 = st.columns(5)
        e1.metric("Overall", f"{eval_result.overall:.2f}")
        e2.metric("Accuracy", f"{eval_result.accuracy:.2f}")
        e3.metric("Specificity", f"{eval_result.specificity:.2f}")
        e4.metric("Actionability", f"{eval_result.actionability:.2f}")
        e5.metric("Safety", f"{eval_result.safety:.2f}")

        if failure:
            st.warning(f"Failure category: **{failure}** — {evaluator._results[-1]['rationale']}")
        else:
            st.success(f"Response passed quality threshold — {eval_result.rationale}")

st.divider()

# ── eval summary (if queries run) ─────────────────────────────────────────────
eval_summary = pipeline.summarize_eval()
if eval_summary:
    st.subheader("Pipeline eval summary")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Queries run", eval_summary.get("total_queries", 0))
    s2.metric("Avg latency", f"{eval_summary.get('avg_latency_ms', 0):.0f}ms")
    s3.metric("Total cost", f"${eval_summary.get('total_cost_usd', 0):.4f}")
    s4.metric("Avg output tokens", f"{eval_summary.get('avg_output_tokens', 0):.0f}")

    log_df = pipeline.eval_log_df()
    if not log_df.empty:
        fig3 = px.scatter(log_df, x="latency_ms", y="output_tokens",
                          color="query_type", title="Latency vs output tokens by query type",
                          color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig3, use_container_width=True)

"""CEO dashboard and question agent for a marriage matchmaking company (MIS PBL#2).

Run:  streamlit run app.py
"""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from agent import PRICES, CEOAgent
from data_layer import (ACTUAL, MIN_N, SIMULATED, apply_filters, find_dataset,
                        load_marriage, rate_table, simulated_acquisition)

st.set_page_config(page_title="Matchmaking CEO Agent", layout="wide")

EXAMPLES = [
    "How can we improve our matching success rate?",
    "Which members should we target to get more successful marriages?",
    "Which marketing channel gives the cheapest successful matches?",
    "What is our customers' satisfaction after one year?",
]


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_marriage(find_dataset("data"))


def get_secret(name: str) -> str:
    try:
        return st.secrets.get(name, "") or os.environ.get(name, "")
    except Exception:  # no secrets.toml
        return os.environ.get(name, "")


def make_client(key: str):
    if not key:
        return None
    from openai import OpenAI
    base_url = get_secret("OPENAI_BASE_URL") or None
    return OpenAI(api_key=key, base_url=base_url)


# ---------------------------------------------------------------- data
try:
    data = get_data()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()
TOTAL = len(data)

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Filters")
filters = {
    "AgeBandF": st.sidebar.multiselect("Wife's age group",
                                       list(data["AgeBandF"].cat.categories)),
    "AgeBandM": st.sidebar.multiselect("Husband's age group",
                                       list(data["AgeBandM"].cat.categories)),
    "EduF": st.sidebar.multiselect("Wife's education", sorted(data["EduF"].unique())),
    "Religion": st.sidebar.multiselect("Religion match", sorted(data["Religion"].unique())),
}
df = apply_filters(data, filters)
st.sidebar.caption(f"{len(df):,} of {TOTAL:,} couples selected")

st.sidebar.header("AI model")
key = get_secret("OPENAI_API_KEY")
if not key:
    key = st.sidebar.text_input("API key (not saved)", type="password")
models = list(PRICES)
default_model = get_secret("OPENAI_MODEL") or "gpt-4o-mini"
if default_model not in models:
    models.insert(0, default_model)
model = st.sidebar.selectbox("Model", models, index=models.index(default_model))
if not key:
    st.sidebar.info("No key: answers use fixed rules instead of the AI model.")
spent = st.session_state.setdefault("spent", 0.0)
st.sidebar.caption(f"Estimated AI cost this session: ${spent:.4f}")

# ---------------------------------------------------------------- header
st.title("Matchmaking CEO Dashboard and Agent")
st.caption(f"Data: Marriage_Data.xlsx, {TOTAL:,} married couples, label {ACTUAL}. "
           "Its Notes sheet says the data is synthetic, for class use. "
           f"The acquisition-channel table is {SIMULATED}.")

# ---------------------------------------------------------------- 1. dashboard
st.header("1. Dashboard")
if len(df) == 0:
    st.warning("No couples match these filters. Clear a filter in the sidebar.")
    st.stop()
if len(df) < MIN_N:
    st.warning(f"Only {len(df)} couples match these filters, too few to trust.")

ok = df[df["Success"] == 1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Couples", f"{len(df):,}")
c2.metric("Success rate", f"{df['Success'].mean() * 100:.1f}%")
c3.metric("Avg months dated (successful)",
          f"{ok['DateMth'].mean():.1f}" if len(ok) else "n/a")
c4.metric("Avg wife age (successful)",
          f"{ok['AgeF'].mean():.1f}" if len(ok) else "n/a")

left, right = st.columns(2)
with left:
    st.subheader("Success rate by wife's age")
    t = rate_table(df, "AgeBandF")
    st.bar_chart(t.set_index("AgeBandF")["SuccessRate%"])
    st.caption("Matching decision: which age groups to pair and support.")
with right:
    st.subheader("Success rate by months dated")
    t = rate_table(df, "DatingBand")
    st.bar_chart(t.set_index("DatingBand")["SuccessRate%"])
    st.caption("Matching decision: how long to encourage couples to date.")

left, right = st.columns(2)
with left:
    st.subheader("Wife's education and religion match")
    edu = rate_table(df, "EduF").rename(columns={"EduF": "Group"})
    rel = rate_table(df, "Religion").rename(columns={"Religion": "Group"})
    rel["Group"] = "Religion: " + rel["Group"].astype(str)
    st.dataframe(pd.concat([edu, rel], ignore_index=True), hide_index=True,
                 width="stretch")
with right:
    st.subheader("Acquisition channels (SIMULATED)")
    st.dataframe(simulated_acquisition()[["Channel", "MonthlyCostKRW", "NewMembers",
                                          "DataType"]],
                 hide_index=True, width="stretch")
    st.caption("Made-up sample: the course data has no channel or cost fields.")

# ---------------------------------------------------------------- 2. agent
st.header("2. Ask the agent")
st.write("Type a question, or pick an example. The agent picks one of its fixed "
         "analyses, runs it on the data above (filters included) and explains it.")
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex, width="stretch"):
        st.session_state["question"] = ex
question = st.text_input("Your question", key="question")

if st.button("Analyze", type="primary") and question.strip():
    agent = CEOAgent(make_client(key), model)
    cache = st.session_state.setdefault("answers", {})
    cache_key = (question.strip().lower(), model, bool(key),
                 tuple(sorted((k, tuple(v)) for k, v in filters.items())))
    if cache_key not in cache:
        with st.spinner("Analyzing..."):
            cache[cache_key] = agent.ask(question.strip(), df, TOTAL)
        ans = cache[cache_key]
        st.session_state["spent"] += ans.usage.cost(model)
    st.session_state["last"] = cache[cache_key]

ans = st.session_state.get("last")
if ans:
    r = ans.result
    st.subheader(r.title)
    if "SIMULATED" in r.data_type:
        st.warning(f"Data used: {r.data_type}")
    else:
        st.info(f"Data used: {r.data_type}")
    if not r.can_answer:
        st.error("The data cannot support an answer to this question.")
    st.markdown(ans.text)
    if not r.table.empty:
        if r.chart_x and r.chart_y:
            st.bar_chart(r.table.set_index(r.chart_x)[r.chart_y])
        st.dataframe(r.table, hide_index=True, width="stretch")
    with st.expander("Warnings and limits"):
        for w in r.warnings:
            st.write("- " + w)
    st.caption(f"Analysis chosen by {ans.routed_by}: {ans.route}. "
               + (f"AI tokens: {ans.usage.input_tokens} in, {ans.usage.output_tokens} "
                  f"out, about ${ans.usage.cost(model):.5f}."
                  if ans.used_model else "No AI call made."))

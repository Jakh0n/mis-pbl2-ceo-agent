# Matchmaking CEO Dashboard and Agent (MIS PBL#2)

A small Streamlit app for the CEO of a marriage matchmaking company.

1. **Dashboard** (no AI cost): 4 metrics, 2 success-rate charts, an education and
   religion table and a SIMULATED acquisition-channel table, with 4 sidebar filters
   (wife's age group, husband's age group, wife's education, religion match).
2. **Agent**: the CEO types a question. The agent picks one of its fixed analyses
   (keyword rules first, one tiny AI call only if no rule fits), runs it in pandas on
   the data, then one small AI call explains the result table in plain English with a
   recommendation and a caution. It never writes SQL and never sees raw rows.
3. **Honesty rules**: every answer is labeled ACTUAL or SIMULATED; groups under 30
   couples are flagged; questions the data cannot answer (for example satisfaction or
   revenue) get a clear "the data cannot support this" message.
4. **No key?** The app still works: answers are written by fixed rules instead.

## Data

| Source | Type | Used for |
|---|---|---|
| `data/Marriage_Data.xlsx`, sheet Data (4,051 couples) | ACTUAL course dataset (its Notes sheet says it is synthetic, for class) | All metrics, charts and success rates |
| `simulated_acquisition()` in `data_layer.py` (5 channels) | SIMULATED, made up | Acquisition-channel example only, because PBL#1's channel and cost fields were never collected |

Cleaning: only the Data sheet is read; an empty Religion cell means "None" (no
religion), as the codebook says; ages, months dated and income are grouped into bands.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit page: filters, dashboard, question box, answer |
| `agent.py` | Question routing, the AI explanation call, rule-based fallback, cost estimate |
| `data_layer.py` | Loads the data, bands, filters, the fixed analyses, the simulated table |
| `context.md` | Short notes on HW#1, HW#2 and PBL#1 (for the report) |
| `tests/test_pipeline.py` | Tests with the real file, a fake table and a fake AI client |

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/test_pipeline.py    # should end with: All tests passed
streamlit run app.py             # opens http://localhost:8501
```

To use the AI model, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`
and paste your course API key there (or type it in the sidebar; it is not saved).
If the course key uses a different server address, add `OPENAI_BASE_URL = "..."` too.
Never put the key in code, in the report, in a screenshot or in a repository.

## Questions to try

- How can we improve our matching success rate? (matching)
- Which members should we target to get more successful marriages? (targeting)
- Which marketing channel gives the cheapest successful matches? (SIMULATED)
- What is our customers' satisfaction after one year? (data cannot answer)

## Cost

One small AI call per question (two if no keyword rule fits), each under about
1,000 tokens. With gpt-4o-mini that is well under a tenth of a cent per question. The
sidebar shows the running estimate, and asking the same question again is free.

## Deploy (optional)

Push this folder to a **private** GitHub repo (`secrets.toml` is in `.gitignore`), create
an app on Streamlit Community Cloud with `app.py` as the main file, and paste the key into
the app's Settings > Secrets.

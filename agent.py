"""The CEO question agent: route -> run a predefined analysis -> explain.

1. ROUTE: keyword rules pick one predefined analysis. Only if no rule fits and an
   API key is set, one tiny model call picks from the list in data_layer.ANALYSES.
2. RUN: the analysis runs in pandas on the actual dataset (or the clearly labeled
   simulated table). The model never writes SQL and never sees raw rows.
3. EXPLAIN: one small model call turns the result table (at most 12 rows) into a
   short plain-English answer. With no API key, a rule-based answer is shown.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pandas as pd

from data_layer import ANALYSES, AnalysisResult, run_analysis

# USD per 1M tokens (input, output). Check your provider's current price list.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
}

# Order matters: the first rule that matches wins. Each word must start a word
# in the question (so "age" does not match "average").
RULES: list[tuple[str, list[str]]] = [
    ("unsupported", ["satisf", "divorce", "churn", "retention", "revenue", "profit",
                     "price", "fee", "fees", "location", "city", "region", "app usage",
                     "review", "happiness", "children", "kids"]),
    ("channels", ["channel", "acquisition", "marketing", "advertis", "ads", "budget",
                  "campaign", "instagram", "referral", "cost per"]),
    ("targets", ["target", "recruit", "acquire", "attract", "which members",
                 "what members", "segment", "who should we", "sign up"]),
    ("by:DatingBand", ["dating", "courtship", "dated", "how long", "months"]),
    ("by:Religion", ["religion", "religious", "faith"]),
    ("by:EduF", ["education", "degree", "bachelor", "graduate", "school"]),
    ("by:IncomeMBand", ["income", "salary", "earn", "rich"]),
    ("by:JobF", ["job", "occupation", "career", "profession"]),
    ("by:AgeGapBand", ["age gap", "age difference", "older than", "younger than"]),
    ("by:AgeBandF", ["age", "ages", "aged", "old", "older", "young", "younger"]),
    ("drivers", ["improve", "match", "success", "factor", "driver", "predict",
                 "compatib", "best couple", "what makes"]),
]
_PATTERNS = [(k, re.compile("|".join(r"\b" + re.escape(w) + (r"\b" if len(w) <= 4 else "")
                                      for w in ws)))
             for k, ws in RULES]

ROUTE_PROMPT = """You route a CEO's question to ONE predefined analysis of a
matchmaking dataset. Reply with JSON only: {"analysis": "<key>"}.
Use "unsupported" if the question needs data not listed. Keys:
"""

EXPLAIN_PROMPT = """You are a business analyst writing to the CEO of a marriage
matchmaking company. Use ONLY the numbers in the JSON you are given; never invent
numbers. Mention whether the data is ACTUAL or SIMULATED. Plain English, under
150 words, in exactly three short parts with these bold labels:
**Answer:** (1-2 sentences with the key numbers)
**Recommendation:** (one concrete business action)
**Caution:** (the most important warning from the list)
If can_answer is false, say plainly that the data cannot support an answer and what
data would be needed."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, resp) -> None:
        u = getattr(resp, "usage", None)
        if u:
            self.input_tokens += getattr(u, "prompt_tokens", 0) or 0
            self.output_tokens += getattr(u, "completion_tokens", 0) or 0

    def cost(self, model: str) -> float:
        pin, pout = PRICES.get(model, PRICES["gpt-4o-mini"])
        return (self.input_tokens * pin + self.output_tokens * pout) / 1_000_000


@dataclass
class AgentAnswer:
    question: str
    route: str
    routed_by: str
    result: AnalysisResult
    text: str
    used_model: bool
    usage: Usage = field(default_factory=Usage)


def route_by_rules(question: str) -> str | None:
    q = question.lower()
    for key, pattern in _PATTERNS:
        if pattern.search(q):
            return key
    return None


def table_for_prompt(table: pd.DataFrame, max_rows: int = 12) -> list[dict]:
    return json.loads(table.head(max_rows).to_json(orient="records", force_ascii=False))


def rule_based_text(r: AnalysisResult) -> str:
    caution = r.warnings[0] if r.warnings else "Check the sample size."
    return (f"**Answer:** {r.headline}\n\n**Recommendation:** {r.recommendation}\n\n"
            f"**Caution:** {caution}\n\n_Data: {r.data_type}. Written by fixed rules, "
            f"no AI model used._")


class CEOAgent:
    def __init__(self, client=None, model: str = "gpt-4o-mini"):
        self.client = client  # an openai.OpenAI() client, or None for rules only
        self.model = model

    def _chat(self, usage: Usage, system: str, user: str, json_mode=False,
              max_tokens=300) -> str:
        kwargs = dict(model=self.model, temperature=0, max_tokens=max_tokens,
                      messages=[{"role": "system", "content": system},
                                {"role": "user", "content": user}])
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self.client.chat.completions.create(**kwargs)
        usage.add(resp)
        return resp.choices[0].message.content or ""

    def route(self, question: str, usage: Usage) -> tuple[str, str]:
        key = route_by_rules(question)
        if key:
            return key, "keyword rules"
        if self.client is None:
            return "drivers", "default (no rule matched, no API key)"
        menu = "\n".join(f'"{k}": {v}' for k, v in ANALYSES.items())
        raw = self._chat(usage, ROUTE_PROMPT + menu, question, json_mode=True,
                         max_tokens=30)
        try:
            key = json.loads(raw).get("analysis", "")
        except json.JSONDecodeError:
            key = ""
        if key not in ANALYSES:
            m = re.search(r'"(by:\w+|drivers|targets|channels|unsupported)"', raw)
            key = m.group(1) if m else "unsupported"
        return key, "AI model"

    def ask(self, question: str, df: pd.DataFrame, total: int) -> AgentAnswer:
        usage = Usage()
        key, routed_by = self.route(question, usage)
        result = run_analysis(key, df, total, question)
        if self.client is None:
            return AgentAnswer(question, key, routed_by, result,
                               rule_based_text(result), False, usage)
        payload = {
            "question": question, "analysis": result.title,
            "data_type": result.data_type, "can_answer": result.can_answer,
            "result_table": table_for_prompt(result.table),
            "headline": result.headline,
            "suggested_action": result.recommendation,
            "warnings": result.warnings,
        }
        try:
            text = self._chat(usage, EXPLAIN_PROMPT,
                              json.dumps(payload, ensure_ascii=False), max_tokens=350)
            used = True
        except Exception as exc:  # network or key problem: fall back to rules
            text = rule_based_text(result) + f"\n\n_(AI call failed: {type(exc).__name__})_"
            used = False
        return AgentAnswer(question, key, routed_by, result, text, used, usage)

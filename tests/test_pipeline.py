"""Tests. Run:  python tests/test_pipeline.py   (or python -m pytest tests)
Uses the real data/Marriage_Data.xlsx when present, plus a tiny fake table,
and a fake AI client so no key or money is needed."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import CEOAgent, route_by_rules  # noqa: E402
from data_layer import (SIMULATED, apply_filters, find_dataset,  # noqa: E402
                        load_marriage, prepare, run_analysis)


def fake_df(n=200):
    rows = []
    for i in range(n):
        young = i % 2 == 0
        rows.append({"AgeM": 33 if young else 42, "AgeF": 30 if young else 39,
                     "IncomeM": 50_000_000 + i * 1000, "IncomeF": 40_000_000 + i * 500,
                     "EduM": "Graduate", "EduF": "Bachelor's" if young else "High School",
                     "JobM": "Doctor", "JobF": "Teacher", "HeightM": 175, "HeightF": 162,
                     "Religion": None if i % 3 == 0 else "Same",
                     "DateMth": 15 if young else 5, "Success": 1 if young else 0})
    return prepare(pd.DataFrame(rows))


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        content = ('{"analysis": "targets"}' if kw.get("response_format")
                   else "**Answer:** ok\n\n**Recommendation:** ok\n\n**Caution:** ok")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50))


def test_fake_table_analyses():
    df = fake_df()
    assert (df["Religion"] == "None").sum() > 0
    for key in ["drivers", "targets", "channels", "by:AgeBandF", "by:DatingBand",
                "by:EduF", "by:Religion", "unsupported"]:
        r = run_analysis(key, df, len(df))
        assert r.headline and r.recommendation and r.warnings, key
    assert not run_analysis("unsupported", df, len(df)).can_answer
    assert SIMULATED in run_analysis("channels", df, len(df)).data_type


def test_filters_and_small_sample():
    df = fake_df()
    small = apply_filters(df, {"AgeBandF": ["Wife ≤32"], "EduF": ["Bachelor's"]})
    assert len(small) == 100
    tiny = df.head(10)
    r = run_analysis("by:AgeBandF", tiny, len(df))
    assert not r.can_answer
    assert any("too few" in w for w in r.warnings)


def test_routing():
    assert route_by_rules("How can we improve our matching success rate?") == "drivers"
    assert route_by_rules("Which members should we target?") == "targets"
    assert route_by_rules("Which marketing channel is cheapest?") == "channels"
    assert route_by_rules("What is customer satisfaction after a year?") == "unsupported"
    assert route_by_rules("What is the average income?") == "by:IncomeMBand"
    assert route_by_rules("hello") is None


def test_agent_with_and_without_model():
    df = fake_df()
    a = CEOAgent(None).ask("Which members should we target?", df, len(df))
    assert not a.used_model and "Answer" in a.text
    client = FakeClient()
    b = CEOAgent(client).ask("Tell me something useful", df, len(df))
    assert b.route == "targets" and b.routed_by == "AI model" and b.used_model
    assert client.calls == 2 and b.usage.cost("gpt-4o-mini") > 0


def test_real_dataset():
    try:
        path = find_dataset(ROOT / "data")
    except FileNotFoundError:
        print("  (real dataset not found, skipped)")
        return
    df = load_marriage(path)
    assert len(df) == 4051
    assert set(df["Religion"]) == {"None", "Mixed", "Same"}
    assert abs(df["Success"].mean() - 0.503) < 0.01
    drivers = run_analysis("drivers", df, len(df))
    assert drivers.table.iloc[0]["Gap (points)"] >= 50
    targets = run_analysis("targets", df, len(df))
    assert (targets.table["Couples"] >= 30).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("All tests passed")

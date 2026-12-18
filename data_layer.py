"""Data layer for the PBL#2 matchmaking dashboard and agent.

Loads the course dataset (Marriage_Data.xlsx, sheet "Data"), adds readable
bands, and builds a small SIMULATED acquisition-channel table for the PBL#1
fields that the dataset does not contain. Every analysis the agent can run is
a predefined function here, so the model never writes SQL and never sees the
raw rows: it only explains the small result tables these functions return.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

MIN_N = 30  # groups smaller than this are flagged as too small to trust

ACTUAL = "ACTUAL (course dataset)"
SIMULATED = "SIMULATED (made-up sample, not real data)"


# ---------------------------------------------------------------- loading
def find_dataset(data_dir: str | Path = "data") -> Path:
    data_dir = Path(data_dir)
    for pattern in ("Marriage_Data*.xlsx", "*.xlsx", "*.csv"):
        hits = sorted(data_dir.glob(pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"No dataset found in {data_dir}/. Put Marriage_Data.xlsx there.")


def load_marriage(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    else:
        xls = pd.ExcelFile(path)
        sheet = "Data" if "Data" in xls.sheet_names else xls.sheet_names[0]
        # keep_default_na=False so the text "None" (no religion) stays a value
        df = pd.read_excel(xls, sheet_name=sheet, keep_default_na=False,
                           na_values=[""])
    return prepare(df)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw table and add the bands used by the dashboard."""
    df = df.copy()
    required = ["AgeM", "AgeF", "DateMth", "Success"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    df = df.dropna(subset=required)
    df["Success"] = df["Success"].astype(int)
    if "Religion" in df.columns:
        # The codebook says an empty cell means "None" (no religion).
        df["Religion"] = df["Religion"].fillna("None").astype(str)

    df["AgeBandF"] = pd.cut(df["AgeF"], [0, 32, 36, 200],
                            labels=["Wife ≤32", "Wife 33–36", "Wife 37+"])
    df["AgeBandM"] = pd.cut(df["AgeM"], [0, 35, 39, 200],
                            labels=["Husband ≤35", "Husband 36–39", "Husband 40+"])
    df["DatingBand"] = pd.cut(df["DateMth"], [0, 6, 12, 18, 1000], right=False,
                              labels=["<6 months", "6–11 months",
                                      "12–17 months", "18+ months"])
    df["AgeGap"] = df["AgeM"] - df["AgeF"]
    df["AgeGapBand"] = pd.cut(df["AgeGap"], [-100, -1, 2, 5, 100],
                              labels=["Wife older", "0–2 years", "3–5 years",
                                      "6+ years"])
    for col, who in (("IncomeM", "Husband"), ("IncomeF", "Wife")):
        if col in df.columns and df[col].notna().sum() >= 4:
            df[col + "Band"] = pd.qcut(
                df[col], 4, labels=[f"{who} income Q1 (lowest)",
                                    f"{who} income Q2", f"{who} income Q3",
                                    f"{who} income Q4 (highest)"])
    return df


def simulated_acquisition() -> pd.DataFrame:
    """PBL#1 acquisition fields were never collected, so this is a small,
    clearly labeled made-up table. Shares are the part of each channel's
    sign-ups that falls in each wife age band."""
    rows = [
        # channel, monthly cost (KRW), new members, share ≤32, 33–36, 37+
        ("Instagram ads", 9_000_000, 300, 0.45, 0.35, 0.20),
        ("Friend referral", 3_000_000, 120, 0.30, 0.45, 0.25),
        ("Campus & career events", 5_000_000, 150, 0.60, 0.30, 0.10),
        ("Search ads", 7_000_000, 200, 0.20, 0.40, 0.40),
        ("Wedding-fair booths", 6_000_000, 110, 0.10, 0.40, 0.50),
    ]
    sim = pd.DataFrame(rows, columns=["Channel", "MonthlyCostKRW", "NewMembers",
                                      "Share ≤32", "Share 33–36", "Share 37+"])
    sim["DataType"] = SIMULATED
    return sim


# ---------------------------------------------------------------- helpers
def apply_filters(df: pd.DataFrame, filters: dict[str, list]) -> pd.DataFrame:
    out = df
    for col, values in (filters or {}).items():
        if values and col in out.columns:
            out = out[out[col].astype(str).isin([str(v) for v in values])]
    return out


def rate_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = (df.groupby(by, observed=True)["Success"]
           .agg(["mean", "count"]).reset_index())
    g.columns = [by, "SuccessRate%", "Couples"]
    g["SuccessRate%"] = (g["SuccessRate%"] * 100).round(1)
    g["Note"] = g["Couples"].map(
        lambda n: "" if n >= MIN_N else f"small group (n<{MIN_N})")
    return g


@dataclass
class AnalysisResult:
    key: str
    title: str
    data_type: str
    table: pd.DataFrame
    chart_x: str | None
    chart_y: str | None
    headline: str
    recommendation: str
    warnings: list[str] = field(default_factory=list)
    can_answer: bool = True


BASE_WARNINGS = [
    "The Notes sheet says this dataset is synthetic (made for class), so very clean "
    "patterns such as 100% or 0% rates should not be expected in real life.",
    "These are correlations between couple traits and success, not proof of cause.",
]


def _sample_warnings(df: pd.DataFrame, total: int, base: list[str]) -> list[str]:
    warnings = list(base)
    if len(df) < total:
        warnings.append(f"Filters are on: this uses {len(df):,} of {total:,} couples.")
    if len(df) < MIN_N:
        warnings.append(f"Only {len(df)} couples match the filters, too few to trust.")
    return warnings


# ---------------------------------------------------------------- analyses
FACTORS = {
    "AgeBandF": "Wife's age", "AgeBandM": "Husband's age",
    "DatingBand": "Months dated before marriage", "EduF": "Wife's education",
    "EduM": "Husband's education", "Religion": "Religion match",
    "JobF": "Wife's job", "JobM": "Husband's job",
    "IncomeFBand": "Wife's income", "IncomeMBand": "Husband's income",
    "AgeGapBand": "Age gap",
}


def success_by(df: pd.DataFrame, factor: str, total: int) -> AnalysisResult:
    label = FACTORS.get(factor, factor)
    title = f"Success rate by {label.lower()}"
    t = rate_table(df, factor).sort_values("SuccessRate%", ascending=False)
    big = t[t["Couples"] >= MIN_N]
    warnings = _sample_warnings(df, total, BASE_WARNINGS)
    if len(big) < 2:
        return AnalysisResult("success_by", title, ACTUAL, t, factor, "SuccessRate%",
                              "Not enough couples in each group to compare.",
                              "Remove some filters and try again.", warnings, False)
    best, worst = big.iloc[0], big.iloc[-1]
    if (t["Couples"] < MIN_N).any():
        warnings.append("Some groups have fewer than 30 couples; they are marked.")
    head = (f"{best[factor]} has the highest success rate ({best['SuccessRate%']}%, "
            f"{best['Couples']:,} couples); {worst[factor]} has the lowest "
            f"({worst['SuccessRate%']}%, {worst['Couples']:,} couples).")
    rec = (f"Give more weight to '{best[factor]}' when suggesting matches, and give "
           f"'{worst[factor]}' profiles extra support, such as a longer "
           f"getting-to-know stage.")
    return AnalysisResult("success_by", title, ACTUAL, t, factor, "SuccessRate%",
                          head, rec, warnings)


def matching_drivers(df: pd.DataFrame, total: int) -> AnalysisResult:
    title = "What separates successful matches"
    rows = []
    for col, label in FACTORS.items():
        if col not in df.columns:
            continue
        t = rate_table(df, col)
        t = t[t["Couples"] >= MIN_N].sort_values("SuccessRate%", ascending=False)
        if len(t) < 2:
            continue
        rows.append({"Factor": label,
                     "Best group": str(t.iloc[0][col]),
                     "Best rate%": t.iloc[0]["SuccessRate%"],
                     "Worst group": str(t.iloc[-1][col]),
                     "Worst rate%": t.iloc[-1]["SuccessRate%"],
                     "Gap (points)": round(t.iloc[0]["SuccessRate%"]
                                           - t.iloc[-1]["SuccessRate%"], 1)})
    warnings = _sample_warnings(df, total, BASE_WARNINGS)
    if len(rows) < 2:
        return AnalysisResult("drivers", title, ACTUAL, pd.DataFrame(rows), None, None,
                              "Not enough couples to compare.",
                              "Remove some filters and try again.", warnings, False)
    table = pd.DataFrame(rows).sort_values("Gap (points)", ascending=False)
    warnings.append("Traits overlap: older couples in this data also dated for fewer "
                    "months, so the gaps are not independent effects and should not "
                    "be added together.")
    top = table.head(3)
    head = ("The biggest differences in success come from "
            + ", ".join(f"{r['Factor'].lower()} ({r['Best group']} {r['Best rate%']}% "
                        f"vs {r['Worst group']} {r['Worst rate%']}%)"
                        for _, r in top.iterrows()) + ".")
    weak = table[table["Gap (points)"] < 5]["Factor"].tolist()
    if weak:
        head += " Almost no difference: " + ", ".join(w.lower() for w in weak) + "."
    rec = (f"Put {top.iloc[0]['Factor'].lower()} first in the matching rules "
           f"(favour '{top.iloc[0]['Best group']}'), then "
           f"{top.iloc[1]['Factor'].lower()} (favour '{top.iloc[1]['Best group']}').")
    return AnalysisResult("drivers", title, ACTUAL, table, "Factor", "Gap (points)",
                          head, rec, warnings)


def target_segments(df: pd.DataFrame, total: int) -> AnalysisResult:
    title = "Member segments to target (wife's age × wife's education)"
    t = (df.groupby(["AgeBandF", "EduF"], observed=True)["Success"]
           .agg(["mean", "count"]).reset_index())
    t.columns = ["Wife age", "Wife education", "SuccessRate%", "Couples"]
    t["SuccessRate%"] = (t["SuccessRate%"] * 100).round(1)
    t = t[t["Couples"] >= MIN_N].sort_values(["SuccessRate%", "Couples"],
                                             ascending=False)
    t.insert(0, "Segment",
             t["Wife age"].astype(str) + ", " + t["Wife education"].astype(str))
    t = t.drop(columns=["Wife age", "Wife education"]).reset_index(drop=True)
    warnings = _sample_warnings(df, total, BASE_WARNINGS)
    warnings.append("Segments with fewer than 30 couples are left out.")
    if t.empty:
        return AnalysisResult("targets", title, ACTUAL, t, None, None,
                              "No segment is large enough.", "Remove some filters.",
                              warnings, False)
    top, low = t.head(3), t.tail(2)
    head = ("Highest-success segments: "
            + "; ".join(f"{r['Segment']} ({r['SuccessRate%']}%, n={r['Couples']})"
                        for _, r in top.iterrows())
            + ". Lowest: "
            + "; ".join(f"{r['Segment']} ({r['SuccessRate%']}%, n={r['Couples']})"
                        for _, r in low.iterrows()) + ".")
    rec = (f"Spend recruiting effort on {top.iloc[0]['Segment']} members first. "
           f"For low-success segments, offer coaching or a longer dating period "
           f"rather than more advertising.")
    return AnalysisResult("targets", title, ACTUAL, t.head(12), "Segment",
                          "SuccessRate%", head, rec, warnings)


def acquisition_channels(df: pd.DataFrame, total: int) -> AnalysisResult:
    sim = simulated_acquisition()
    rates = rate_table(df, "AgeBandF").set_index("AgeBandF")["SuccessRate%"] / 100
    r32 = rates.get("Wife ≤32", 0.0)
    r36 = rates.get("Wife 33–36", 0.0)
    r37 = rates.get("Wife 37+", 0.0)
    sim["Expected success%"] = ((sim["Share ≤32"] * r32 + sim["Share 33–36"] * r36
                                + sim["Share 37+"] * r37) * 100).round(1)
    sim["Expected successful matches"] = (
        sim["NewMembers"] * sim["Expected success%"] / 100).round(0)
    sim["Cost per expected success (KRW)"] = (
        sim["MonthlyCostKRW"] / sim["Expected successful matches"].clip(lower=1)
    ).round(-3)
    sim = sim.sort_values("Cost per expected success (KRW)").reset_index(drop=True)
    table = sim[["Channel", "MonthlyCostKRW", "NewMembers", "Expected success%",
                 "Expected successful matches", "Cost per expected success (KRW)",
                 "DataType"]]
    best, worst = table.iloc[0], table.iloc[-1]
    head = (f"In this simulated example, {best['Channel']} gives the lowest cost per "
            f"expected successful match (about "
            f"{best['Cost per expected success (KRW)']:,.0f} KRW) and "
            f"{worst['Channel']} the highest (about "
            f"{worst['Cost per expected success (KRW)']:,.0f} KRW).")
    rec = (f"Run a one-month test that moves some budget toward {best['Channel']} and "
           f"records real sign-ups and matches per channel, so this estimate can be "
           f"replaced with real numbers.")
    warnings = [
        "Channel costs, member counts and age mix are SIMULATED: the course dataset has "
        "no acquisition data (PBL#1 fields were never collected).",
        "Only the success rate by wife's age comes from the actual dataset.",
    ] + _sample_warnings(df, total, BASE_WARNINGS[:1])
    return AnalysisResult("channels", "Acquisition channels (SIMULATED example)",
                          SIMULATED + " combined with actual success rates", table,
                          "Channel", "Cost per expected success (KRW)", head, rec,
                          warnings)


def not_supported(question: str = "") -> AnalysisResult:
    return AnalysisResult(
        "unsupported", "The data cannot answer this question", ACTUAL,
        pd.DataFrame(), None, None,
        "The dataset cannot support an answer to this question.",
        "Ask about what drives matching success, success by one trait ("
        + ", ".join(v.lower() for v in FACTORS.values())
        + "), which members to target, or acquisition channels (simulated).",
        ["The dataset only has couple traits (age, education, job, income, height, "
         "religion, months dated) and whether the marriage succeeded. It has no data on "
         "satisfaction, divorce timing, app usage, location, prices or revenue."],
        can_answer=False)


ANALYSES = {
    "drivers": "Which traits separate successful from unsuccessful matches; how to "
               "improve matching overall",
    "targets": "Which member segments (wife age x wife education) to recruit or target",
    "channels": "Which acquisition or marketing channel gives the cheapest successful "
                "matches (SIMULATED costs)",
    **{f"by:{k}": f"Success rate by {v.lower()}" for k, v in FACTORS.items()},
    "unsupported": "The question needs data the dataset does not have",
}


def run_analysis(key: str, df: pd.DataFrame, total: int,
                 question: str = "") -> AnalysisResult:
    if key == "drivers":
        return matching_drivers(df, total)
    if key == "targets":
        return target_segments(df, total)
    if key == "channels":
        return acquisition_channels(df, total)
    if key.startswith("by:") and key[3:] in df.columns:
        return success_by(df, key[3:], total)
    return not_supported(question)

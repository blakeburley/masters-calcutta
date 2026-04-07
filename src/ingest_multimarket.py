"""
Stage 1b – Masters Calcutta 2026: Multi-Market Odds Ingestion
==============================================================
Reads 'Odds for Top Five and Ten 4.6.26.xlsx', cleans and de-vigs
each market, fuzzy-matches player names to field_2026.csv, and
produces data/odds_multimarket_2026.csv.

Odds format in the file:
  - Short American odds (int): 485, -194, 1075 …
  - Fractional odds as strings: '18-1', '72-1', '2500-1' …
  - NO date-conversion artefacts (confirmed via openpyxl inspection)
"""

import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

ODDS_FILE  = ROOT / "Odds for Top Five and Ten 4.6.26.xlsx"
FIELD_FILE = DATA / "field_2026.csv"
OUT_FILE   = DATA / "odds_multimarket_2026.csv"

# ── Name normalisation map (odds file name → field_2026 canonical name) ───────
# Generated from fuzzy matching inspection; update if field changes.
NAME_MAP = {
    "Alex Noren":               "Alexander Noren",
    "Haotong Li":               "Hao-Tong Li",
    "Johnny Keefer":            "John Keefer",
    "Jos\u00e9 Mar\u00eda Olaz\u00e1bal": "Jose Maria Olazabal",
    "Ludvig \u00c5berg":        "Ludvig Aberg",
    "Matt McCarty":             "Matthew McCarty",
    "Nico Echavarria":          "Nicolas Echavarria",
    "Nicolai H\u00f8jgaard":    "Nicolai Hojgaard",
    "Pongsapak Laopakdee":      "Fifa Laopakdee",
    "Rasmus H\u00f8jgaard":     "Rasmus Hojgaard",
    "\u00c1ngel Cabrera":       "Angel Cabrera",
    # Encoding variants that may appear depending on Excel/OS locale
    "Pongsapak Laopakdee":      "Fifa Laopakdee",
}


def parse_odds_value(v) -> float:
    """
    Convert a raw odds cell to an American-odds float.

    Accepts:
      int / float  → already American odds (e.g. 485, -194)
      str 'N-1'    → fractional, convert to American:
                     N-1 means N-to-1 → American = N * 100
                     e.g. '18-1' → +1800
      str 'N/1'    → same, '/' delimiter variant
      pd.Timestamp → should not occur but handle gracefully (return NaN)
    """
    if isinstance(v, pd.Timestamp):
        # Shouldn't happen based on inspection, but safety guard
        return np.nan
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    # Fractional: "N-1" or "N/1" where denominator is always 1
    m = re.match(r'^(\d[\d,]*)\s*[-/]\s*1\s*$', s)
    if m:
        num = int(m.group(1).replace(",", ""))
        return float(num * 100)   # +N00 American format
    # Could also be "N-D" where D != 1 (not seen in this file, but guard)
    m2 = re.match(r'^(\d[\d,]*)\s*[-/]\s*(\d+)\s*$', s)
    if m2:
        num = int(m2.group(1).replace(",", ""))
        den = int(m2.group(2))
        # Convert fractional to American
        frac = num / den
        if frac >= 1.0:
            return round(frac * 100)
        else:
            return round(-100 / frac)
    return np.nan


def american_to_prob(odds: float) -> float:
    """American odds → implied probability (raw, before de-vig)."""
    if np.isnan(odds):
        return np.nan
    if odds >= 0:
        return 100.0 / (odds + 100.0)
    else:
        return abs(odds) / (abs(odds) + 100.0)


def devig_series(s: pd.Series) -> pd.Series:
    """Proportional de-vig: divide each probability by the column sum."""
    filled = s.fillna(0.0)
    total = filled.sum()
    return filled / total if total > 0 else filled


def normalise_name(raw: str) -> str:
    """Strip extra whitespace and apply canonical name map."""
    name = str(raw).strip()
    return NAME_MAP.get(name, name)


def main():
    print("=" * 60)
    print("Stage 1b: Multi-Market Odds Ingest")
    print("=" * 60)

    # ── Load raw Excel ──────────────────────────────────────────────
    raw = pd.read_excel(ODDS_FILE)
    print(f"\n  Loaded {len(raw)} rows from {ODDS_FILE.name}")
    print(f"  Columns: {raw.columns.tolist()}")

    # ── Load field for name matching ────────────────────────────────
    field = pd.read_csv(FIELD_FILE)
    field_names = set(field["player_name"].str.strip())

    # ── Build clean dataframe ───────────────────────────────────────
    rows = []
    for _, r in raw.iterrows():
        raw_name = str(r["Name"]).strip()
        canon = normalise_name(raw_name)

        rows.append({
            "player_name":          canon,
            "player_name_raw_odds": raw_name,
            "odds_win_american":    parse_odds_value(r["To Win"]),
            "odds_top5_american":   parse_odds_value(r["Top 5"]),
            "odds_top10_american":  parse_odds_value(r["Top 10"]),
            "odds_top20_american":  parse_odds_value(r["Top 20"]),
            "odds_top40_american":  parse_odds_value(r["Top 40"]),
            "odds_r1leader_american": parse_odds_value(r["Leader after 1"]),
        })

    df = pd.DataFrame(rows)

    # ── Compute raw implied probabilities ───────────────────────────
    for mkt in ["win", "top5", "top10", "top20", "top40", "r1leader"]:
        col_odds = f"odds_{mkt}_american"
        df[f"p_{mkt}_raw"] = df[col_odds].apply(american_to_prob)

    # ── De-vig each market independently ────────────────────────────
    for mkt in ["win", "top5", "top10", "top20", "top40", "r1leader"]:
        df[f"p_{mkt}_devig"] = devig_series(df[f"p_{mkt}_raw"])

    # ── Name matching report ─────────────────────────────────────────
    matched     = df["player_name"].isin(field_names)
    not_matched = df[~matched]["player_name"].tolist()
    missing     = [n for n in field_names if n not in set(df["player_name"])]

    print(f"\n  Players in odds file     : {len(df)}")
    print(f"  Matched to field_2026    : {matched.sum()}")
    if not_matched:
        print(f"  UNMATCHED (odds → field) : {not_matched}")
    if missing:
        print(f"  In field but NO odds     : {missing}")

    # ── Sanity checks ────────────────────────────────────────────────
    print("\n  Market vig check (raw sum should be > 1.0):")
    for mkt in ["win", "top5", "top10", "top20", "top40", "r1leader"]:
        raw_sum = df[f"p_{mkt}_raw"].sum()
        dev_sum = df[f"p_{mkt}_devig"].sum()
        print(f"    {mkt:<10}  raw={raw_sum:.4f}  devig={dev_sum:.4f}")

    print("\n  Top 10 players by win probability (de-vigged):")
    top10 = df.nlargest(10, "p_win_devig")[
        ["player_name", "odds_win_american", "p_win_raw", "p_win_devig",
         "p_top5_devig", "p_top10_devig", "p_r1leader_devig"]
    ]
    print(top10.to_string(index=False))

    # ── Save ─────────────────────────────────────────────────────────
    out_cols = [
        "player_name", "player_name_raw_odds",
        "odds_win_american",
        "p_win_raw",     "p_win_devig",
        "p_top5_raw",    "p_top5_devig",
        "p_top10_raw",   "p_top10_devig",
        "p_top20_raw",   "p_top20_devig",
        "p_top40_raw",   "p_top40_devig",
        "p_r1leader_raw","p_r1leader_devig",
    ]
    df[out_cols].to_csv(OUT_FILE, index=False, float_format="%.7f")
    print(f"\n  Saved → {OUT_FILE}")
    print("\n  Stage 1b complete.")
    return df


if __name__ == "__main__":
    main()

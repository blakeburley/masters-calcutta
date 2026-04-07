"""
Stage 1 – Masters Calcutta: Data Ingestion & Normalization
===========================================================
Reads raw Excel files and produces two clean CSV outputs:

  data/master_historical.csv  – one row per player per year (2024, 2025)
  data/field_2026.csv         – 2026 field with odds, course history, recent form

Design notes
------------
- Historical auction data is the source of MARKET BEHAVIOR (prices, order effects).
- Betting odds are the source of PLAYER STRENGTH (win probability).
- Historical actual payouts are intentionally NOT used as the ground truth for
  player value (too noisy over 2 years); they are left as null until merged later.
- De-vigged implied probabilities are computed fresh per field each year.
- Auction order is derived from alphabetical last-name sort, not file row order.
"""

import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Force UTF-8 output on Windows consoles that default to cp1252
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT                              # Excel files live in project root
OUT  = ROOT / "data"
OUT.mkdir(exist_ok=True)

F2024 = RAW / "Masters Calcutta 2024.xlsx"
F2025 = RAW / "Masters Calcutta 2025 v2.xlsx"
F2026 = RAW / "Masters Field 2026 with Odds.xlsx"

# ── Name helpers ──────────────────────────────────────────────────────────────

_SUFFIXES = {"jr.", "jr", "ii", "iii", "iv", "sr.", "sr"}
_HTML_RE   = re.compile(r"<[^>]+>")
_FIRE_RE   = re.compile(r"🔥")


def _strip_html(val) -> str:
    if pd.isna(val):
        return ""
    s = _HTML_RE.sub("", str(val))
    s = _FIRE_RE.sub("", s).strip()
    return s


def clean_name(raw) -> str:
    """Remove (A) amateur tag and extra whitespace."""
    if pd.isna(raw):
        return ""
    return re.sub(r"\s*\(A\)\s*", "", str(raw)).strip()


def flag_amateur(raw) -> bool:
    """True if player name contains (A)."""
    return "(A)" in str(raw) if not pd.isna(raw) else False


def last_name(full: str) -> str:
    """
    Extract last name for alphabetical sort.
    Handles 'Jon Rahm' → 'Rahm', 'Jose Luis Ballester' → 'Ballester',
    'Sandy Lyle Jr.' → 'Lyle'.
    """
    if not full:
        return ""
    parts = full.strip().split()
    if len(parts) == 1:
        return parts[0]
    if parts[-1].lower() in _SUFFIXES and len(parts) > 1:
        return parts[-2]
    return parts[-1]


# ── Odds helpers ──────────────────────────────────────────────────────────────

def fractional_to_prob(odds) -> float:
    """
    2024/2025 files store odds as 'N:1' collapsed to just N (e.g. 4 means 4-to-1).
    Implied probability = 1 / (N + 1).
    """
    try:
        n = float(odds)
        return 1.0 / (n + 1.0) if n > 0 else np.nan
    except (TypeError, ValueError):
        return np.nan


def american_to_prob(odds_str) -> float:
    """
    2026 file stores odds as American strings: '+440', '-150', etc.
    +440  → 100 / (440 + 100) = 18.5 %
    -150  → 150 / (150 + 100) = 60.0 %
    """
    try:
        s = re.sub(r"[^\d+\-]", "", str(odds_str).strip())
        n = int(s)
        if n >= 0:
            return 100.0 / (n + 100.0)
        else:
            return abs(n) / (abs(n) + 100.0)
    except (TypeError, ValueError):
        return np.nan


def devig(probs: pd.Series) -> pd.Series:
    """
    Remove bookmaker overround via simple proportional scaling.
    Fills NaN with 0 before summing so true zeros don't inflate others.
    """
    filled = probs.fillna(0.0)
    total  = filled.sum()
    return (filled / total) if total > 0 else filled


# ── Position parser ───────────────────────────────────────────────────────────

def parse_pos(val) -> float:
    """
    Parse a tournament result cell → numeric finish position or NaN.
    'T10' → 10.0,  '1' → 1.0,  'CUT'/'WD'/'None'/'' → NaN.
    HTML and fire emoji are stripped first.
    """
    s = _strip_html(val)
    if s in ("CUT", "WD", "None", "nan", ""):
        return np.nan
    s = s.lstrip("Tt")
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_made_cut(val) -> object:
    """
    True  = has a finish position (made cut),
    False = 'CUT' or 'WD',
    None  = no data.
    """
    s = _strip_html(val)
    if s in ("None", "nan", ""):
        return None
    if s in ("CUT", "WD"):
        return False
    return True


# ── Auction order ─────────────────────────────────────────────────────────────

def assign_auction_order(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort players by last name A→Z and number them 1..N.
    This reconstructs the actual auction sequence regardless of how the
    Excel file was sorted.
    """
    df = df.copy()
    df["last_name"]     = df["player_name"].apply(last_name)
    df["auction_order"] = (
        df["last_name"]
        .str.lower()
        .rank(method="first")
        .astype(int)
    )
    return df.sort_values("auction_order").reset_index(drop=True)


# ── 2024 parser ───────────────────────────────────────────────────────────────

def parse_2024(path: Path) -> pd.DataFrame:
    """
    Sheet 'Calcutta'.  Columns (1-indexed after the blank col A):
      B=Player  C=OWGR  D=Winners Odds(#:1)  E=Sold To  F=Amount
    Data rows 2-91 (90 players).  Summary columns G-N are ignored.
    """
    raw = pd.read_excel(path, sheet_name="Calcutta", header=0)

    df = pd.DataFrame({
        "player_name_raw": raw.iloc[:, 1],   # col B
        "owgr":            raw.iloc[:, 2],   # col C
        "odds_raw":        raw.iloc[:, 3],   # col D
        "buyer":           raw.iloc[:, 4],   # col E
        "auction_price":   raw.iloc[:, 5],   # col F
    })

    # Drop non-player rows (blanks, formula artifacts, header echoes)
    df = df[df["player_name_raw"].notna()].copy()
    df = df[~df["player_name_raw"].astype(str).str.match(
        r"^(Player|Participants|nan|=SUM)", na=True
    )].copy()

    df["year"]              = 2024
    df["player_name"]       = df["player_name_raw"].apply(clean_name)
    df["is_amateur"]        = df["player_name_raw"].apply(flag_amateur)
    df["owgr"]              = pd.to_numeric(df["owgr"], errors="coerce")
    df["auction_price"]     = pd.to_numeric(df["auction_price"], errors="coerce")
    df["went_to_field"]     = df["buyer"].astype(str).str.lower().str.strip() == "field"
    df["implied_win_prob_raw"] = df["odds_raw"].apply(fractional_to_prob)

    # Pot = sum of individually sold players (field price not separately recorded here)
    df["total_pot"] = df.loc[~df["went_to_field"], "auction_price"].sum()

    return df[["year", "player_name", "player_name_raw", "owgr", "odds_raw",
               "implied_win_prob_raw", "buyer", "auction_price",
               "went_to_field", "is_amateur", "total_pot"]].reset_index(drop=True)


# ── 2025 parser ───────────────────────────────────────────────────────────────

def parse_2025(path: Path) -> pd.DataFrame:
    """
    Sheet 'Table 1'.  No column headers in the data area.
    Row 0 of the raw frame = header row; col F (index 5) holds the pot total (4780).
    Data rows start at index 1.  Column positions:
      0=Player  1=OWGR  2=Odds(#:1)  3=Buyer  4=Amount
    """
    raw = pd.read_excel(path, sheet_name="Table 1", header=None)

    # Header row may hold the pot total in position 5
    header_pot = pd.to_numeric(raw.iloc[0, 5], errors="coerce")

    data = raw.iloc[1:].copy()  # skip header row

    df = pd.DataFrame({
        "player_name_raw": data.iloc[:, 0],
        "owgr":            data.iloc[:, 1],
        "odds_raw":        data.iloc[:, 2],
        "buyer":           data.iloc[:, 3],
        "auction_price":   data.iloc[:, 4],
    })

    # Drop non-player rows
    df = df[df["player_name_raw"].notna()].copy()
    df = df[~df["player_name_raw"].astype(str).str.match(
        r"^(nan|Participants)", na=True
    )].copy()

    df["year"]              = 2025
    df["player_name"]       = df["player_name_raw"].apply(clean_name)
    df["is_amateur"]        = df["player_name_raw"].apply(flag_amateur)
    df["owgr"]              = pd.to_numeric(df["owgr"], errors="coerce")
    df["auction_price"]     = pd.to_numeric(df["auction_price"], errors="coerce")
    df["went_to_field"]     = df["buyer"].astype(str).str.lower().str.strip() == "field"
    df["implied_win_prob_raw"] = df["odds_raw"].apply(fractional_to_prob)

    # Use header total if available; otherwise sum individually sold players
    if pd.notna(header_pot):
        total_pot = float(header_pot)
    else:
        total_pot = df.loc[~df["went_to_field"], "auction_price"].sum()
    df["total_pot"] = total_pot

    return df[["year", "player_name", "player_name_raw", "owgr", "odds_raw",
               "implied_win_prob_raw", "buyer", "auction_price",
               "went_to_field", "is_amateur", "total_pot"]].reset_index(drop=True)


# ── Build master historical CSV ───────────────────────────────────────────────

def build_historical(year_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """
    Combine all year frames, assign auction order per year,
    de-vig probabilities within each year's field.
    """
    out = []
    for df in year_frames:
        yr = df["year"].iloc[0]

        # Assign auction order (A-Z last name sort)
        df = assign_auction_order(df)

        # De-vig win probability for this year's field
        df["implied_win_prob"] = devig(df["implied_win_prob_raw"])

        # Alphabetical percentile: where does this player fall in the auction?
        # 0.0 = first player auctioned, 1.0 = last player auctioned
        n = len(df)
        df["auction_pct"] = (df["auction_order"] - 1) / max(n - 1, 1)

        df["field_size"] = n

        # Placeholder columns for results (to be merged from external data later)
        for col in ["final_position", "r1", "r2", "r3", "r4",
                    "score_to_par", "made_cut",
                    "withdrew_before_tee", "withdrew_after_tee",
                    "won_1st", "won_2nd", "won_3rd",
                    "won_thu_low", "won_thu_high",
                    "won_fri_low", "won_fri_high",
                    "won_low_amateur", "actual_payout", "payout_pct", "roi"]:
            if col not in df.columns:
                df[col] = np.nan

        out.append(df)

    master = pd.concat(out, ignore_index=True)

    col_order = [
        # Identity
        "year", "player_name", "last_name", "auction_order", "auction_pct", "field_size",
        # Odds / strength
        "owgr", "odds_raw", "implied_win_prob_raw", "implied_win_prob",
        # Auction market
        "auction_price", "went_to_field", "is_amateur", "buyer", "total_pot",
        # Results (null until merged)
        "final_position", "r1", "r2", "r3", "r4", "score_to_par", "made_cut",
        "withdrew_before_tee", "withdrew_after_tee",
        "won_1st", "won_2nd", "won_3rd",
        "won_thu_low", "won_thu_high", "won_fri_low", "won_fri_high", "won_low_amateur",
        "actual_payout", "payout_pct", "roi",
    ]
    return master[[c for c in col_order if c in master.columns]]


# ── 2026 field parser ─────────────────────────────────────────────────────────

# Map short tournament codes → readable names
TOURNEY_NAMES = {
    "VTO'26": "Valero Texas Open",
    "TCH'26": "Truist Championship",
    "VC'26":  "Valspar Championship",
    "PC'26":  "Players Championship",
    "API'26": "Arnold Palmer Invitational",
    "PRO'26": "Puerto Rico Open",
    "CC'26":  "Cognizant Classic",
    "GI'26":  "Genesis Invitational",
    "APB'26": "AT&T Pebble Beach",
    "WPO'26": "WM Phoenix Open",
    "FIO'26": "Farmers Insurance Open",
    "AE'26":  "American Express",
}


def parse_2026(path: Path) -> pd.DataFrame:
    """
    Sheet 'golf-field-G152026'.
    Cols: Golfer | Tier | Rank | Odds(+fmt) | Course'25-'21 | 12 recent tourneys
    Odds are American format strings (+440).
    Some cells contain HTML like <span class="hot-hand-indicator">🔥</span>.
    """
    raw = pd.read_excel(path, sheet_name="golf-field-G152026", header=0)
    cols = list(raw.columns)

    # Core columns
    df = pd.DataFrame({
        "player_name_raw": raw.iloc[:, 0],  # Golfer
        "tier":            raw.iloc[:, 1],  # Tier
        "owgr":            raw.iloc[:, 2],  # Rank
        "odds_raw":        raw.iloc[:, 3],  # Odds (+440 format)
    })

    # Course history columns (indices 4-8 = '25,'24,'23,'22,'21)
    course_years = [25, 24, 23, 22, 21]
    for i, yr in enumerate(course_years, start=4):
        col_raw = raw.iloc[:, i]
        df[f"course_{yr}_raw"] = col_raw
        df[f"course_{yr}_pos"]  = col_raw.apply(parse_pos)
        df[f"course_{yr}_cut"]  = col_raw.apply(parse_made_cut)

    # Recent 2026 tournament results (indices 9-20)
    tourney_cols = cols[9:]
    for col_name in tourney_cols:
        col_raw   = raw[col_name]
        short_key = re.sub(r"['\s]", "", col_name).lower()   # e.g. "vc26"
        df[f"t_{short_key}_pos"] = col_raw.apply(parse_pos)
        df[f"t_{short_key}_cut"] = col_raw.apply(parse_made_cut)

    # Drop empty rows
    df = df[df["player_name_raw"].notna()].copy()
    df = df[df["player_name_raw"].astype(str).str.strip() != ""].copy()

    # Clean names and amateur flag
    df["player_name"] = df["player_name_raw"].apply(clean_name)
    df["is_amateur"]  = df["player_name_raw"].apply(flag_amateur)
    df["last_name"]   = df["player_name"].apply(last_name)

    # OWGR: 999 is a placeholder for unranked/honorary invitees
    df["owgr"] = pd.to_numeric(df["owgr"], errors="coerce")
    df.loc[df["owgr"] == 999, "owgr"] = np.nan

    # Odds: parse American format, then de-vig
    df["implied_win_prob_raw"] = df["odds_raw"].apply(american_to_prob)
    df["implied_win_prob"]     = devig(df["implied_win_prob_raw"].fillna(0))

    # Auction order (A-Z last name)
    df = assign_auction_order(df)
    n = len(df)
    df["auction_pct"]  = (df["auction_order"] - 1) / max(n - 1, 1)
    df["field_size"]   = n

    # Recent form score: average finish in last 5 course appearances (lower = better)
    course_pos_cols = [f"course_{yr}_pos" for yr in course_years]
    df["avg_masters_pos"] = df[course_pos_cols].mean(axis=1)

    # Recent 2026 form: average finish across 2026 tournament results
    t_pos_cols = [c for c in df.columns if c.startswith("t_") and c.endswith("_pos")]
    if t_pos_cols:
        df["avg_2026_pos"] = df[t_pos_cols].mean(axis=1)
    else:
        df["avg_2026_pos"] = np.nan

    return df.reset_index(drop=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Masters Calcutta – Stage 1: Ingest & Normalize")
    print("=" * 60)

    # ── Historical (2024, 2025) ──────────────────────────────────
    print("\n[1/3] Parsing 2024 auction file …")
    df24 = parse_2024(F2024)
    print(f"      {len(df24)} players loaded. Pot = ${df24['total_pot'].iloc[0]:,.0f}")

    print("[2/3] Parsing 2025 auction file …")
    df25 = parse_2025(F2025)
    print(f"      {len(df25)} players loaded. Pot = ${df25['total_pot'].iloc[0]:,.0f}")

    print("[3/3] Building master historical dataset …")
    master = build_historical([df24, df25])

    out_hist = OUT / "master_historical.csv"
    master.to_csv(out_hist, index=False)
    print(f"      Saved → {out_hist}")
    print(f"      Rows: {len(master)} | Columns: {len(master.columns)}")

    # ── 2026 field ───────────────────────────────────────────────
    print("\n[4/4] Parsing 2026 field & odds file …")
    df26 = parse_2026(F2026)
    out_26 = OUT / "field_2026.csv"
    df26.to_csv(out_26, index=False)
    print(f"      {len(df26)} players loaded.")
    print(f"      Saved → {out_26}")

    # ── Quick sanity checks ──────────────────────────────────────
    print("\n── Sanity checks ─────────────────────────────────────────")

    print("\n2024 auction order (first 10 A-Z):")
    top24 = master[master["year"] == 2024].nsmallest(10, "auction_order")[
        ["auction_order", "player_name", "last_name", "odds_raw",
         "implied_win_prob", "auction_price", "went_to_field"]
    ]
    print(top24.to_string(index=False))

    print("\n2025 auction order (first 10 A-Z):")
    top25 = master[master["year"] == 2025].nsmallest(10, "auction_order")[
        ["auction_order", "player_name", "last_name", "odds_raw",
         "implied_win_prob", "auction_price", "went_to_field"]
    ]
    print(top25.to_string(index=False))

    print("\n2026 field – top 15 favorites by de-vigged win probability:")
    top26 = df26.nlargest(15, "implied_win_prob")[
        ["auction_order", "player_name", "odds_raw",
         "implied_win_prob", "avg_masters_pos", "is_amateur"]
    ].sort_values("implied_win_prob", ascending=False)
    print(top26.to_string(index=False))

    print("\n2026 de-vigged win probability sum (should be ~1.0):",
          round(df26["implied_win_prob"].sum(), 4))

    print("\nField players in 2024:",
          master[(master["year"] == 2024) & master["went_to_field"]]["player_name"].tolist())
    print("Field players in 2025:",
          master[(master["year"] == 2025) & master["went_to_field"]]["player_name"].tolist())

    print("\n✓ Stage 1 complete.\n")
    return master, df26


if __name__ == "__main__":
    main()

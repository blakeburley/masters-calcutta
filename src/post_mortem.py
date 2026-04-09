"""
post_mortem.py — 2026 Masters Calcutta Post-Draft Analysis
All data loading, merging, and metric computation.
Imported by app.py's Post-Mortem tab.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
EXCEL_PATH   = ROOT / "Masters Calcutta 2026 PostDraft V2.xlsx"
MODEL_PATH   = ROOT / "data" / "pricing_2026.json"
RESULTS_PATH = ROOT / "data" / "results_2026.csv"

# ── Constants ─────────────────────────────────────────────────────────────────
POT             = 7045.0
FIELD_LOT_PRICE = 175.0
MODEL_POT       = 5000.0
SCALE           = POT / MODEL_POT   # 1.409

# Official payout percentages
PAYOUT_PCTS = {
    1: 0.50,
    2: 0.20,
    3: 0.12,
    4: 0.07,
    5: 0.04,
}
PAYOUT_THU_PCT     = 0.02
PAYOUT_FRI_PCT     = 0.02
PAYOUT_AMATEUR_PCT = 0.03

# Recommendation category buckets
_LIKED_RECS    = {"STRONG BUY", "BUY"}
_NEUTRAL_RECS  = {"BID ONE MORE", "MARGINAL"}
# anything else → disliked


def _rec_to_opinion(rec: str) -> str:
    if rec in _LIKED_RECS:
        return "👍 Liked"
    if rec in _NEUTRAL_RECS:
        return "😐 Neutral"
    return "👎 Disliked"


# ─────────────────────────────────────────────────────────────────────────────
# 1. load_draft_data
# ─────────────────────────────────────────────────────────────────────────────

def load_draft_data() -> pd.DataFrame:
    """
    Parse the PostDraft Excel workbook.
    Returns one row per player (91 rows) with cleaned columns.
    """
    df_raw = pd.read_excel(
        EXCEL_PATH,
        sheet_name="Calcutta",
        header=0,
        usecols=[1, 2, 3, 4],
    )
    df_raw.columns = ["player_name_raw", "odds_x1", "team", "draft_price"]

    # Drop the final empty / summary rows
    df_raw = df_raw[df_raw["player_name_raw"].notna()].copy()
    df_raw = df_raw[df_raw["team"].notna()].copy()
    df_raw = df_raw.reset_index(drop=True)

    # Derived columns
    df_raw["player_name_raw"] = df_raw["player_name_raw"].str.strip()
    df_raw["is_amateur"] = df_raw["player_name_raw"].str.contains(r"\(A\)", regex=True)
    df_raw["player_name"]  = df_raw["player_name_raw"].str.replace(r"\s*\(A\)", "", regex=True).str.strip()
    df_raw["team"]         = df_raw["team"].str.strip()
    df_raw["is_field"]     = df_raw["team"] == "Field"
    df_raw["odds_x1"]      = pd.to_numeric(df_raw["odds_x1"], errors="coerce")

    # Field players: draft_price is NaN except for the lot anchor row
    # Per spec, keep draft_price as-is (NaN for most Field rows; $175 at the anchor)
    # but normalise: field players should all have NaN draft_price in analysis
    df_raw.loc[df_raw["is_field"], "draft_price"] = np.nan
    df_raw["draft_price"] = pd.to_numeric(df_raw["draft_price"], errors="coerce")

    return df_raw[["player_name", "player_name_raw", "team", "draft_price",
                   "odds_x1", "is_field", "is_amateur"]].copy()


# ─────────────────────────────────────────────────────────────────────────────
# 2. load_model_data
# ─────────────────────────────────────────────────────────────────────────────

def load_model_data() -> dict:
    """Return dict keyed by player_name → full model dict."""
    with open(MODEL_PATH, encoding="utf-8") as f:
        data = json.load(f)
    players = data["players"]
    return {p["name"]: p for p in players}


# ─────────────────────────────────────────────────────────────────────────────
# 3. load_results
# ─────────────────────────────────────────────────────────────────────────────

_RESULTS_COLUMNS = [
    "player_name",
    "finish_pos",
    "made_cut",
    "is_thu_high",
    "is_fri_high",
    "is_low_amateur",
]


def load_results() -> pd.DataFrame:
    """
    Load results_2026.csv if it exists.
    Returns an empty DataFrame with the correct columns otherwise.
    """
    if RESULTS_PATH.exists():
        df = pd.read_csv(RESULTS_PATH)
        # Coerce types
        df["finish_pos"]      = pd.to_numeric(df["finish_pos"], errors="coerce")
        for col in ["made_cut", "is_thu_high", "is_fri_high", "is_low_amateur"]:
            if col in df.columns:
                df[col] = df[col].map(
                    lambda v: True if str(v).strip().lower() in ("true", "1", "yes") else
                              False if str(v).strip().lower() in ("false", "0", "no") else None
                )
        return df
    return pd.DataFrame(columns=_RESULTS_COLUMNS)


# ─────────────────────────────────────────────────────────────────────────────
# 4. create_results_template
# ─────────────────────────────────────────────────────────────────────────────

def create_results_template(player_names: list) -> pd.DataFrame:
    """
    Create a template DataFrame for results entry.
    Saves to data/results_2026.csv only if the file does not already exist.
    """
    template = pd.DataFrame({
        "player_name":    player_names,
        "finish_pos":     [None] * len(player_names),
        "made_cut":       [False] * len(player_names),
        "is_thu_high":    [False] * len(player_names),
        "is_fri_high":    [False] * len(player_names),
        "is_low_amateur": [False] * len(player_names),
    })
    if not RESULTS_PATH.exists():
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        template.to_csv(RESULTS_PATH, index=False)
    return template


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def _calc_payout_pos(finish_pos) -> float:
    """Dollar payout from finish position alone."""
    if finish_pos is None or (isinstance(finish_pos, float) and np.isnan(finish_pos)):
        return 0.0
    pos = int(finish_pos)
    pct = PAYOUT_PCTS.get(pos, 0.0)
    return round(POT * pct, 2)


def _calc_steal_tag(draft_price, fv_scaled) -> str:
    if pd.isna(draft_price) or pd.isna(fv_scaled) or fv_scaled == 0:
        return "–"
    ratio = draft_price / fv_scaled
    if ratio < 0.80:
        return "🟢 Steal"
    if ratio <= 1.20:
        return "🟡 Fair"
    return "🔴 Overpay"


# ─────────────────────────────────────────────────────────────────────────────
# 5. build_merged_df
# ─────────────────────────────────────────────────────────────────────────────

def build_merged_df() -> tuple:
    """
    Master function.  Returns (merged_df, summary_dict).
    Not cached here; app.py handles caching.
    """
    draft_df  = load_draft_data()
    model     = load_model_data()
    results   = load_results()

    rows = []
    for _, dr in draft_df.iterrows():
        name      = dr["player_name"]
        team      = dr["team"]
        is_field  = dr["is_field"]
        is_ama    = dr["is_amateur"]
        draft_px  = dr["draft_price"]   # NaN for field players

        # ── Model columns ──────────────────────────────────────────────
        m = model.get(name, {})
        fv_top5_raw   = m.get("fv_top5",   np.nan)
        fv_top3_raw   = m.get("fv_top3",   np.nan)
        std_bid_raw   = m.get("std_bid_top5", np.nan)
        p_win         = m.get("p_win",     np.nan)
        odds_mkt      = m.get("odds",      np.nan)
        rec           = str(m.get("rec_top5", ""))
        bid_tier      = m.get("bid_tier",  "")

        model_fv_scaled   = fv_top5_raw * SCALE if not pd.isna(fv_top5_raw) else np.nan
        model_fv_old_scl  = fv_top3_raw * SCALE if not pd.isna(fv_top3_raw) else np.nan
        fv_delta_vs_old   = (model_fv_scaled - model_fv_old_scl
                             if not pd.isna(model_fv_scaled) and not pd.isna(model_fv_old_scl)
                             else np.nan)
        std_bid_scaled    = std_bid_raw * SCALE if not pd.isna(std_bid_raw) else np.nan

        opinion = _rec_to_opinion(rec)
        steal_tag = _calc_steal_tag(draft_px, model_fv_scaled)

        if not is_field and not pd.isna(draft_px) and not pd.isna(model_fv_scaled) and model_fv_scaled > 0:
            edge_pct = (model_fv_scaled - draft_px) / model_fv_scaled * 100.0
        else:
            edge_pct = np.nan

        if not pd.isna(draft_px) and not pd.isna(std_bid_scaled):
            edge_vs_std = draft_px - std_bid_scaled
        else:
            edge_vs_std = np.nan

        # ── Results columns ────────────────────────────────────────────
        res_row = results[results["player_name"] == name]
        if len(res_row) > 0:
            r = res_row.iloc[0]
            finish_pos   = r["finish_pos"]   if not pd.isna(r["finish_pos"])  else None
            made_cut     = bool(r["made_cut"])     if r.get("made_cut")     is not None else None
            is_thu_high  = bool(r["is_thu_high"])  if r.get("is_thu_high")  is not None else False
            is_fri_high  = bool(r["is_fri_high"])  if r.get("is_fri_high")  is not None else False
            is_low_ama   = bool(r["is_low_amateur"]) if r.get("is_low_amateur") is not None else False
            has_results  = finish_pos is not None
        else:
            finish_pos = made_cut = None
            is_thu_high = is_fri_high = is_low_ama = False
            has_results = False

        # ── Payouts ────────────────────────────────────────────────────
        payout_pos = _calc_payout_pos(finish_pos)
        payout_thu = round(POT * PAYOUT_THU_PCT, 2) if is_thu_high else 0.0
        payout_fri = round(POT * PAYOUT_FRI_PCT, 2) if is_fri_high else 0.0
        payout_ama = round(POT * PAYOUT_AMATEUR_PCT, 2) if is_low_ama else 0.0
        total_payout = payout_pos + payout_thu + payout_fri + payout_ama

        rows.append({
            "player_name":      name,
            "team":             team,
            "draft_price":      draft_px,
            "is_field":         is_field,
            "is_amateur":       is_ama,
            "model_fv":         fv_top5_raw,
            "model_fv_scaled":  model_fv_scaled,
            "model_fv_old":     model_fv_old_scl,
            "fv_delta_vs_old":  fv_delta_vs_old,
            "p_win":            p_win,
            "model_rec":        rec,
            "model_opinion":    opinion,
            "bid_tier":         bid_tier,
            "edge_pct":         edge_pct,
            "edge_vs_std":      edge_vs_std,
            "steal_tag":        steal_tag,
            "std_bid_scaled":   std_bid_scaled,
            "finish_pos":       finish_pos,
            "made_cut":         made_cut,
            "is_thu_high":      is_thu_high,
            "is_fri_high":      is_fri_high,
            "is_low_amateur":   is_low_ama,
            "payout_pos":       payout_pos,
            "payout_thu":       payout_thu,
            "payout_fri":       payout_fri,
            "payout_amateur":   payout_ama,
            "total_payout":     total_payout,
            "has_results":      has_results,
            "profit":           np.nan,   # filled below
            "roi_pct":          np.nan,
        })

    merged_df = pd.DataFrame(rows)

    # ── odds_rank ──────────────────────────────────────────────────────
    # Build from model odds ascending (lower odds number = shorter odds = favorite)
    merged_df["odds_rank"] = (
        merged_df["player_name"]
        .map({name: m.get("odds", np.nan) for name, m in model.items()})
        .rank(method="min")
    )

    # ── Field team: aggregate payouts ──────────────────────────────────
    field_total_payout = merged_df.loc[merged_df["is_field"], "total_payout"].sum()
    merged_df.loc[merged_df["is_field"], "total_payout"] = field_total_payout

    # ── Profit / ROI ───────────────────────────────────────────────────
    # Non-field, non-NaN price, has results
    mask_non_field_results = (~merged_df["is_field"]) & merged_df["has_results"] & merged_df["draft_price"].notna()
    merged_df.loc[mask_non_field_results, "profit"] = (
        merged_df.loc[mask_non_field_results, "total_payout"]
        - merged_df.loc[mask_non_field_results, "draft_price"]
    )
    mask_roi = mask_non_field_results & (merged_df["draft_price"] > 0)
    merged_df.loc[mask_roi, "roi_pct"] = (
        merged_df.loc[mask_roi, "profit"] / merged_df.loc[mask_roi, "draft_price"] * 100.0
    )

    # Field team profit (single row concept — apply to first field player for reference)
    if merged_df["is_field"].any():
        field_profit = field_total_payout - FIELD_LOT_PRICE
        # Store on all field rows for convenience
        merged_df.loc[merged_df["is_field"], "profit"] = field_profit
        if FIELD_LOT_PRICE > 0:
            merged_df.loc[merged_df["is_field"], "roi_pct"] = field_profit / FIELD_LOT_PRICE * 100.0

    # ── Summary dict ───────────────────────────────────────────────────
    has_any = merged_df["has_results"].any()
    summary_dict = {
        "pot":             POT,
        "field_lot_price": FIELD_LOT_PRICE,
        "has_any_results": bool(has_any),
        "n_results":       int(merged_df["has_results"].sum()),
        "n_players":       91,
    }

    return merged_df, summary_dict


# ─────────────────────────────────────────────────────────────────────────────
# 6. get_team_summary
# ─────────────────────────────────────────────────────────────────────────────

def get_team_summary(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Per-team aggregation."""
    teams = merged_df["team"].unique()
    records = []

    for team in sorted(teams):
        tdf = merged_df[merged_df["team"] == team]
        is_field_team = team == "Field"

        if is_field_team:
            spent     = FIELD_LOT_PRICE
            n_players = int(tdf.shape[0])
            payout    = float(tdf["total_payout"].iloc[0]) if len(tdf) > 0 else 0.0
            profit    = payout - spent
            roi       = profit / spent * 100.0 if spent > 0 else np.nan
            avg_edge  = np.nan
            best_pick = ""
            worst_pick = ""
        else:
            spent     = float(tdf["draft_price"].sum(skipna=True))
            n_players = int(tdf.shape[0])
            payout    = float(tdf["total_payout"].sum())
            profit    = payout - spent
            roi       = profit / spent * 100.0 if spent > 0 else np.nan
            avg_edge  = float(tdf["edge_pct"].mean(skipna=True)) if tdf["edge_pct"].notna().any() else np.nan

            # Best pick: highest total_payout player (or highest edge if no results)
            if tdf["has_results"].any():
                best_idx  = tdf["total_payout"].idxmax()
                worst_idx = tdf["total_payout"].idxmin()
                best_pick  = tdf.loc[best_idx,  "player_name"]
                worst_pick = tdf.loc[worst_idx, "player_name"]
            elif tdf["edge_pct"].notna().any():
                best_idx  = tdf["edge_pct"].idxmax()
                worst_idx = tdf["edge_pct"].idxmin()
                best_pick  = tdf.loc[best_idx,  "player_name"]
                worst_pick = tdf.loc[worst_idx, "player_name"]
            else:
                best_pick = worst_pick = ""

        records.append({
            "Team":       team,
            "Spent":      spent,
            "Payout":     payout,
            "Profit":     profit,
            "ROI_pct":    roi,
            "N_Players":  n_players,
            "Avg_Edge":   avg_edge,
            "Best_Pick":  best_pick,
            "Worst_Pick": worst_pick,
        })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# 7. get_steals
# ─────────────────────────────────────────────────────────────────────────────

def get_steals(merged_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Top n steals by edge_pct (highest positive = biggest steal)."""
    mask = (
        ~merged_df["is_field"]
        & merged_df["edge_pct"].notna()
        & merged_df["draft_price"].notna()
        & (merged_df["draft_price"] > 5.0)   # exclude trivial tiny prices
    )
    return (
        merged_df[mask]
        .sort_values("edge_pct", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


# ─────────────────────────────────────────────────────────────────────────────
# 8. get_overpays
# ─────────────────────────────────────────────────────────────────────────────

def get_overpays(merged_df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Top n overpays by edge_pct (most negative = biggest overpay)."""
    mask = (
        ~merged_df["is_field"]
        & merged_df["edge_pct"].notna()
        & merged_df["draft_price"].notna()
    )
    return (
        merged_df[mask]
        .sort_values("edge_pct", ascending=True)
        .head(n)
        .reset_index(drop=True)
    )


# ─────────────────────────────────────────────────────────────────────────────
# 9. get_chad_picks
# ─────────────────────────────────────────────────────────────────────────────

def get_chad_picks(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Return all rows where team == 'Chad'."""
    return merged_df[merged_df["team"] == "Chad"].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 10. get_pain_index
# ─────────────────────────────────────────────────────────────────────────────

def get_pain_index(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    'Good process, bad outcome':
    Model liked (STRONG BUY or BUY) but final profit < 0.
    Only meaningful when has_results = True.
    """
    mask = (
        merged_df["has_results"]
        & merged_df["model_rec"].isin({"STRONG BUY", "BUY"})
        & merged_df["profit"].notna()
        & (merged_df["profit"] < 0)
    )
    return (
        merged_df[mask]
        .sort_values("profit", ascending=True)
        .reset_index(drop=True)
    )


# ─────────────────────────────────────────────────────────────────────────────
# 11. get_clown_market
# ─────────────────────────────────────────────────────────────────────────────

def get_clown_market(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    'Bad process': draft_price > model_fv_scaled * 1.5 (paid 50%+ above FV).
    Regardless of outcome.
    """
    mask = (
        ~merged_df["is_field"]
        & merged_df["draft_price"].notna()
        & merged_df["model_fv_scaled"].notna()
        & (merged_df["model_fv_scaled"] > 0)
        & (merged_df["draft_price"] > merged_df["model_fv_scaled"] * 1.5)
    )
    return (
        merged_df[mask]
        .assign(
            overpay_ratio=lambda d: d["draft_price"] / d["model_fv_scaled"]
        )
        .sort_values("overpay_ratio", ascending=False)
        .reset_index(drop=True)
    )


# ─────────────────────────────────────────────────────────────────────────────
# 12. get_model_report_card
# ─────────────────────────────────────────────────────────────────────────────

def get_model_report_card(merged_df: pd.DataFrame) -> dict:
    """
    Return dict with:
      - best_calls: top 10 model liked + steal + (profit > 0 or no results yet)
      - missed_calls: top 10 model disliked but price was fair or below
      - accuracy_note: str describing overall model accuracy
    """
    has_results = merged_df["has_results"].any()

    # Best calls
    liked_mask = merged_df["model_rec"].isin({"STRONG BUY", "BUY"})
    steal_mask = merged_df["steal_tag"] == "🟢 Steal"
    if has_results:
        outcome_ok = merged_df["profit"].isna() | (merged_df["profit"] > 0)
    else:
        outcome_ok = pd.Series(True, index=merged_df.index)

    best_calls = (
        merged_df[liked_mask & steal_mask & outcome_ok]
        .sort_values("edge_pct", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    # Missed calls: model said PASS but draft_price ≤ model_fv_scaled (fair or steal)
    pass_mask  = ~merged_df["model_rec"].isin({"STRONG BUY", "BUY"})
    priced_ok  = (
        merged_df["draft_price"].notna()
        & merged_df["model_fv_scaled"].notna()
        & (merged_df["draft_price"] <= merged_df["model_fv_scaled"])
        & ~merged_df["is_field"]
    )
    missed_calls = (
        merged_df[pass_mask & priced_ok]
        .sort_values("edge_pct", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    # Accuracy note
    if has_results:
        n_liked    = merged_df[liked_mask & ~merged_df["is_field"]].shape[0]
        n_liked_ok = merged_df[liked_mask & ~merged_df["is_field"] & (merged_df["profit"].fillna(0) > 0)].shape[0]
        n_disliked  = merged_df[pass_mask & ~merged_df["is_field"] & merged_df["has_results"]].shape[0]
        n_dis_loss  = merged_df[pass_mask & ~merged_df["is_field"] & merged_df["has_results"] & (merged_df["profit"].fillna(0) < 0)].shape[0]
        pct_liked_win = (n_liked_ok / n_liked * 100) if n_liked else 0
        accuracy_note = (
            f"Of {n_liked} model-liked players with results, {n_liked_ok} were profitable "
            f"({pct_liked_win:.0f}% hit rate). "
            f"Of {n_disliked} model-disliked players, {n_dis_loss} lost money as predicted."
        )
    else:
        n_steals_liked = merged_df[liked_mask & steal_mask & ~merged_df["is_field"]].shape[0]
        n_overpay_pass = merged_df[pass_mask & (merged_df["steal_tag"] == "🔴 Overpay") & ~merged_df["is_field"]].shape[0]
        accuracy_note = (
            f"No results entered yet. "
            f"Model found {n_steals_liked} liked+steal combinations. "
            f"{n_overpay_pass} players rated PASS were overpaid at auction."
        )

    return {
        "best_calls":    best_calls,
        "missed_calls":  missed_calls,
        "accuracy_note": accuracy_note,
    }

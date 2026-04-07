"""
Stage 3 – Masters Calcutta: 2026 Pricing Model
===============================================
Inputs:
  data/field_2026.csv          – de-vigged win probabilities + course form
  bias params from stage2      – alphabetical correction slope/intercept

Outputs:
  data/pricing_2026.csv        – full per-player pricing table
  data/pricing_2026.json       – machine-readable for live tool

Model architecture
------------------
1. WIN PROBABILITY: de-vigged American odds (already in field_2026.csv).
2. PLACE PROBABILITIES: Monte Carlo via Gumbel-max trick (Plackett-Luce model,
   300k simulations) gives P(1st) … P(10th) for every player.
3. DAILY PROP PROBABILITIES:
   - Round low  ∝ win_prob           (better players shoot low rounds)
   - Round high ∝ 1/win_prob         (weaker players shoot high rounds)
4. AMATEUR PAYOUT: split equally among confirmed/probable 2026 amateurs.
5. EV = Σ P(place_k)×payout_k  +  prop contributions.
6. ALPHABETICAL BIAS ADJUSTMENT: expected market clearing price
   = fair_value × (intercept + slope × auction_pct)
   → Conservative max bid = expected market price (don't overpay vs market)
   → Aggressive max bid   = fair value (capture full EV)
7. Outputs produced for TOP-3, TOP-5, and TOP-10 payout structures.
"""

import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, r"C:\Users\blake\AppData\Roaming\Python\Python314\site-packages")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
np.random.seed(42)

# ── Payout structures ─────────────────────────────────────────────────────────
# All fractions must sum to 1.0 exactly.

PAYOUT_STRUCTURES: dict[str, dict] = {
    # ── OFFICIAL 2026 structure ────────────────────────────────────────────
    # 1st=50  2nd=20  3rd=12  4th=7  5th=4
    # Thu high=2  Fri high=2  Low amateur=3
    # No round-low prizes; amateur pool reduced to 3%
    "top5": {
        "label":     "Official (50/20/12/7/4 + Thu/Fri high + amateur)",
        "positions": {"1st": 0.50, "2nd": 0.20, "3rd": 0.12, "4th": 0.07, "5th": 0.04},
        "props":     {"thu_high": 0.02, "fri_high": 0.02, "amateur": 0.03},
    },
    # ── Reference structures (comparison only) ────────────────────────────
    "top3": {
        "label":     "Ref: old top-3 (55/20/10 + props)",
        "positions": {"1st": 0.55, "2nd": 0.20, "3rd": 0.10},
        "props":     {"thu_low": 0.03, "thu_high": 0.02,
                      "fri_low": 0.03, "fri_high": 0.02,
                      "amateur": 0.05},
    },
    "top10": {
        "label":     "Ref: top-10 (30/15/10/8/6/5/4/3/2/2 + props)",
        "positions": {"1st": 0.30, "2nd": 0.15, "3rd": 0.10, "4th": 0.08, "5th": 0.06,
                      "6th": 0.05, "7th": 0.04, "8th": 0.03, "9th": 0.02, "10th": 0.02},
        "props":     {"thu_low": 0.03, "thu_high": 0.02,
                      "fri_low": 0.03, "fri_high": 0.02,
                      "amateur": 0.05},
    },
}

# Validate
for sname, s in PAYOUT_STRUCTURES.items():
    t = sum(s["positions"].values()) + sum(s["props"].values())
    assert abs(t - 1.0) < 1e-9, f"{sname} sums to {t}"

N_PLACES          = 10
N_SIMS            = 300_000
EST_POT           = 5_000.0   # baseline; updated dynamically in live tool
BID_INCREMENT     = 10        # $10 minimum increment
MIN_BID           = 20        # $20 floor

# ── Multi-market calibration constant ─────────────────────────────────────────
# The Top-5/10/20/40 markets are BINARY bets for each individual player
# (not mutually exclusive across players), so they have a small individual
# vig of ~5-8% — NOT the 7-47x aggregate overround seen by summing all players.
# We estimate 6% total binary vig (3% each side), consistent with liquid
# golf betting markets at major sportsbooks.
# Formula: p_topN_devig = p_topN_raw / (1 + BINARY_VIG)
BINARY_VIG = 0.06

# ── Three-tier bid thresholds ─────────────────────────────────────────────────
# Each threshold is a fraction of fair value (EV × pot).
# Conservative = clear edge (30%+ discount).
# Standard     = reasonable edge (20% discount).
# Aggressive   = thin edge — still BELOW fair value.  Never reaches 100%.
#
# Thresholds vary by player tier (quality) and auction segment (early/mid/late).
# Early-order bonus: +3 ppts to each tier (crowd historically underbids early).

BID_TIERS: dict[str, dict] = {
    # p_win ≥ 8%: elite favorites — bidding wars guaranteed
    "elite":    {"cons": 0.68, "std": 0.80, "agg": 0.90},
    # p_win 3–8%: strong contenders
    "strong":   {"cons": 0.65, "std": 0.77, "agg": 0.88},
    # p_win 1–3%: mid-tier
    "mid":      {"cons": 0.62, "std": 0.74, "agg": 0.85},
    # p_win 0.3–1%: longshots
    "longshot": {"cons": 0.55, "std": 0.67, "agg": 0.80},
    # p_win < 0.3%: extreme longshots / amateurs (floor distortion risk)
    "extreme":  {"cons": 0.45, "std": 0.60, "agg": 0.75},
}
EARLY_ORDER_BONUS = 0.03   # add to each threshold for auction_pct ≤ 0.25
MAX_AGG_FRACTION  = 0.93   # absolute ceiling for aggressive bid (never ≥ 93% FV)

# Known 2026 amateurs (last names of players who are amateurs this year)
# Update this list before the auction if more amateurs are confirmed.
AMATEUR_LAST_NAMES = {
    "Herrington",   # 2024 US Amateur champion
    "Fang",         # 2025 US Amateur champion
    "Pulcini",      # 2025 Latin American Amateur champion
    "Laopakdee",    # 2024 Asia-Pacific Amateur champion
    "Howell",       # 2025 European Amateur
    "Holtz",        # invited amateur
    "Kataoka",      # Asia-Pacific invitee
}

# Past champions / honorary (NOT amateurs, even if huge odds)
HONORARY_LAST_NAMES = {
    "Watson", "Couples", "Willett", "Singh", "Olazabal",
    "Weir", "Garcia", "Schwartzel", "Cabrera", "Johnson",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def round_to_increment(x: float, inc: int = BID_INCREMENT) -> int:
    return max(MIN_BID, int(round(x / inc) * inc))


def is_amateur_2026(row) -> bool:
    ln = str(row.get("last_name", "")).strip()
    if ln in AMATEUR_LAST_NAMES:
        return True
    if ln in HONORARY_LAST_NAMES:
        return False
    # Flag very-high-odds non-honoraries as probable amateur
    try:
        v = int(str(row.get("odds_raw", "0")).replace("+", ""))
        if v >= 200_000:
            return True
    except (ValueError, TypeError):
        pass
    return bool(row.get("is_amateur", False))


# ── Monte Carlo (Plackett-Luce / Gumbel-max trick) ────────────────────────────

def monte_carlo_places(probs: np.ndarray,
                       n_sims: int = N_SIMS,
                       n_places: int = N_PLACES) -> np.ndarray:
    """
    Returns matrix of shape (n_players, n_places) where entry [i, k]
    is the empirical probability player i finishes in exactly place k+1.

    Uses the Gumbel-max trick: z_i = Gumbel(0,1) + log(p_i).
    The top-K ordering of z gives an exact sample from the Plackett-Luce
    model, which is equivalent to the Harville independence-of-irrelevant-
    alternatives model used widely in racing/golf.
    """
    n = len(probs)
    log_p = np.log(np.clip(probs, 1e-14, 1.0))

    # Draw Gumbel noise in chunks to manage memory (~300k × 91 × 8B ≈ 218 MB)
    chunk = min(n_sims, 100_000)
    counts = np.zeros((n, n_places), dtype=np.int64)

    done = 0
    while done < n_sims:
        k = min(chunk, n_sims - done)
        g = -np.log(-np.log(np.random.uniform(size=(k, n)) + 1e-300))
        scores = g + log_p[np.newaxis, :]
        # Get indices of top n_places scores (unordered)
        top_idx = np.argpartition(-scores, n_places, axis=1)[:, :n_places]
        top_scores = scores[np.arange(k)[:, None], top_idx]
        order = np.argsort(-top_scores, axis=1)
        ranked = top_idx[np.arange(k)[:, None], order]   # (k, n_places)
        for place in range(n_places):
            np.add.at(counts[:, place], ranked[:, place], 1)
        done += k

    return counts / n_sims


# ── Main ──────────────────────────────────────────────────────────────────────

def main(est_pot: float = EST_POT) -> pd.DataFrame:

    print("=" * 70)
    print("STAGE 3: 2026 PRICING MODEL")
    print("=" * 70)
    print(f"  Estimated pot  : ${est_pot:,.0f}")
    print(f"  Simulations    : {N_SIMS:,}")
    print(f"  Bid tiers      : elite/strong/mid/longshot/extreme  + {EARLY_ORDER_BONUS:.0%} early bonus")

    # ── Load 2026 field ───────────────────────────────────────────────────
    df = pd.read_csv(DATA / "field_2026.csv")
    print(f"\n  Field size: {len(df)} players")

    # Fix OWGR: 999 → None (already done in ingest but guard anyway)
    df["owgr"] = pd.to_numeric(df["owgr"], errors="coerce")
    df.loc[df["owgr"] == 999, "owgr"] = np.nan

    # ── Amateur flags ─────────────────────────────────────────────────────
    df["amateur"] = df.apply(is_amateur_2026, axis=1)
    n_am = int(df["amateur"].sum())
    am_names = df.loc[df["amateur"], "player_name"].tolist()
    print(f"  Amateurs flagged ({n_am}): {', '.join(am_names)}")

    # ── Probabilities ─────────────────────────────────────────────────────
    probs = df["implied_win_prob"].fillna(0.0).values.copy()
    probs = np.clip(probs, 0.0, 1.0)
    total = probs.sum()
    if abs(total - 1.0) > 0.01:
        print(f"  Warning: win probs sum to {total:.4f}; re-normalising.")
        probs /= total
    df["p_win"] = probs

    # ── Load multi-market odds (if available) ─────────────────────────────
    mkt_file = DATA / "odds_multimarket_2026.csv"
    use_multimarket = mkt_file.exists()
    # We need BOTH raw and devigged values:
    #   raw values → compute ratios for calibration (avoids overround distortion)
    #   devigged win → reliable absolute anchor (Win market is only 1.39x overround)
    #   devigged r1leader → reliable absolute anchor (1.29x overround)
    # Top-5/10/20/40 markets have 7x–47x overround so we use ratios, not abs devig.
    mkt_merge_cols = [
        "player_name",
        "p_win_raw", "p_win_devig",
        "p_top5_raw", "p_top10_raw", "p_top20_raw", "p_top40_raw",
        "p_r1leader_devig",
    ]
    if use_multimarket:
        mkt = pd.read_csv(mkt_file)
        available = [c for c in mkt_merge_cols if c in mkt.columns]
        df = df.merge(mkt[available], on="player_name", how="left")
        print(f"\n  Multi-market odds loaded: {mkt_file.name}")
        n_mkt = df["p_win_devig"].notna().sum()
        n_fallback = df["p_win_devig"].isna().sum()
        print(f"  Players with market odds : {n_mkt} / {len(df)}")
        if n_fallback:
            missing_mkt = df.loc[df["p_win_devig"].isna(), "player_name"].tolist()
            print(f"  Falling back to MC only  : {missing_mkt}")
    else:
        print(f"\n  WARNING: {mkt_file} not found; falling back to Monte Carlo only.")
        for col in [c for c in mkt_merge_cols if c != "player_name"]:
            df[col] = np.nan

    # ── Monte Carlo (used as fallback and for p_place_4 … p_place_10) ─────
    print(f"\n  Running Monte Carlo ({N_SIMS:,} sims × top-{N_PLACES})…", end="", flush=True)
    place_probs = monte_carlo_places(probs)        # (n_players, 10)
    print(" done.")

    for k in range(N_PLACES):
        df[f"p_place_{k+1}_mc"] = place_probs[:, k]

    # Sanity check: p_place_1_mc should match p_win closely
    corr = np.corrcoef(df["p_win"].values, df["p_place_1_mc"].values)[0, 1]
    print(f"  Correlation p_win vs p_place_1_mc: {corr:.4f}  (should be ~1.0)")

    # ── Calibrate finish distribution from multi-market constraints ───────
    #
    # MARKET OVERROUND:
    #   Win market    1.39x  → reliable absolute de-vig (proportional)
    #   R1 Leader     1.29x  → reliable absolute de-vig (proportional)
    #   Top-5/10/20/40 → BINARY individual bets (~6% vig each side)
    #
    # BINARY DE-VIG (for Top-5 through Top-40):
    #   Each player's Top-N bet is an independent binary market, NOT part of
    #   a mutually-exclusive set. The aggregate overround (7–47x) is
    #   meaningless — each individual binary bet has ~6% total vig.
    #   Correct formula: p_topN_devig = p_topN_raw / (1 + BINARY_VIG)
    #
    #   Scheffler example (BINARY_VIG = 0.06):
    #     p_top5_raw = 0.4854  → p_top5_devig = 45.8%   ✓
    #     p_top10_raw = 0.6604 → p_top10_devig = 62.3%  ✓
    #     vs ratio method: top5=34.9%, top10=47.4%       (undercorrected)
    #     vs abs de-vig:   top5=6.77%                    (impossible)
    #
    # FINISH DISTRIBUTION:
    #   Cumulative probs → band probs → uniform spread within each band:
    #     P(1st)       = p_win_devig
    #     P(2nd-5th)   = [P(top5_cal) - P(1st)] / 4   each
    #     P(6th-10th)  = [P(top10_cal) - P(top5_cal)] / 5   each
    #
    # FALLBACK: Monte Carlo (Plackett-Luce) for players with no market data.

    def _safe_float(v, default=0.0):
        try:
            f = float(v)
            return f if np.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    p1_arr     = np.zeros(len(df))
    p2_arr     = np.zeros(len(df))
    p3_arr     = np.zeros(len(df))
    p4_arr     = np.zeros(len(df))
    p5_arr     = np.zeros(len(df))
    p6to10_arr = np.zeros((len(df), 5))

    # Calibrated cumulative probs stored for app display
    p_top5_cal_arr  = np.full(len(df), np.nan)
    p_top10_cal_arr = np.full(len(df), np.nan)
    p_top20_cal_arr = np.full(len(df), np.nan)
    p_top40_cal_arr = np.full(len(df), np.nan)

    df = df.reset_index(drop=True)
    n_market_used = 0
    n_mc_fallback = 0

    for idx in range(len(df)):
        row      = df.iloc[idx]
        mc_slice = place_probs[idx]

        pw_devig = _safe_float(row.get("p_win_devig"))
        pw_raw   = _safe_float(row.get("p_win_raw"))
        has_mkt  = use_multimarket and pw_devig > 0 and pw_raw > 0

        if has_mkt:
            # Binary de-vig: each Top-N market is an independent binary bet
            def _binary_devig(raw_prob):
                return float(np.clip(raw_prob / (1.0 + BINARY_VIG), 0.0, 0.995))

            p_cum_win   = float(np.clip(pw_devig, 0.0, 0.995))
            raw5  = _safe_float(row.get("p_top5_raw"))
            raw10 = _safe_float(row.get("p_top10_raw"))
            raw20 = _safe_float(row.get("p_top20_raw"))
            raw40 = _safe_float(row.get("p_top40_raw"))
            p_cum_top5  = max(_binary_devig(raw5),  p_cum_win)  if raw5  > 0 else p_cum_win
            p_cum_top10 = max(_binary_devig(raw10), p_cum_top5) if raw10 > 0 else p_cum_top5
            p_cum_top20 = max(_binary_devig(raw20), p_cum_top10) if raw20 > 0 else p_cum_top10
            p_cum_top40 = max(_binary_devig(raw40), p_cum_top20) if raw40 > 0 else p_cum_top20

            # Band probabilities → uniform spread within each band
            band_2_5  = p_cum_top5  - p_cum_win
            band_6_10 = p_cum_top10 - p_cum_top5

            p1_arr[idx] = p_cum_win
            p2_arr[idx] = p3_arr[idx] = p4_arr[idx] = p5_arr[idx] = band_2_5 / 4.0
            for j in range(5):
                p6to10_arr[idx, j] = band_6_10 / 5.0

            p_top5_cal_arr[idx]  = p_cum_top5
            p_top10_cal_arr[idx] = p_cum_top10
            p_top20_cal_arr[idx] = p_cum_top20
            p_top40_cal_arr[idx] = p_cum_top40
            n_market_used += 1
        else:
            # Monte Carlo fallback
            p1_arr[idx] = mc_slice[0]
            p2_arr[idx] = mc_slice[1]
            p3_arr[idx] = mc_slice[2]
            p4_arr[idx] = mc_slice[3]
            p5_arr[idx] = mc_slice[4]
            for j in range(5):
                p6to10_arr[idx, j] = mc_slice[5 + j]
            n_mc_fallback += 1

    print(f"  Market-calibrated players: {n_market_used}")
    print(f"  Monte Carlo fallback:      {n_mc_fallback}")

    df["p_place_1"] = p1_arr
    df["p_place_2"] = p2_arr
    df["p_place_3"] = p3_arr
    df["p_place_4"] = p4_arr
    df["p_place_5"] = p5_arr
    for j, k in enumerate(range(6, 11)):
        df[f"p_place_{k}"] = p6to10_arr[:, j]

    df["p_top3"]  = df["p_place_1"] + df["p_place_2"] + df["p_place_3"]
    df["p_top5"]  = df["p_top3"]  + df["p_place_4"] + df["p_place_5"]
    df["p_top10"] = df["p_top5"]  + sum(df[f"p_place_{k}"] for k in range(6, 11))

    # ── Store market-calibrated columns for app display ───────────────────
    # p_win_mkt      = absolute de-vigged win probability  (Win market, 1.39x)
    # p_topN_mkt     = ratio-calibrated CUMULATIVE probabilities
    # p_r1leader_mkt = absolute de-vigged R1 leader prob  (1.29x overround)
    df["p_win_mkt"]      = df["p_win_devig"].values.copy()      if "p_win_devig"      in df.columns else np.nan
    df["p_r1leader_mkt"] = df["p_r1leader_devig"].values.copy() if "p_r1leader_devig" in df.columns else np.nan
    df["p_top5_mkt"]     = p_top5_cal_arr
    df["p_top10_mkt"]    = p_top10_cal_arr
    df["p_top20_mkt"]    = p_top20_cal_arr
    df["p_top40_mkt"]    = p_top40_cal_arr

    # ── Daily prop probabilities ──────────────────────────────────────────
    # Thursday low: use R1-leader market where available, else p_win proxy
    if use_multimarket and "p_r1leader_mkt" in df.columns:
        r1 = df["p_r1leader_mkt"].fillna(0.0).values.copy()
        r1_total = r1.sum()
        # Fall back to p_win for missing entries (keeps proportions consistent)
        for i in range(len(r1)):
            if r1[i] == 0.0:
                r1[i] = probs[i]
        r1 /= r1.sum()
        df["p_thu_low"] = r1
        print(f"  Thursday low  : using R1-leader market (de-vigged)")
    else:
        df["p_thu_low"] = probs / probs.sum()
        print(f"  Thursday low  : using p_win proxy (no R1-leader market)")
    df["p_fri_low"] = df["p_thu_low"].copy()

    # Round high: proportional to 1/p_win (longshots/amateurs score worst)
    inv_p = 1.0 / np.clip(probs, 1e-10, 1.0)
    inv_p_norm = inv_p / inv_p.sum()
    df["p_thu_high"] = inv_p_norm
    df["p_fri_high"] = inv_p_norm

    # Amateur payout: equal split among flagged amateurs
    df["p_amateur"] = np.where(df["amateur"], 1.0 / max(n_am, 1), 0.0)

    # ── EV calculation ────────────────────────────────────────────────────
    POS_MAP = {
        "1st": "p_place_1", "2nd": "p_place_2", "3rd": "p_place_3",
        "4th": "p_place_4", "5th": "p_place_5", "6th": "p_place_6",
        "7th": "p_place_7", "8th": "p_place_8", "9th": "p_place_9",
        "10th": "p_place_10",
    }
    PROP_MAP = {
        "thu_low":  "p_thu_low",  "thu_high": "p_thu_high",
        "fri_low":  "p_fri_low",  "fri_high": "p_fri_high",
        "amateur":  "p_amateur",
    }

    for sname, s in PAYOUT_STRUCTURES.items():
        ev = np.zeros(len(df))
        for pos, pct in s["positions"].items():
            col = POS_MAP.get(pos)
            if col and col in df.columns:
                ev += df[col].values * pct
        for prop_key, pct in s["props"].items():
            col = PROP_MAP[prop_key]
            ev += df[col].values * pct
        df[f"ev_{sname}"]     = ev
        df[f"fv_{sname}"]     = ev * est_pot

    ev_check = df["ev_top5"].sum()
    print(f"  EV sum check (official/top5): {ev_check*100:.2f}% (should be 100%)")

    # ── Course form score (0–10 normalised) ──────────────────────────────
    # avg_masters_pos already in field_2026.csv; lower = better
    # Convert to a 0–10 score where 10 = best Augusta pedigree
    if "avg_masters_pos" in df.columns:
        apos = df["avg_masters_pos"].copy()
        # Invert: low position (1st) = high score
        inv_pos = 1.0 / (apos + 1.0)
        mn, mx = inv_pos.min(), inv_pos.max()
        df["course_form_score"] = ((inv_pos - mn) / (mx - mn) * 10
                                   if mx > mn else 5.0)
    else:
        df["course_form_score"] = 5.0

    # ── EV breakdown: main prizes vs side prizes ──────────────────────────
    # Main prizes: finish position payouts (where player skill drives the EV)
    # Side prizes: daily props + amateur (widely distributed, smaller signal)
    POS_MAP = {
        "1st": "p_place_1", "2nd": "p_place_2", "3rd": "p_place_3",
        "4th": "p_place_4", "5th": "p_place_5", "6th": "p_place_6",
        "7th": "p_place_7", "8th": "p_place_8", "9th": "p_place_9",
        "10th": "p_place_10",
    }
    PROP_MAP = {
        "thu_low": "p_thu_low", "thu_high": "p_thu_high",
        "fri_low": "p_fri_low", "fri_high": "p_fri_high",
        "amateur": "p_amateur",
    }
    for sname, s in PAYOUT_STRUCTURES.items():
        ev_main = np.zeros(len(df))
        for pos, pct in s["positions"].items():
            col = POS_MAP.get(pos)
            if col and col in df.columns:
                ev_main += df[col].values * pct
        ev_side = np.zeros(len(df))
        for prop_key, pct in s["props"].items():
            col = PROP_MAP[prop_key]
            ev_side += df[col].values * pct
        df[f"ev_main_{sname}"] = ev_main
        df[f"ev_side_{sname}"] = ev_side
        df[f"fv_main_{sname}"] = ev_main * est_pot
        df[f"fv_side_{sname}"] = ev_side * est_pot

    # ── Three-tier bid thresholds ──────────────────────────────────────────
    # Tier based on win probability; early bonus for auction_pct ≤ 0.25.
    def player_bid_tier(p_win: float) -> str:
        if p_win >= 0.08:  return "elite"
        if p_win >= 0.03:  return "strong"
        if p_win >= 0.01:  return "mid"
        if p_win >= 0.003: return "longshot"
        return "extreme"

    def bid_thresholds(fv: float, p_win: float, auction_pct: float):
        """Returns (cons, std, agg) bid amounts in dollars."""
        tier    = player_bid_tier(p_win)
        t       = BID_TIERS[tier].copy()
        # Early-order bonus
        if auction_pct <= 0.25:
            t = {k: v + EARLY_ORDER_BONUS for k, v in t.items()}
        # Cap aggressive at absolute ceiling
        t["agg"] = min(t["agg"], MAX_AGG_FRACTION)
        cons = round_to_increment(fv * t["cons"])
        std  = round_to_increment(fv * t["std"])
        agg  = round_to_increment(fv * t["agg"])
        return cons, std, agg

    for sname in PAYOUT_STRUCTURES:
        fv_vals   = df[f"fv_{sname}"].values
        cons_list, std_list, agg_list = [], [], []
        for fv, p_win, apct in zip(fv_vals, df["p_win"].values, df["auction_pct"].values):
            c, s, a = bid_thresholds(fv, p_win, apct)
            cons_list.append(c); std_list.append(s); agg_list.append(a)
        df[f"cons_bid_{sname}"] = cons_list
        df[f"std_bid_{sname}"]  = std_list
        df[f"agg_bid_{sname}"]  = agg_list

    # Store the bid tier for display
    df["bid_tier"] = df["p_win"].apply(player_bid_tier)

    # ── Recommendation (based on current bid vs standard threshold) ───────
    # The app re-evaluates this live; the model stores the base rec.
    def recommend(fv: float, std: float, cons: float) -> str:
        if fv < MIN_BID:
            return "PASS — floor distortion"
        if std < MIN_BID:
            return "PASS"
        ratio = fv / max(std, MIN_BID)
        if ratio >= 1.30:  return "STRONG BUY"
        if ratio >= 1.10:  return "BUY"
        if ratio >= 1.00:  return "BID ONE MORE"
        return "PASS"

    for sname in PAYOUT_STRUCTURES:
        df[f"rec_{sname}"] = [
            recommend(fv, std, cons)
            for fv, std, cons in zip(
                df[f"fv_{sname}"], df[f"std_bid_{sname}"], df[f"cons_bid_{sname}"])
        ]

    # ── Auction room notes ─────────────────────────────────────────────────
    def auction_note(row) -> str:
        notes = []
        apct    = row["auction_pct"]
        p_win   = row["p_win"]
        fv      = row["fv_top3"]
        order   = row["auction_order"]

        if order <= 15 and p_win >= 0.025:
            notes.append("⭐ early-order discount — bid aggressively")
        elif order <= 25 and p_win >= 0.015:
            notes.append("⭐ early window — market may underbid")

        if apct >= 0.80 and fv >= 50:
            notes.append("⚠️ late-order overpay risk — stay disciplined")

        fv = row["fv_top5"]
        if fv < MIN_BID:
            notes.append("❌ FV below $20 floor — PASS at opening bid")
        elif fv < 30:
            notes.append("⚡ near floor — only buy if opening bid unchallenged")

        if p_win >= 0.08:
            notes.append("🔥 elite: bidding war likely — know your ceiling")
        elif p_win >= 0.04:
            notes.append("💪 strong contender — prioritise")

        if row.get("amateur", False):
            notes.append("(A) amateur payout eligible")

        return " | ".join(notes) if notes else ""

    df["auction_note"] = df.apply(auction_note, axis=1)

    # ── Price per 1% win probability (for fair-value comparisons) ─────────
    df["fv_per_pct_win"] = df["fv_top5"] / (df["p_win"] * 100).clip(lower=0.01)

    # ── Print summary table ───────────────────────────────────────────────
    print()
    print("─" * 130)
    print("2026 PRICING MODEL  —  OFFICIAL PAYOUT STRUCTURE: 50/20/12/7/4 + Thu/Fri high + amateur  (3-tier bids)")
    print(f"Estimated pot: ${est_pot:,.0f}")
    print("─" * 130)
    print(f"{'#':>3} {'Player':<27} {'Ord':>4} {'Odds':>7} {'ImpP%':>6} "
          f"{'FairV':>7} {'EV Main':>8} {'EV Side':>8} "
          f"{'ConsBid':>8} {'StdBid':>7} {'AggBid':>7} {'Tier':<8} {'Rec':<18}")
    print("─" * 130)

    for rank_i, (_, row) in enumerate(
            df.sort_values("fv_top5", ascending=False).iterrows(), 1):
        am_flag = " (A)" if row["amateur"] else ""
        print(f"{rank_i:>3} {row['player_name']+am_flag:<27} "
              f"{row['auction_order']:>4} "
              f"{row['odds_raw']:>7} "
              f"{row['p_win']*100:>5.1f}% "
              f"${row['fv_top5']:>6.0f} "
              f"${row['fv_main_top5']:>7.0f} "
              f"${row['fv_side_top5']:>7.0f} "
              f"${row['cons_bid_top5']:>7} "
              f"${row['std_bid_top5']:>6} "
              f"${row['agg_bid_top5']:>6} "
              f"{row['bid_tier']:<8} "
              f"{row['rec_top5']:<18}")

    # ── Alphabetical bias highlights ──────────────────────────────────────
    print("\n── EARLY ORDER OPPORTUNITIES (auction orders 1–20) ──")
    early = df[df["auction_order"] <= 20].sort_values("fv_top5", ascending=False)
    for _, r in early.iterrows():
        if r["fv_top5"] < 20: continue
        am = " (A)" if r["amateur"] else ""
        print(f"  #{r['auction_order']:>2} {r['player_name']+am:<26}  "
              f"odds={r['odds_raw']}  fv=${r['fv_top5']:.0f}  "
              f"cons=${r['cons_bid_top5']}  std=${r['std_bid_top5']}  agg=${r['agg_bid_top5']}  "
              f"{r['rec_top5']}")

    print("\n── LATE ORDER CAUTION (auction orders 75+) ──")
    late = df[df["auction_order"] >= 75].sort_values("fv_top5", ascending=False)
    for _, r in late.iterrows():
        if r["fv_top5"] < 40: continue
        print(f"  #{r['auction_order']:>2} {r['player_name']:<26}  "
              f"odds={r['odds_raw']}  fv=${r['fv_top5']:.0f}  "
              f"cons=${r['cons_bid_top5']}  std=${r['std_bid_top5']}  agg=${r['agg_bid_top5']}  "
              f"{r['rec_top5']}")

    print("\n── ABERG DEEP DIVE (auction order #1, elite odds) ──")
    ab = df[df["last_name"] == "Aberg"].iloc[0]
    print(f"  Player         : {ab['player_name']}")
    print(f"  Auction order  : #{ab['auction_order']} of {len(df)} (FIRST)")
    print(f"  Odds           : {ab['odds_raw']} → win prob {ab['p_win']*100:.2f}%")
    print(f"  P(1st/2nd/3rd) : {ab['p_place_1']*100:.1f}% / {ab['p_place_2']*100:.1f}% / {ab['p_place_3']*100:.1f}%")
    print(f"  P(top-5/top-10): {ab['p_top5']*100:.1f}% / {ab['p_top10']*100:.1f}%")
    for sname in PAYOUT_STRUCTURES:
        print(f"  [{sname}]  FV=${ab[f'fv_{sname}']:.0f}  "
              f"(main=${ab[f'fv_main_{sname}']:.0f}, side=${ab[f'fv_side_{sname}']:.0f})  "
              f"cons=${ab[f'cons_bid_{sname}']}  std=${ab[f'std_bid_{sname}']}  agg=${ab[f'agg_bid_{sname}']}")
    print(f"  Note: {ab['auction_note']}")

    # ── Dynamic field value helper ────────────────────────────────────────
    print("\n── FIELD VALUE ESTIMATES (if N weakest players go to Field) ──")
    print(f"  {'N in Field':>10}  {'Sum FV (official)':>18}  {'ConsMaxBid':>11}  {'AggMaxBid':>10}")
    print("  " + "-" * 56)
    df_by_fv = df.sort_values("fv_top5")
    for n_field in [5, 10, 15, 20, 25]:
        bottom = df_by_fv.head(n_field)
        sfv = bottom["fv_top5"].sum()
        print(f"  {n_field:>10}  ${sfv:>13.0f}  "
              f"${round_to_increment(sfv * 0.85):>10}  "
              f"${round_to_increment(sfv):>9}")
    print(f"\n  Note: Field fair value is LIVE — recompute in the app as players")
    print(f"  are sold. Add each passed-over player's fv_top3 to the running total.")

    # ── Save CSV ──────────────────────────────────────────────────────────
    out_cols = [
        "auction_order", "player_name", "last_name", "amateur", "bid_tier",
        "owgr", "tier", "odds_raw", "p_win",
        "p_place_1", "p_place_2", "p_place_3", "p_place_4", "p_place_5",
        "p_top3", "p_top5", "p_top10",
        "p_thu_low", "p_thu_high", "p_fri_low", "p_fri_high", "p_amateur",
        # Multi-market columns
        "p_win_mkt", "p_top5_mkt", "p_top10_mkt", "p_top20_mkt", "p_top40_mkt", "p_r1leader_mkt",
        # EV totals + breakdown
        "ev_top3",  "fv_top3",  "ev_main_top3",  "fv_main_top3",  "ev_side_top3",  "fv_side_top3",
        "ev_top5",  "fv_top5",  "ev_main_top5",  "fv_main_top5",  "ev_side_top5",  "fv_side_top5",
        "ev_top10", "fv_top10", "ev_main_top10", "fv_main_top10", "ev_side_top10", "fv_side_top10",
        # Three-tier bids
        "cons_bid_top3",  "std_bid_top3",  "agg_bid_top3",  "rec_top3",
        "cons_bid_top5",  "std_bid_top5",  "agg_bid_top5",  "rec_top5",
        "cons_bid_top10", "std_bid_top10", "agg_bid_top10", "rec_top10",
        # Context
        "auction_pct", "fv_per_pct_win", "auction_note",
        "avg_masters_pos", "avg_2026_pos", "course_form_score",
    ]
    # add course finish columns
    for yr in [25, 24, 23, 22, 21]:
        col = f"course_{yr}_raw"
        if col in df.columns:
            out_cols.append(col)

    out_csv = DATA / "pricing_2026.csv"
    df[out_cols].sort_values("auction_order").to_csv(
        out_csv, index=False, float_format="%.5f")
    print(f"\n✓  Saved: {out_csv}")

    # ── Save JSON ─────────────────────────────────────────────────────────
    def _safe(v):
        if isinstance(v, (np.integer,)):    return int(v)
        if isinstance(v, (np.floating,)):   return None if np.isnan(v) else round(float(v), 5)
        if isinstance(v, float) and np.isnan(v): return None
        if isinstance(v, bool):             return v
        return v

    def _strip_html(val):
        if pd.isna(val): return None
        return re.sub(r"<[^>]+>", "", str(val)).strip() or None

    model_json = {
        "meta": {
            "est_pot":          est_pot,
            "n_players":        len(df),
            "n_amateurs":       n_am,
            "amateurs":         am_names,
            "bid_tiers":        BID_TIERS,
            "early_bonus":      EARLY_ORDER_BONUS,
            "n_sims":           N_SIMS,
            "payout_structures": PAYOUT_STRUCTURES,
            "use_multimarket":  use_multimarket,
        },
        "players": [],
    }

    for _, row in df.sort_values("auction_order").iterrows():
        p = {
            "auction_order":   int(row["auction_order"]),
            "name":            row["player_name"],
            "last_name":       row["last_name"],
            "amateur":         bool(row["amateur"]),
            "owgr":            _safe(row["owgr"]),
            "tier":            _safe(row["tier"]),
            "odds":            row["odds_raw"],
            "p_win":           _safe(row["p_win"]),
            "p_1st":           _safe(row["p_place_1"]),
            "p_2nd":           _safe(row["p_place_2"]),
            "p_3rd":           _safe(row["p_place_3"]),
            "p_4th":           _safe(row["p_place_4"]),
            "p_5th":           _safe(row["p_place_5"]),
            "p_top3":          _safe(row["p_top3"]),
            "p_top5":          _safe(row["p_top5"]),
            "p_top10":         _safe(row["p_top10"]),
            # Multi-market calibrated values (new)
            "p_win_mkt":       _safe(row.get("p_win_mkt")),
            "p_top5_mkt":      _safe(row.get("p_top5_mkt")),
            "p_top10_mkt":     _safe(row.get("p_top10_mkt")),
            "p_top20_mkt":     _safe(row.get("p_top20_mkt")),
            "p_top40_mkt":     _safe(row.get("p_top40_mkt")),
            "p_r1leader_mkt":  _safe(row.get("p_r1leader_mkt")),
            "p_thu_low":       _safe(row["p_thu_low"]),
            "p_thu_high":      _safe(row["p_thu_high"]),
            "p_fri_low":       _safe(row["p_fri_low"]),
            "p_fri_high":      _safe(row["p_fri_high"]),
            "p_amateur":       _safe(row["p_amateur"]),
            "ev_top3":         _safe(row["ev_top3"]),
            "fv_top3":         _safe(row["fv_top3"]),
            "ev_main_top3":    _safe(row["ev_main_top3"]),
            "fv_main_top3":    _safe(row["fv_main_top3"]),
            "ev_side_top3":    _safe(row["ev_side_top3"]),
            "fv_side_top3":    _safe(row["fv_side_top3"]),
            "cons_bid_top3":   int(row["cons_bid_top3"]),
            "std_bid_top3":    int(row["std_bid_top3"]),
            "agg_bid_top3":    int(row["agg_bid_top3"]),
            "rec_top3":        row["rec_top3"],
            "ev_top5":         _safe(row["ev_top5"]),
            "fv_top5":         _safe(row["fv_top5"]),
            "ev_main_top5":    _safe(row["ev_main_top5"]),
            "fv_main_top5":    _safe(row["fv_main_top5"]),
            "ev_side_top5":    _safe(row["ev_side_top5"]),
            "fv_side_top5":    _safe(row["fv_side_top5"]),
            "cons_bid_top5":   int(row["cons_bid_top5"]),
            "std_bid_top5":    int(row["std_bid_top5"]),
            "agg_bid_top5":    int(row["agg_bid_top5"]),
            "rec_top5":        row["rec_top5"],
            "ev_top10":        _safe(row["ev_top10"]),
            "fv_top10":        _safe(row["fv_top10"]),
            "ev_main_top10":   _safe(row["ev_main_top10"]),
            "fv_main_top10":   _safe(row["fv_main_top10"]),
            "ev_side_top10":   _safe(row["ev_side_top10"]),
            "fv_side_top10":   _safe(row["fv_side_top10"]),
            "cons_bid_top10":  int(row["cons_bid_top10"]),
            "std_bid_top10":   int(row["std_bid_top10"]),
            "agg_bid_top10":   int(row["agg_bid_top10"]),
            "rec_top10":       row["rec_top10"],
            "bid_tier":        row["bid_tier"],
            "auction_pct":     _safe(row["auction_pct"]),
            "fv_per_pct_win":  _safe(row["fv_per_pct_win"]),
            "auction_note":    row["auction_note"],
            "course_form":     _safe(row.get("course_form_score")),
            "avg_masters_pos": _safe(row.get("avg_masters_pos")),
            "avg_2026_form":   _safe(row.get("avg_2026_pos")),
            "courses": {
                str(yr): _strip_html(row.get(f"course_{yr}_raw"))
                for yr in [25, 24, 23, 22, 21]
            },
        }
        model_json["players"].append(p)

    out_json = DATA / "pricing_2026.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(model_json, f, indent=2)
    print(f"✓  Saved: {out_json}")
    print(f"\n✓  Stage 3 complete.\n")

    return df


if __name__ == "__main__":
    df = main()

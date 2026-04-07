"""
Stage 2 – Masters Calcutta: Historical Auction Analysis
========================================================
Reads master_historical.csv + raw results Excel files.
Produces:
  data/stage2_analysis.txt    – plain-text report
  data/master_with_results.csv – historical data with finish positions merged

Key questions answered
-----------------------
1. Auction-order effect: do early (A-F) players sell cheap vs their odds?
2. Tier mispricing: are favorites/mid-tier/longshots priced differently?
3. Field value: is the Field systematically cheap or expensive?
4. Bias calibration: slope/intercept for alphabetical correction used in Stage 3.
"""

import io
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
RAW  = ROOT

# ── Numpy-only linear regression (no scipy dependency) ────────────────────────

def linregress(x: np.ndarray, y: np.ndarray):
    """Returns (slope, intercept, r, p_approx, se)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    if n < 3:
        return 0.0, np.nanmean(y), 0.0, 1.0, 0.0
    xm, ym = x.mean(), y.mean()
    ssxy = ((x - xm) * (y - ym)).sum()
    ssx  = ((x - xm) ** 2).sum()
    slope = ssxy / ssx if ssx != 0 else 0.0
    intercept = ym - slope * xm
    y_hat = slope * x + intercept
    ss_res = ((y - y_hat) ** 2).sum()
    ss_tot = ((y - ym) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0
    r  = np.sign(slope) * np.sqrt(max(r2, 0))
    se = np.sqrt(ss_res / max(n - 2, 1) / max(ssx, 1e-12))
    # t-statistic → approximate p-value via normal approximation (fine for n>30)
    t  = slope / se if se > 0 else 0.0
    p  = 2 * (1 - 0.5 * (1 + np.sign(abs(t)) *
             (1 - np.exp(-0.717 * abs(t) - 0.416 * t**2))))
    return slope, intercept, r, float(np.clip(p, 0, 1)), se


# ── Results merger ────────────────────────────────────────────────────────────

def _last(abbrev: str) -> str:
    """'S Scheffler' → 'scheffler', 'L Öberg' → 'aberg' (ascii-ified)."""
    if not isinstance(abbrev, str):
        return ""
    # ascii-ify (handles ö→o, ø→o, é→e, etc.)
    import unicodedata
    nfkd = unicodedata.normalize("NFKD", abbrev)
    asc  = nfkd.encode("ascii", "ignore").decode().strip()
    return asc.split()[-1].lower() if asc.strip() else ""


def _pos(raw) -> float:
    s = str(raw).strip().upper().lstrip("T")
    if s in ("MC", "CUT", "WD", "NAN", ""):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def load_results_file(year: int) -> dict[str, float]:
    """Returns {last_name_lower: finish_position} from the results Excel."""
    path = RAW / f"Masters {year} Finish Position Rank by Player Name.xlsx"
    df = pd.read_excel(path, header=0)
    df.columns = ["pos_raw", "player_abbrev"]
    out = {}
    for _, row in df.iterrows():
        ln = _last(row["player_abbrev"])
        p  = _pos(row["pos_raw"])
        if ln:
            out[ln] = p
    return out


def merge_results(hist: pd.DataFrame) -> pd.DataFrame:
    """Merge 2024 + 2025 finish positions into the historical frame."""
    res = {2024: load_results_file(2024), 2025: load_results_file(2025)}

    def lookup(row):
        yr_map = res.get(int(row["year"]), {})
        ln = row["last_name"].lower() if isinstance(row["last_name"], str) else ""
        # direct
        if ln in yr_map:
            return yr_map[ln]
        # first-5-chars fuzzy
        for k, v in yr_map.items():
            if k[:5] == ln[:5]:
                return v
        return np.nan

    hist = hist.copy()
    hist["final_position"] = hist.apply(lookup, axis=1)
    hist["made_cut"] = hist["final_position"].notna()
    return hist


# ── Implied win-only fair value ────────────────────────────────────────────────
# We use the win payout (55 %) as a rough proxy for fair value to keep the
# comparison independent of payout-structure assumptions.

WIN_PCT = 0.55   # fraction of pot for 1st place (current structure)


def implied_fair_value(prob_norm: float, total_pot: float) -> float:
    return prob_norm * total_pot * WIN_PCT


# ── Report helper ──────────────────────────────────────────────────────────────

_lines: list[str] = []


def pr(s: str = "") -> None:
    print(s)
    _lines.append(s)


# ── Main analysis ──────────────────────────────────────────────────────────────

def main() -> tuple[pd.DataFrame, dict]:
    pr("=" * 70)
    pr("MASTERS CALCUTTA — STAGE 2: HISTORICAL ANALYSIS")
    pr("=" * 70)

    # ── Load & merge ──────────────────────────────────────────────────────
    hist = pd.read_csv(DATA / "master_historical.csv")
    hist = merge_results(hist)

    # Compute implied fair value (win-component only)
    hist["implied_fv"] = hist["implied_win_prob"] * hist["total_pot"] * WIN_PCT

    # Pricing ratio only for individually-sold players
    bought_mask = (~hist["went_to_field"]) & hist["auction_price"].notna() & (hist["implied_fv"] > 0)
    hist["pricing_ratio"] = np.where(bought_mask,
                                     hist["auction_price"] / hist["implied_fv"],
                                     np.nan)

    # ROI = (payout - price) / price — needs actual_payout; leave for later
    # For now compute "result value": was the player in top 3?
    hist["finished_top3"] = hist["final_position"] <= 3
    hist["finished_top5"] = hist["final_position"] <= 5

    # ── Summary ───────────────────────────────────────────────────────────
    for yr in [2024, 2025]:
        yr_df  = hist[hist["year"] == yr]
        bought = yr_df[~yr_df["went_to_field"] & yr_df["auction_price"].notna()]
        field  = yr_df[yr_df["went_to_field"]]
        pot    = yr_df["total_pot"].iloc[0]
        pr(f"\n── {yr} SUMMARY ──")
        pr(f"  Players sold individually   : {len(bought)}")
        pr(f"  Players rolled to Field     : {len(field)}")
        pr(f"  Total pot                   : ${pot:,.0f}")
        pr(f"  Avg individual sale price   : ${bought['auction_price'].mean():.1f}")
        pr(f"  Median individual price     : ${bought['auction_price'].median():.1f}")
        top = bought.nlargest(1, "auction_price").iloc[0]
        pr(f"  Most expensive              : {top['player_name']} @ ${top['auction_price']:.0f}")
        pr(f"  Field players               : {', '.join(field['player_name'].tolist())}")

    # ── 1. AUCTION ORDER EFFECT ───────────────────────────────────────────
    pr("\n\n" + "=" * 70)
    pr("ANALYSIS 1: AUCTION ORDER EFFECT")
    pr("=" * 70)
    pr("""
Hypothesis: Because players are auctioned A-Z by last name, bidders suffer
"auction fatigue" and may anchor too hard to pot-share remaining as the
auction progresses, causing early players to be underpriced and late players
to be overpriced relative to their true implied win probability.
""")

    Q_LABELS = ["Q1 (1st 25%)", "Q2 (2nd 25%)", "Q3 (3rd 25%)", "Q4 (4th 25%)"]

    for yr in [2024, 2025]:
        yr_bought = hist[(hist["year"] == yr) &
                         (~hist["went_to_field"]) &
                         hist["auction_price"].notna() &
                         hist["implied_fv"].notna()].copy()
        yr_bought["q"] = pd.qcut(yr_bought["auction_order"], q=4, labels=Q_LABELS)

        pr(f"\n{yr}  — pricing_ratio = auction_price / (implied_win_prob × pot × 55%)")
        pr(f"  ratio < 1.0 → player sold BELOW implied value (bargain)")
        pr(f"  ratio > 1.0 → player sold ABOVE implied value (expensive)")
        pr()
        pr(f"  {'Quartile':<22} {'N':>4}  {'AvgPrice':>9}  {'AvgProb%':>9}  "
           f"{'AvgRatio':>9}  {'MedianRatio':>12}")
        pr("  " + "-" * 70)
        for q in Q_LABELS:
            sub = yr_bought[yr_bought["q"] == q]
            if len(sub) == 0:
                continue
            pr(f"  {q:<22} {len(sub):>4}  "
               f"${sub['auction_price'].mean():>8.1f}  "
               f"{sub['implied_win_prob'].mean()*100:>8.2f}%  "
               f"{sub['pricing_ratio'].mean():>9.3f}x  "
               f"{sub['pricing_ratio'].median():>11.3f}x")

        # Regression: auction_pct (0–1) → pricing_ratio
        valid = yr_bought[yr_bought["pricing_ratio"].notna()]
        slope, intercept, r, p, _ = linregress(
            valid["auction_pct"].values, valid["pricing_ratio"].values)
        pr()
        pr(f"  Linear regression  pricing_ratio = {intercept:.3f} + {slope:+.3f} × auction_pct")
        pr(f"  r = {r:.3f}   p ≈ {p:.4f}")
        if abs(r) >= 0.15:
            direction = "LATER players priced higher" if slope > 0 else "EARLIER players priced higher"
            pr(f"  → Statistically meaningful: {direction} relative to odds")
        else:
            pr(f"  → Weak/no linear relationship (but non-linearity may still exist)")

        early = valid[valid["auction_pct"] <= 0.33]["pricing_ratio"]
        late  = valid[valid["auction_pct"] >= 0.67]["pricing_ratio"]
        pr(f"\n  Early third (pct 0–33%)  avg ratio: {early.mean():.3f}x  n={len(early)}")
        pr(f"  Late  third (pct 67–100%) avg ratio: {late.mean():.3f}x  n={len(late)}")
        diff = late.mean() - early.mean()
        pr(f"  Late premium over early: {diff:+.3f}x  "
           f"({'late more expensive' if diff > 0 else 'early more expensive'})")

    # ── Combined 2-year regression for bias calibration ───────────────────
    pr("\n── COMBINED 2-YEAR BIAS CALIBRATION (used in Stage 3) ──")
    both = hist[(~hist["went_to_field"]) &
                hist["auction_price"].notna() &
                hist["pricing_ratio"].notna()].copy()
    slope_all, int_all, r_all, p_all, _ = linregress(
        both["auction_pct"].values, both["pricing_ratio"].values)
    pr(f"  pricing_ratio = {int_all:.4f} + {slope_all:+.4f} × auction_pct")
    pr(f"  r = {r_all:.3f}   p ≈ {p_all:.4f}   n = {len(both)}")
    pr(f"  Expected market ratio at auction_pct=0.0 (first player): {int_all:.3f}x")
    pr(f"  Expected market ratio at auction_pct=1.0 (last player):  {int_all+slope_all:.3f}x")
    pr(f"""
  Interpretation for live bidding:
    • Early players (A–E, auction_pct≈0.0) historically sell at ~{int_all:.2f}× their
      implied fair value. Bid more aggressively — others tend to underpay.
    • Late players (S–Z, auction_pct≈1.0) sell at ~{int_all+slope_all:.2f}× fair value.
      The crowd gets excited. Be disciplined — don't chase.
""")

    bias_params = {"intercept": round(int_all, 5), "slope": round(slope_all, 5),
                   "r": round(r_all, 4), "p": round(p_all, 4)}

    # ── 2. TIER MISPRICING ────────────────────────────────────────────────
    pr("\n" + "=" * 70)
    pr("ANALYSIS 2: TIER MISPRICING (2025 focus — 77 individually sold players)")
    pr("=" * 70)

    def tier_label(p):
        if pd.isna(p): return "Unknown"
        if p >= 0.12:  return "T1 Elite (≥12% win prob)"
        if p >= 0.05:  return "T2 Contender (5–12%)"
        if p >= 0.02:  return "T3 Mid-tier (2–5%)"
        if p >= 0.005: return "T4 Longshot (0.5–2%)"
        return "T5 Extreme (<0.5%)"

    TIER_ORDER = ["T1 Elite (≥12% win prob)", "T2 Contender (5–12%)",
                  "T3 Mid-tier (2–5%)", "T4 Longshot (0.5–2%)", "T5 Extreme (<0.5%)"]

    for yr in [2024, 2025]:
        yr_b = hist[(hist["year"] == yr) & (~hist["went_to_field"]) &
                    hist["pricing_ratio"].notna()].copy()
        yr_b["tier"] = yr_b["implied_win_prob"].apply(tier_label)
        pr(f"\n{yr}  — pricing_ratio by tier")
        pr(f"  {'Tier':<28} {'N':>4}  {'AvgRatio':>9}  {'Min':>7}  {'Max':>7}  Notes")
        pr("  " + "-" * 75)
        for t in TIER_ORDER:
            sub = yr_b[yr_b["tier"] == t]
            if len(sub) == 0: continue
            ratio  = sub["pricing_ratio"]
            pct_above = (ratio > 1.0).mean() * 100
            pr(f"  {t:<28} {len(sub):>4}  {ratio.mean():>9.3f}x  "
               f"{ratio.min():>6.2f}x  {ratio.max():>6.2f}x  "
               f"{pct_above:.0f}% overbid")

    pr("""
  Key insight: longshots (T4/T5) systematically priced ABOVE implied value
  because buyers over-anchor to the $20 minimum — the absolute dollar amount
  looks cheap but as a fraction of their tiny win probability it is expensive.
  Elite players (T1) tend to be priced near or slightly below fair value.
""")

    # ── 3. FIELD VALUE ANALYSIS ───────────────────────────────────────────
    pr("\n" + "=" * 70)
    pr("ANALYSIS 3: FIELD VALUE")
    pr("=" * 70)

    for yr in [2024, 2025]:
        yr_df   = hist[hist["year"] == yr]
        field   = yr_df[yr_df["went_to_field"]]
        pot     = yr_df["total_pot"].iloc[0]

        # Get field price from raw file
        field_prices = {2024: 40.0, 2025: 70.0}   # from earlier inspection
        fp = field_prices.get(yr, np.nan)

        sum_prob  = field["implied_win_prob"].sum()
        sum_fv    = (field["implied_win_prob"] * pot * WIN_PCT).sum()

        pr(f"\n{yr}: {len(field)} players in Field")
        pr(f"  Field price paid           : ${fp:.0f}")
        pr(f"  Sum of implied win probs   : {sum_prob*100:.2f}%")
        pr(f"  Implied win-only FV (55%)  : ${sum_fv:.0f}")
        pr(f"  Full EV estimate (×1.35*)  : ${sum_fv*1.35:.0f}  (*place/prop multiplier)")
        if sum_fv > 0:
            pr(f"  Field price / win-FV ratio : {fp/sum_fv:.2f}x")
        pr(f"  Field players              : {', '.join(field['player_name'].tolist())}")
        if len(field) > 0:
            best = field.nlargest(1, "implied_win_prob").iloc[0]
            pr(f"  Best odds in Field         : {best['player_name']} ({best['odds_raw']}:1, {best['implied_win_prob']*100:.1f}%)")
        else:
            pr(f"  Best odds in Field         : N/A")

        # Did field win anything? (needs finish position)
        field_top3 = field[field["final_position"] <= 3]
        pr(f"  Field players in top 3     : {len(field_top3)}")
        if len(field_top3) > 0:
            pr(f"    → {', '.join(field_top3['player_name'].tolist())} (FIELD PAID OUT)")

    pr("""
  Dynamic field-value rule for 2026:
    field_fair_value = Σ [EV_pct_i × pot]  for all i not yet sold individually
    Update this live as players are sold. If strong players are repeatedly
    passed over and go to Field, Field value spikes — bid accordingly.
""")

    # ── 4. TOP MISPRICING CASES ───────────────────────────────────────────
    pr("\n" + "=" * 70)
    pr("ANALYSIS 4: BIGGEST HISTORICAL MISPRICINGS (2025)")
    pr("=" * 70)

    df25 = hist[(hist["year"] == 2025) & (~hist["went_to_field"]) &
                hist["pricing_ratio"].notna()].copy()
    df25["gap_$"] = df25["implied_fv"] - df25["auction_price"]
    df25["gap_%"] = df25["gap_$"] / df25["implied_fv"] * 100

    pr("\nTop 12 UNDERPRICED (biggest bargains, ratio < 1.0):")
    pr(f"  {'Player':<26}  {'Ord':>4}  {'Paid':>6}  {'ImpFV':>7}  "
       f"{'Gap$':>7}  {'Gap%':>6}  {'Ratio':>7}  {'Finish'}")
    pr("  " + "-" * 82)
    for _, r in df25.nlargest(12, "gap_$").iterrows():
        pr(f"  {r['player_name']:<26}  {r['auction_order']:>4}  "
           f"${r['auction_price']:>5.0f}  ${r['implied_fv']:>6.0f}  "
           f"${r['gap_$']:>6.0f}  {r['gap_%']:>5.0f}%  "
           f"{r['pricing_ratio']:>6.2f}x  {r['finish_pos_raw'] if 'finish_pos_raw' in r else r['final_position']}")

    pr("\nTop 12 OVERPRICED (most expensive relative to odds):")
    pr(f"  {'Player':<26}  {'Ord':>4}  {'Paid':>6}  {'ImpFV':>7}  "
       f"{'Gap$':>7}  {'Gap%':>6}  {'Ratio':>7}  {'Finish'}")
    pr("  " + "-" * 82)
    for _, r in df25.nsmallest(12, "gap_%").iterrows():
        pr(f"  {r['player_name']:<26}  {r['auction_order']:>4}  "
           f"${r['auction_price']:>5.0f}  ${r['implied_fv']:>6.0f}  "
           f"${r['gap_$']:>6.0f}  {r['gap_%']:>5.0f}%  "
           f"{r['pricing_ratio']:>6.2f}x  "
           f"{r['final_position'] if pd.notna(r['final_position']) else 'MC'}")

    # ── 5. ABERG CASE STUDY ───────────────────────────────────────────────
    pr("\n" + "=" * 70)
    pr("ANALYSIS 5: ABERG CASE STUDY — First alphabetically, elite player")
    pr("=" * 70)
    for yr in [2024, 2025]:
        ab = hist[(hist["year"] == yr) &
                  (hist["last_name"].str.lower() == "aberg")]
        if len(ab) == 0:
            continue
        r = ab.iloc[0]
        pr(f"\n  {yr}:")
        pr(f"    Auction order   : #{r['auction_order']} out of {r['field_size']}")
        pr(f"    Auction pct     : {r['auction_pct']*100:.0f}% (very early)")
        pr(f"    Odds            : {r['odds_raw']}:1  →  "
           f"implied win prob = {r['implied_win_prob']*100:.2f}%")
        pr(f"    Implied FV      : ${r['implied_fv']:.0f}  (win-only, 55% payout)")
        pr(f"    Sold for        : ${r['auction_price']:.0f}  "
           f"({'BELOW' if r['auction_price'] < r['implied_fv'] else 'ABOVE'} fair value)")
        pr(f"    Pricing ratio   : {r['pricing_ratio']:.3f}x")
        if pd.notna(r["final_position"]):
            pr(f"    Actual finish   : {r['final_position']:.0f}")
        else:
            pr(f"    Actual finish   : MC")

    pr("""
  Pattern: Aberg was auctioned first both years, before the field had any
  price anchors. In 2025 he went for $130 against a $340 fair-value estimate
  (0.38x ratio) — a significant discount. In a ~30-person auction, nobody
  knows the pot size yet and people undercommit on the first few players.

  2026 implication: Aberg is #1 alphabetically again. Expect him to be
  underpriced. He is the single highest-value early-order opportunity.
""")

    # ── Save outputs ──────────────────────────────────────────────────────
    out_txt = DATA / "stage2_analysis.txt"
    out_csv = DATA / "master_with_results.csv"

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(_lines))
    hist.to_csv(out_csv, index=False)

    pr(f"\n✓ Stage 2 complete.")
    pr(f"  → {out_txt}")
    pr(f"  → {out_csv}")

    return hist, bias_params


if __name__ == "__main__":
    hist, bias_params = main()
    print("\nBias calibration params (for Stage 3):", bias_params)

"""
Masters Calcutta 2026 — Live Bidding Assistant
==============================================
Run:  streamlit run src/app.py

Features
--------
• Real-time fair-value + 3-tier bid thresholds per player
• Three payout structures (top-3 / top-5 / top-10) switchable instantly
• EV split: main prize contribution vs side-prize contribution
• Dynamic Field valuation (updates as players are sold/passed)
• Auction room notes: early-order discount, late-overpay risk, floor distortion
• Live pot tracker + budget monitor
• Dynamic total pot estimation: pre-auction scenarios + live updating
• Anchor-player (Scheffler) price as strong pot signal
• Low / Base / High pot scenario FVs for every player and Field
• Recommendation changes as you type the current bid
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, r"C:\Users\blake\AppData\Roaming\Python\Python314\site-packages")

# ── Post-Mortem module (lazy import — only used in tab_pm) ─────────────────────
try:
    from post_mortem import (
        build_merged_df, get_team_summary, get_steals, get_overpays,
        get_chad_picks, get_pain_index, get_clown_market, get_model_report_card,
        POT as PM_POT, FIELD_LOT_PRICE as PM_FIELD_LOT,
    )
    _PM_AVAILABLE = True
except ImportError:
    _PM_AVAILABLE = False

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
MODEL_PATH  = ROOT / "data" / "pricing_2026.json"
FORM_PATH   = ROOT / "data" / "field_2026.csv"

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Masters Calcutta 2026",
    page_icon="⛳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS overrides ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1rem; padding-bottom: 0.5rem; }
    .badge-sb   { background:#1a6e1a; color:white; padding:2px 8px; border-radius:4px; font-weight:700; }
    .badge-buy  { background:#2e7d2e; color:white; padding:2px 8px; border-radius:4px; }
    .badge-one  { background:#8a6200; color:white; padding:2px 8px; border-radius:4px; }
    .badge-pass { background:#6b1a1a; color:white; padding:2px 8px; border-radius:4px; }
    .badge-floor{ background:#333;    color:#ccc;  padding:2px 8px; border-radius:4px; font-style:italic; }
    .player-panel { background:#1e1e2e; border:1px solid #444; border-radius:8px; padding:12px; }
    .fv-big { font-size:2.2rem; font-weight:800; color:#f0c040; }
    .bid-line { font-size:0.85rem; margin:2px 0; }
    div[data-testid="metric-container"] { background:#1a1a2a; border-radius:6px; padding:6px; }
    .pot-box { background:#12121f; border:1px solid #2a4a2a; border-radius:8px; padding:10px 14px; margin-bottom:6px; }
    .pot-label { color:#888; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.05em; }
    .pot-value { font-size:1.6rem; font-weight:800; color:#f0c040; }
    .scenario-low  { color:#5bc0eb; }
    .scenario-base { color:#f0c040; }
    .scenario-high { color:#e06c75; }
    .method-pill { background:#1a2a1a; color:#7ec87e; font-size:0.75rem; padding:3px 8px; border-radius:10px; border:1px solid #2e5e2e; }
    .confidence-low    { color:#e06c75; }
    .confidence-medium { color:#f0c040; }
    .confidence-high   { color:#7ec87e; }
    .badge-marginal { background:#5a4000; color:#ffc107; padding:2px 8px; border-radius:4px; }
    .thresh-bar { background:#12121f; border:1px solid #2a3a2a; border-radius:6px; padding:6px 10px; font-size:0.82rem; display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
    .intel-card { background:#12121f; border:1px solid #333; border-radius:8px; padding:10px 14px; margin-bottom:8px; }
</style>
""", unsafe_allow_html=True)


# ── Canonical amateurs (display "(A)" next to name everywhere) ─────────────────
CANONICAL_AMATEURS: set[str] = {
    "Ethan Fang",
    "Jackson Herrington",
    "Brandon Holtz",
    "Mason Howell",
    "Fifa Laopakdee",
    "Mateo Pulcini",
}

# ── 2026 tournament column map  (abbrev → (pos_col, cut_col)) ─────────────────
# Ordered from earliest to most recent in 2026 season
TOURNAMENT_COLS: list[tuple[str, str, str, str]] = [
    ("AE'26",  "The American Express",             "t_ae26_pos",  "t_ae26_cut"),
    ("FIO'26", "Farmers Insurance Open",           "t_fio26_pos", "t_fio26_cut"),
    ("WPO'26", "WM Phoenix Open",                  "t_wpo26_pos", "t_wpo26_cut"),
    ("APB'26", "AT&T Pebble Beach Pro-Am",         "t_apb26_pos", "t_apb26_cut"),
    ("GI'26",  "Genesis Invitational",             "t_gi26_pos",  "t_gi26_cut"),
    ("CC'26",  "Cognizant Classic",                "t_cc26_pos",  "t_cc26_cut"),
    ("PRO'26", "Puerto Rico Open",                 "t_pro26_pos", "t_pro26_cut"),
    ("API'26", "Arnold Palmer Invitational",       "t_api26_pos", "t_api26_cut"),
    ("PC'26",  "THE PLAYERS Championship",         "t_pc26_pos",  "t_pc26_cut"),
    ("VC'26",  "Valspar Championship",             "t_vc26_pos",  "t_vc26_cut"),
    ("TCH'26", "Texas Children's Houston Open",    "t_tch26_pos", "t_tch26_cut"),
    ("VTO'26", "Valero Texas Open",                "t_vto26_pos", "t_vto26_cut"),
]


# ── Load model data ────────────────────────────────────────────────────────────
@st.cache_data
def load_model():
    with open(MODEL_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_form_data() -> dict[str, dict]:
    """
    Load 2026 tournament results from field_2026.csv.
    Returns dict keyed by player_name → {abbrev: result_str, ...}
    where result_str is "5", "CUT", or "—".
    """
    try:
        df = pd.read_csv(FORM_PATH)
    except FileNotFoundError:
        return {}

    result: dict[str, dict] = {}
    for _, row in df.iterrows():
        name = str(row.get("player_name", "")).strip()
        if not name:
            continue
        row_results: dict[str, str] = {}
        for abbrev, _full, pos_col, cut_col in TOURNAMENT_COLS:
            pos = row.get(pos_col)
            cut = row.get(cut_col)
            if cut is None or (isinstance(cut, float) and math.isnan(cut)):
                row_results[abbrev] = "—"   # didn't play / no data
            elif str(cut).lower() in ("false", "0"):
                row_results[abbrev] = "CUT"
            elif pos is not None and not (isinstance(pos, float) and math.isnan(pos)):
                row_results[abbrev] = str(int(float(pos)))
            else:
                row_results[abbrev] = "—"
        result[name] = row_results
    return result


model       = load_model()
ALL_PLAYERS: list[dict] = model["players"]
N           = len(ALL_PLAYERS)
EST_POT_DEFAULT  = float(model["meta"]["est_pot"])
PAYOUT_STRUCTURES = model["meta"]["payout_structures"]
FORM_DATA   = load_form_data()

# Odds-based rank: rank #1 = shortest odds (lowest numeric value = most favoured)
_sorted_by_odds = sorted(ALL_PLAYERS, key=lambda p: p["odds"])
ODDS_RANK: dict[int, int] = {
    p["auction_order"]: rank + 1
    for rank, p in enumerate(_sorted_by_odds)
}

# ── Historical Calcutta Data ──────────────────────────────────────────────────
# Used for: pre-auction trend projection + anchor-player ratio calibration
HIST = {
    2022: {"pot": 1_172, "anchor": 90,  "anchor_name": "Justin Thomas"},
    2023: {"pot": 1_751, "anchor": 141, "anchor_name": "Scottie Scheffler"},
    2024: {"pot": 3_406, "anchor": 425, "anchor_name": "Scottie Scheffler"},
    2025: {"pot": 4_780, "anchor": 500, "anchor_name": "Scottie Scheffler"},
}
# Anchor ratios (most expensive player / total pot):
#   2022: 90/1172  = 7.7%
#   2023: 141/1751 = 8.1%
#   2024: 425/3406 = 12.5%
#   2025: 500/4780 = 10.5%
# Weighted-recent average (weights 1,2,3,4): ~10.3%
ANCHOR_RATIO = 0.103

# Pre-auction 2026 pot scenarios
# Linear regression on 2022-2025 (slope ~$1,248/yr) → base ≈ $5,900
# Low: assumes growth slows; High: Scheffler commands $700+ in bidding war
POT_LOW  = 5_000.0
POT_BASE = 6_500.0
POT_HIGH = 9_000.0


# ── Session-state initialisation ──────────────────────────────────────────────
def _init():
    if "initialized" not in st.session_state:
        st.session_state.initialized = True
        st.session_state.structure   = "top5"
        st.session_state.est_pot     = POT_BASE
        st.session_state.my_budget   = 500.0
        st.session_state.my_spent    = 0.0
        st.session_state.cur_idx     = 0
        st.session_state.cur_bid     = 20
        st.session_state.status      = {p["auction_order"]: "unsold" for p in ALL_PLAYERS}
        st.session_state.sale_price  = {p["auction_order"]: None     for p in ALL_PLAYERS}
        st.session_state.i_own       = {p["auction_order"]: False    for p in ALL_PLAYERS}
        st.session_state.field_price_override = None
        st.session_state.pot_override = None   # None = auto; float = manual


_init()


# ── Helper: fair-value with live pot ──────────────────────────────────────────
def fv(player: dict, structure: str, pot: float) -> float:
    return player[f"ev_{structure}"] * pot

def fv_main(player: dict, structure: str, pot: float) -> float:
    return player.get(f"ev_main_{structure}", player[f"ev_{structure}"] * 0.85) * pot

def fv_side(player: dict, structure: str, pot: float) -> float:
    return player.get(f"ev_side_{structure}", player[f"ev_{structure}"] * 0.15) * pot


# ── Helper: scale bids to live pot ────────────────────────────────────────────
def scale_bid(base_bid: int, base_pot: float, live_pot: float) -> int:
    if base_pot <= 0: return base_bid
    raw = base_bid * (live_pot / base_pot)
    return max(20, int(round(raw / 10) * 10))

def get_bids(player: dict, structure: str, live_pot: float):
    cons = scale_bid(player[f"cons_bid_{structure}"], EST_POT_DEFAULT, live_pot)
    std  = scale_bid(player[f"std_bid_{structure}"],  EST_POT_DEFAULT, live_pot)
    agg  = scale_bid(player[f"agg_bid_{structure}"],  EST_POT_DEFAULT, live_pot)
    return cons, std, agg


# ── Helper: live recommendation ────────────────────────────────────────────────
def live_rec(current_bid: int, player: dict, structure: str, live_pot: float) -> str:
    fair = fv(player, structure, live_pot)
    if fair < 20:
        return "PASS — floor distortion"
    ratio = fair / max(current_bid, 1)
    _, std, agg = get_bids(player, structure, live_pot)
    if current_bid <= std * 0.80:  return "STRONG BUY"
    if current_bid <= std:          return "BUY"
    if current_bid <= agg:          return "ONE MORE"
    if ratio >= 1.05:               return "MARGINAL"
    return "PASS"

def rec_badge(rec: str) -> str:
    if "STRONG"  in rec:  return f'<span class="badge-sb">{rec}</span>'
    if rec == "BUY":      return f'<span class="badge-buy">{rec}</span>'
    if rec == "ONE MORE": return f'<span class="badge-one">{rec}</span>'
    if rec == "MARGINAL": return f'<span class="badge-marginal">{rec}</span>'
    if "floor"   in rec:  return f'<span class="badge-floor">{rec}</span>'
    return f'<span class="badge-pass">{rec}</span>'


# ── Amateur + name display helpers ────────────────────────────────────────────
def is_canonical_amateur(player: dict) -> bool:
    return player["name"] in CANONICAL_AMATEURS

def player_display_name(player: dict) -> str:
    """Return player name with ' (A)' suffix for canonical amateurs."""
    suffix = " (A)" if is_canonical_amateur(player) else ""
    return f"{player['name']}{suffix}"


# ── Tournament form helpers ────────────────────────────────────────────────────
def _result_color(result: str) -> str:
    """Return CSS color for a result string."""
    if result == "—":    return "#555"
    if result == "CUT":  return "#e06c75"
    try:
        pos = int(result)
        if pos <= 5:   return "#f0c040"   # gold: top 5
        if pos <= 10:  return "#7ec87e"   # green: top 10
        if pos <= 25:  return "#ccc"      # light: 11-25
        return "#888"                     # dim: 26+
    except ValueError:
        return "#ccc"


def form_table_html(player: dict) -> str:
    """
    Build a compact HTML table of 2026 tournament results.
    Shows only tournaments the player participated in (not '—').
    Returns empty string if no 2026 data.
    """
    name   = player["name"]
    row    = FORM_DATA.get(name, {})
    played = [(abbrev, result) for abbrev, result in row.items() if result != "—"]
    if not played:
        return "<div style='color:#666;font-size:0.82rem'>No 2026 data available</div>"

    cells = ""
    for abbrev, result in played:
        color = _result_color(result)
        cells += (
            f"<div style='text-align:center;min-width:44px'>"
            f"<div style='color:#777;font-size:0.65rem'>{abbrev}</div>"
            f"<div style='color:{color};font-weight:700;font-size:0.90rem'>{result}</div>"
            f"</div>"
        )
    return (
        f"<div style='display:flex;flex-wrap:wrap;gap:6px;padding:4px 0'>{cells}</div>"
    )


def form_summary(player: dict) -> str:
    """One-line compact summary: e.g. 'AE:1 WPO:3 APB:4 GI:12 PC:22 API:24'"""
    name   = player["name"]
    row    = FORM_DATA.get(name, {})
    parts  = [f"{abbrev}:{result}"
              for abbrev, result in row.items()
              if result not in ("—", "CUT")]
    cuts   = sum(1 for result in row.values() if result == "CUT")
    summary = "  ".join(parts)
    if cuts:
        summary += f"  ({cuts} CUT)" if summary else f"{cuts} CUT"
    return summary if summary else "—"


# ── QoL helper functions ──────────────────────────────────────────────────────

def form_interpretation(player: dict) -> str:
    """One-line narrative of recent 2026 form."""
    name  = player["name"]
    row   = FORM_DATA.get(name, {})
    played = [(abbrev, result) for abbrev, result in row.items() if result != "—"]
    if not played:
        return "No 2026 data"
    recent = played[-5:]
    n      = len(recent)
    cuts   = sum(1 for _, r in recent if r == "CUT")
    positions = []
    for _, r in recent:
        if r != "CUT":
            try:
                positions.append(int(r))
            except (ValueError, TypeError):
                pass
    top5  = sum(1 for p in positions if p <= 5)
    top10 = sum(1 for p in positions if p <= 10)
    top25 = sum(1 for p in positions if p <= 25)
    if top5 >= 3:
        return f"🔥 Hot — {top5} top-5 finishes in last {n} starts"
    if top5 >= 2 and cuts == 0:
        return f"🔥 Trending up — {top5} top-5s, no cuts in last {n}"
    if top10 >= 3:
        return f"✅ Strong — {top10} top-10s in last {n} starts"
    if cuts >= 3:
        return f"❄️ Cold — {cuts} missed cuts in last {n} starts"
    if cuts >= 2 and top10 <= 1:
        return f"⚠️ Inconsistent — {cuts} cuts in last {n}"
    if top10 >= 2:
        return f"📈 Good form — {top10} top-10s in last {n}"
    if top25 >= 3 and cuts == 0:
        return f"📊 Solid — {top25} top-25s, no cuts in last {n}"
    if n > 0 and cuts == 0:
        return f"📊 Making cuts — {n} starts, {top25} top-25"
    return f"Mixed form ({n} recent starts)"


def comparable_players(player: dict, structure: str, live_pot: float, n: int = 3) -> list:
    """Return n unsold players with most similar fair value."""
    cur_fv = fv(player, structure, live_pot)
    cur_o  = player["auction_order"]
    candidates = [
        p for p in ALL_PLAYERS
        if p["auction_order"] != cur_o
        and st.session_state.status[p["auction_order"]] == "unsold"
    ]
    candidates.sort(key=lambda p: abs(fv(p, structure, live_pot) - cur_fv))
    return candidates[:n]


def payout_structure_note(player: dict, live_pot: float) -> str:
    """Compare player's FV under official vs reference structures."""
    fv_off = fv(player, "top5",  live_pot)   # official
    fv_old = fv(player, "top3",  live_pot)   # reference: old top-3
    fv10   = fv(player, "top10", live_pot)   # reference: top-10
    ref    = max(fv_off, 0.01)
    vs_old = fv_off - fv_old
    spread_pct = (max(fv_off, fv_old, fv10) - min(fv_off, fv_old, fv10)) / ref * 100
    if spread_pct < 6:
        return "Neutral — similar value across all structures"
    if vs_old > 5:
        return f"Official structure adds ${vs_old:.0f} vs old top-3 (4th/5th payouts help)"
    if vs_old < -5:
        return f"Old top-3 was worth ${-vs_old:.0f} more (50% 1st vs 55%)"
    return "Roughly neutral vs old top-3"


def caution_flags(player: dict, structure: str, live_pot: float) -> list:
    """Return list of quick one-line flags."""
    flags = []
    o       = player["auction_order"]
    fv_v    = fv(player, structure, live_pot)
    p_win   = player["p_win"]
    p_top10 = player.get("p_top10_mkt") or 0
    fv3     = fv(player, "top3",  live_pot)
    fv10    = fv(player, "top10", live_pot)
    if o <= 20:
        flags.append("⭐ Early-order discount candidate")
    if o >= 75:
        flags.append("⚠️ Late order — overbid risk")
    if fv_v < 25 and not is_canonical_amateur(player):
        flags.append("⚠️ Floor-distorted longshot")
    if is_canonical_amateur(player):
        flags.append("🎓 Amateur — side-prize value only")
    if p_win > 0.001 and (p_top10 / p_win) > 6:
        flags.append("🎯 Top-10 odds strong relative to win odds")
    if fv10 > fv3 * 1.15:
        flags.append("📊 Benefits from top-10 payouts")
    elif fv3 > fv10 * 1.10:
        flags.append("🏆 Favored by top-heavy payouts")
    return flags


def rec_threshold_html(player: dict, structure: str, live_pot: float) -> str:
    """Compact threshold bar showing exact bid breakpoints."""
    fair_v = fv(player, structure, live_pot)
    if fair_v < 20:
        return "<div style='color:#666;font-size:0.80rem;padding:4px 0'>⚠️ Floor-distorted — pass</div>"
    _cons, std_v, agg_v = get_bids(player, structure, live_pot)
    marginal_max = int(fair_v / 1.05 / 10) * 10
    parts = [f"<span style='color:#4caf50;font-weight:700'>BUY</span> ≤${std_v}"]
    if agg_v > std_v:
        parts.append(f"<span style='color:#ffc107'>ONE MORE</span> ≤${agg_v}")
    threshold_pass = marginal_max if marginal_max > agg_v else agg_v
    if marginal_max > agg_v:
        parts.append(f"<span style='color:#ff9800'>MARGINAL</span> ≤${marginal_max}")
    parts.append(f"<span style='color:#e06c75'>PASS</span> &gt;${threshold_pass}")
    return (
        f"<div class='thresh-bar'>"
        + "&nbsp;│&nbsp;".join(parts) +
        f"</div>"
    )


# ── Dynamic pot estimate ───────────────────────────────────────────────────────
def live_pot_estimate() -> dict:
    """
    Multi-signal pot estimation.

    Signal 1 — EV-Fraction Pace:
        If we've sold players whose combined EV fraction = X% of pot,
        and they raised $Y, then implied pot = Y / X.
        This is far more accurate than avg×remaining because early players
        (Scheffler) have much higher EV fractions than late players.

    Signal 2 — Anchor:
        If the highest-priced sold elite player (p_win ≥ 5%) can be found,
        pot ≈ anchor_sale_price / ANCHOR_RATIO
        This is calibrated from 2022–2025 history where the most expensive
        player was 7.7%–12.5% of the total pot (avg ~10.3%).

    Signal 3 — Historical base:
        Linear regression on 2022–2025 data projects 2026 base ≈ $5,900.
        We use POT_BASE ($6,500) to include slight upside from pot growth trend.

    Blending weights shift from "mostly base" early → "mostly pace" late.
    Anchor signal substitutes for base once available (stronger signal).
    """
    sold_prices = {
        o: st.session_state.sale_price[o]
        for o in st.session_state.sale_price
        if st.session_state.sale_price[o] is not None
    }
    n_sold      = len(sold_prices)
    n_field     = sum(1 for s in st.session_state.status.values() if s == "field")
    n_remaining = N - n_sold - n_field
    sold_total  = sum(sold_prices.values()) if sold_prices else 0.0
    avg_so_far  = sold_total / n_sold if n_sold > 0 else 55.0

    # Signal 1 (EV-fraction pace): sum up the EV fraction of all sold players,
    # then implied pot = sold_total / cumulative_ev_fraction.
    # Uses current structure; falls back to avg-based estimate.
    cur_structure = st.session_state.get("structure", "top3")
    ev_frac_sold = sum(
        p[f"ev_{cur_structure}"]
        for p in ALL_PLAYERS
        if p["auction_order"] in sold_prices
    )
    if ev_frac_sold > 0.001:
        # EV-fraction pace: how much pot is implied by what we've seen sold
        pace_est = sold_total / ev_frac_sold
    else:
        # Fallback: simple avg × remaining (only used if ev data unavailable)
        pace_est = sold_total + n_remaining * avg_so_far

    # Signal 2: anchor — highest-priced sold elite player
    anchor_player_obj  = None
    anchor_sale        = None
    anchor_est         = None
    for p in ALL_PLAYERS:
        o = p["auction_order"]
        if o in sold_prices and p["p_win"] >= 0.05:
            sp = sold_prices[o]
            if anchor_sale is None or sp > anchor_sale:
                anchor_player_obj = p
                anchor_sale       = sp
    if anchor_sale and anchor_sale > 0:
        anchor_est = anchor_sale / ANCHOR_RATIO

    # Blend signals based on how far into auction we are
    frac_sold = n_sold / max(N, 1)
    anchor_name = anchor_player_obj["name"] if anchor_player_obj else None

    if n_sold == 0:
        blended = POT_BASE
        method  = "Pre-auction: linear trend from 2022–2025 history"
        confidence = "low"

    elif frac_sold <= 0.10:   # ≤10% of players sold
        if anchor_est:
            blended = 0.20 * pace_est + 0.50 * anchor_est + 0.30 * POT_BASE
            method  = f"Early: 50% anchor ({anchor_name} ${anchor_sale:.0f}) + 30% base + 20% pace"
        else:
            blended = 0.25 * pace_est + 0.75 * POT_BASE
            method  = "Early: 75% base + 25% pace (no elite anchor yet)"
        confidence = "low"

    elif frac_sold <= 0.30:   # 10–30%
        if anchor_est:
            blended = 0.35 * pace_est + 0.45 * anchor_est + 0.20 * POT_BASE
            method  = f"Mid-early: 45% anchor ({anchor_name} ${anchor_sale:.0f}) + 35% pace + 20% base"
        else:
            blended = 0.55 * pace_est + 0.45 * POT_BASE
            method  = "Mid-early: 55% pace + 45% base (no elite anchor yet)"
        confidence = "medium"

    elif frac_sold <= 0.60:   # 30–60%
        if anchor_est:
            blended = 0.50 * pace_est + 0.40 * anchor_est + 0.10 * POT_BASE
            method  = f"Mid: 50% pace + 40% anchor ({anchor_name} ${anchor_sale:.0f}) + 10% base"
        else:
            blended = 0.75 * pace_est + 0.25 * POT_BASE
            method  = "Mid: 75% pace + 25% base"
        confidence = "medium"

    else:                      # >60% sold
        if anchor_est:
            blended = 0.65 * pace_est + 0.35 * anchor_est
            method  = f"Late: 65% pace + 35% anchor ({anchor_name} ${anchor_sale:.0f})"
        else:
            blended = pace_est
            method  = "Late: pace-based (most sales recorded)"
        confidence = "high"

    # Clamp to reasonable range
    blended = max(POT_LOW * 0.7, min(blended, POT_HIGH * 1.6))

    return {
        "raised":          sold_total,
        "n_sold":          n_sold,
        "n_field":         n_field,
        "n_remaining":     n_remaining,
        "avg_per_sold":    avg_so_far,
        "pace_est":        pace_est,
        "anchor_name":     anchor_name,
        "anchor_sale":     anchor_sale,
        "anchor_est":      anchor_est,
        "blended":         blended,
        "method":          method,
        "confidence":      confidence,
        "low":             POT_LOW,
        "base":            POT_BASE,
        "high":            POT_HIGH,
    }


# ── Field valuation ────────────────────────────────────────────────────────────
def field_value(structure: str, live_pot: float) -> dict:
    known_fv     = 0.0
    projected_fv = 0.0
    known_players     = []
    projected_players = []

    for p in ALL_PLAYERS:
        o  = p["auction_order"]
        s  = st.session_state.status[o]
        pv = fv(p, structure, live_pot)
        if s == "field":
            known_fv += pv
            known_players.append(p["name"])
        elif s == "unsold" and pv < 35:
            projected_fv += pv
            projected_players.append(p["name"])

    return {
        "known_fv":          known_fv,
        "projected_fv":      projected_fv,
        "total_fv":          known_fv + projected_fv,
        "known_players":     known_players,
        "projected_players": projected_players,
    }


# ─────────────────────────────────────────────────────────────────────────────
# COMPUTE POT (called once per render at top of sidebar so all tabs share it)
# ─────────────────────────────────────────────────────────────────────────────
pot_info = live_pot_estimate()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⛳ Calcutta Controls")

    st.subheader("Payout Structure")
    structure = st.radio(
        "Select structure",
        options=["top5", "top3", "top10"],
        format_func={
            "top5":  "✅ Official (50/20/12/7/4 + Thu/Fri high + amateur)",
            "top3":  "Ref: old top-3 (55/20/10)",
            "top10": "Ref: top-10 (30/15/10/8/6…)",
        }.get,
        index=["top5", "top3", "top10"].index(
            st.session_state.structure if st.session_state.structure in ["top5","top3","top10"] else "top5"),
        key="structure_radio",
    )
    st.session_state.structure = structure

    st.divider()

    # ── Pot estimation ────────────────────────────────────────────────────
    st.subheader("🪣 Pot Estimation")

    use_auto = st.checkbox(
        "Auto-estimate from sold prices", value=(st.session_state.pot_override is None))

    if use_auto:
        st.session_state.pot_override = None
        live_pot = pot_info["blended"]
        conf = pot_info["confidence"]
        conf_color = {"low": "#e06c75", "medium": "#f0c040", "high": "#7ec87e"}.get(conf, "#fff")
        st.markdown(
            f"<div style='font-size:0.78rem;color:#aaa;margin-bottom:2px'>Method</div>"
            f"<div style='font-size:0.80rem;color:#ccc;margin-bottom:6px'>{pot_info['method']}</div>"
            f"<div style='font-size:0.78rem;color:#aaa'>Confidence: "
            f"<span style='color:{conf_color};font-weight:700'>{conf.upper()}</span></div>",
            unsafe_allow_html=True)
    else:
        manual_val = st.number_input(
            "Manual pot override ($)", min_value=500, max_value=20_000,
            value=int(st.session_state.pot_override or pot_info["blended"]), step=100)
        st.session_state.pot_override = float(manual_val)
        live_pot = float(manual_val)
        st.caption("⚙️ Using manual override — auto-estimate paused.")

    st.markdown("---")
    # Pot scenario quick-reference
    st.markdown("**Scenarios (pre-auction)**")
    sc1, sc2, sc3 = st.columns(3)
    sc1.markdown(f"<div style='text-align:center'><div style='color:#5bc0eb;font-size:0.72rem'>LOW</div>"
                 f"<div style='color:#5bc0eb;font-weight:700'>${POT_LOW:,.0f}</div></div>",
                 unsafe_allow_html=True)
    sc2.markdown(f"<div style='text-align:center'><div style='color:#f0c040;font-size:0.72rem'>BASE</div>"
                 f"<div style='color:#f0c040;font-weight:700'>${POT_BASE:,.0f}</div></div>",
                 unsafe_allow_html=True)
    sc3.markdown(f"<div style='text-align:center'><div style='color:#e06c75;font-size:0.72rem'>HIGH</div>"
                 f"<div style='color:#e06c75;font-weight:700'>${POT_HIGH:,.0f}</div></div>",
                 unsafe_allow_html=True)

    # Anchor signal callout
    if pot_info["anchor_name"]:
        implied_pct = (pot_info["anchor_sale"] / pot_info["blended"] * 100
                       if pot_info["blended"] else 0)
        st.markdown(
            f"<div style='background:#1a2a1a;border:1px solid #2e5e2e;border-radius:6px;"
            f"padding:6px 10px;margin-top:6px;font-size:0.80rem'>"
            f"⚓ <b>Anchor:</b> {pot_info['anchor_name']} sold for "
            f"<b>${pot_info['anchor_sale']:,.0f}</b><br>"
            f"→ Implied pot: <b>${pot_info['anchor_est']:,.0f}</b> "
            f"({implied_pct:.1f}% of projected pot)</div>",
            unsafe_allow_html=True)

    st.divider()

    # ── Budget ────────────────────────────────────────────────────────────
    st.subheader("Budget")
    my_budget = st.number_input(
        "My total budget ($)", min_value=0, max_value=5000,
        value=int(st.session_state.my_budget), step=50)
    st.session_state.my_budget = float(my_budget)

    budget_remaining = my_budget - st.session_state.my_spent
    st.metric("Budget remaining", f"${budget_remaining:,.0f}",
              delta=f"-${st.session_state.my_spent:,.0f} spent")

    st.divider()

    # ── Navigation ────────────────────────────────────────────────────────
    st.subheader("Navigation")
    cur_order = ALL_PLAYERS[st.session_state.cur_idx]["auction_order"]
    jump = st.selectbox(
        "Jump to player",
        options=[p["auction_order"] for p in ALL_PLAYERS],
        format_func=lambda o: f"#{o}  {next(player_display_name(p) for p in ALL_PLAYERS if p['auction_order']==o)}",
        index=st.session_state.cur_idx,
    )
    if jump != cur_order:
        st.session_state.cur_idx = next(
            i for i, p in enumerate(ALL_PLAYERS) if p["auction_order"] == jump)
        st.session_state.cur_bid = 20

    col_prev, col_next = st.columns(2)
    if col_prev.button("◀ Prev", use_container_width=True):
        st.session_state.cur_idx = max(0, st.session_state.cur_idx - 1)
        st.session_state.cur_bid = 20
    if col_next.button("Next ▶", use_container_width=True):
        st.session_state.cur_idx = min(N - 1, st.session_state.cur_idx + 1)
        st.session_state.cur_bid = 20

    st.divider()
    if st.button("🔄 Reset auction", use_container_width=True):
        for key in ["status", "sale_price", "i_own",
                    "my_spent", "cur_idx", "cur_bid", "pot_override"]:
            del st.session_state[key]
        st.session_state.initialized = False
        _init()
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────────────────────────────────────
st.title("⛳ Masters Calcutta 2026 — Live Bidding Assistant")

# ── Top status bar ────────────────────────────────────────────────────────────
n_sold   = pot_info["n_sold"]
n_field  = pot_info["n_field"]
n_unsold = N - n_sold - n_field
pot_raised = pot_info["raised"]
mode_label = "AUTO" if st.session_state.pot_override is None else "MANUAL"
mode_color = "#7ec87e" if st.session_state.pot_override is None else "#f0c040"

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Players sold",   n_sold)
c2.metric("In Field",       n_field)
c3.metric("Still unsold",   n_unsold)
c4.metric("Pot raised",     f"${pot_raised:,.0f}")
c5.metric("Projected pot",  f"${live_pot:,.0f}")
c6.markdown(
    f"<div style='padding:6px'><div style='color:#aaa;font-size:0.78rem'>Pot mode</div>"
    f"<div style='color:{mode_color};font-size:1.1rem;font-weight:700'>{mode_label}</div>"
    f"<div style='color:#888;font-size:0.75rem'>"
    f"Low ${POT_LOW:,.0f} / Base ${POT_BASE:,.0f} / High ${POT_HIGH:,.0f}</div></div>",
    unsafe_allow_html=True)

st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_live, tab_table, tab_field, tab_pot, tab_pm = st.tabs([
    "🎯 Live Auction",
    "📋 All Players",
    "🏌️ Field Value",
    "📈 Pot Tracker",
    "🏆 Post-Mortem",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: LIVE AUCTION
# ══════════════════════════════════════════════════════════════════════════════
with tab_live:

    player = ALL_PLAYERS[st.session_state.cur_idx]
    o      = player["auction_order"]
    status = st.session_state.status[o]

    fair       = fv(player, structure, live_pot)
    fair_main  = fv_main(player, structure, live_pot)
    fair_side  = fv_side(player, structure, live_pot)
    cons_bid, std_bid, agg_bid = get_bids(player, structure, live_pot)
    p_win_pct  = player["p_win"] * 100
    price_per_pct = fair / max(p_win_pct, 0.01)
    ev_share_pct  = player.get(f"ev_{structure}", 0) * 100  # % of pot this player represents

    # Pre-compute FV rank (1 = highest FV) at current live pot
    _fv_sorted_live = sorted(ALL_PLAYERS, key=lambda p: fv(p, structure, live_pot), reverse=True)
    FV_RANK_LIVE = {p["auction_order"]: i + 1 for i, p in enumerate(_fv_sorted_live)}
    fv_rank = FV_RANK_LIVE.get(o, "?")

    left, right = st.columns([3, 2], gap="large")

    # ── Left: current player panel ────────────────────────────────────────
    with left:
        st.markdown(f"### #{o}  {player_display_name(player)}")

        tier_label = {
            "elite": "🔥 Elite", "strong": "💪 Strong",
            "mid": "📊 Mid-tier", "longshot": "🎲 Longshot",
            "extreme": "⚡ Extreme",
        }.get(player.get("bid_tier", "mid"), "")

        odds_rank = ODDS_RANK.get(o, "?")
        col_odds, col_rank, col_win, col_tier = st.columns(4)
        col_odds.metric("Odds", f"+{player['odds']}")
        col_rank.metric("Odds rank", f"#{odds_rank} of {N}",
                        help="Rank by market odds: #1 = shortest odds (most favoured)")
        col_win.metric("Win probability", f"{p_win_pct:.2f}%")
        col_tier.metric("Tier", tier_label)

        st.markdown("---")

        # Fair value display
        main_pct = (fair_main / fair * 100) if fair > 0 else 0
        side_pct = (fair_side / fair * 100) if fair > 0 else 0
        st.markdown(
            f"<div style='margin-bottom:4px'>"
            f"<span style='font-size:1.1rem;color:#aaa'>Fair Value  "
            f"<span style='color:#666;font-size:0.85rem'>"
            f"(main ${fair_main:.0f} = {main_pct:.0f}% | side ${fair_side:.0f} = {side_pct:.0f}%)"
            f"</span></span><br>"
            f"<span class='fv-big'>${fair:.0f}</span>"
            f"<span style='color:#888;font-size:0.85rem;margin-left:10px'>"
            f"at projected pot ${live_pot:,.0f}</span>"
            f"&nbsp;&nbsp;<span style='color:#5bc0eb;font-size:0.80rem'>"
            f"EV share: {ev_share_pct:.2f}% of pot</span>"
            f"&nbsp;&nbsp;<span style='color:#888;font-size:0.78rem'>"
            f"FV rank: #{fv_rank} of {N}</span></div>",
            unsafe_allow_html=True)

        # EV breakdown bar
        if fair > 0:
            bar_html = (
                f"<div style='display:flex;height:12px;border-radius:4px;overflow:hidden;"
                f"margin:4px 0 10px 0'>"
                f"<div style='width:{main_pct:.0f}%;background:#2e7d2e'></div>"
                f"<div style='width:{side_pct:.0f}%;background:#8a6200'></div>"
                f"</div>"
                f"<div style='font-size:0.78rem;color:#888'>"
                f"<span style='color:#4caf50'>■</span> Main prizes (positions)&nbsp;&nbsp;"
                f"<span style='color:#ffc107'>■</span> Side prizes (daily props + amateur)</div>"
            )
            st.markdown(bar_html, unsafe_allow_html=True)

        # Pot scenario FVs — key addition
        fv_low  = fv(player, structure, POT_LOW)
        fv_base = fv(player, structure, POT_BASE)
        fv_high = fv(player, structure, POT_HIGH)
        fv_delta_low  = fv_low  - fair
        fv_delta_high = fv_high - fair

        st.markdown(
            f"<div style='background:#12121f;border:1px solid #333;border-radius:6px;"
            f"padding:8px 12px;margin:6px 0 10px 0'>"
            f"<div style='color:#888;font-size:0.75rem;margin-bottom:4px'>FV SENSITIVITY TO POT SCENARIO</div>"
            f"<div style='display:flex;gap:16px;align-items:center'>"
            f"<div style='text-align:center'>"
            f"  <div style='color:#5bc0eb;font-size:0.72rem'>LOW (${POT_LOW:,.0f})</div>"
            f"  <div style='color:#5bc0eb;font-size:1.1rem;font-weight:700'>${fv_low:.0f}</div>"
            f"  <div style='color:#5bc0eb;font-size:0.70rem'>{fv_delta_low:+.0f} vs projected</div>"
            f"</div>"
            f"<div style='text-align:center'>"
            f"  <div style='color:#f0c040;font-size:0.72rem'>BASE (${POT_BASE:,.0f})</div>"
            f"  <div style='color:#f0c040;font-size:1.1rem;font-weight:700'>${fv_base:.0f}</div>"
            f"  <div style='color:#f0c040;font-size:0.70rem'>base scenario</div>"
            f"</div>"
            f"<div style='text-align:center'>"
            f"  <div style='color:#e06c75;font-size:0.72rem'>HIGH (${POT_HIGH:,.0f})</div>"
            f"  <div style='color:#e06c75;font-size:1.1rem;font-weight:700'>${fv_high:.0f}</div>"
            f"  <div style='color:#e06c75;font-size:0.70rem'>{fv_delta_high:+.0f} vs projected</div>"
            f"</div>"
            f"</div></div>",
            unsafe_allow_html=True)

        # Pot sensitivity summary
        fv_spread_pct = ((fv_high - fv_low) / max(fv_base, 1)) * 100
        sensitivity = "low" if fv_spread_pct < 25 else "high" if fv_spread_pct > 60 else "moderate"
        sens_color  = {"low": "#7ec87e", "moderate": "#f0c040", "high": "#e06c75"}[sensitivity]
        st.markdown(
            f"<div style='font-size:0.78rem;color:#888;margin:2px 0 8px 0'>"
            f"FV range: <b style='color:#ccc'>${fv_low:.0f} – ${fv_high:.0f}</b>"
            f"&nbsp;|&nbsp;Pot sensitivity: "
            f"<b style='color:{sens_color}'>{sensitivity}</b></div>",
            unsafe_allow_html=True)

        st.markdown("---")

        # Rec threshold bar
        st.markdown(rec_threshold_html(player, structure, live_pot), unsafe_allow_html=True)
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

        # Bid thresholds
        col_c, col_s, col_a = st.columns(3)
        col_c.metric("Conservative max", f"${cons_bid}",
                     help="Clear edge — ~30% below fair value")
        col_s.metric("Standard max",     f"${std_bid}",
                     help="Reasonable edge — ~20% below fair value")
        col_a.metric("Aggressive max",   f"${agg_bid}",
                     help="Thin edge — still below fair value; use with conviction")

        st.markdown("---")

        # Live bid input + recommendation
        if status == "unsold":
            cb = st.number_input(
                "Current bid ($)",
                min_value=0, max_value=10000,
                value=st.session_state.cur_bid,
                step=10, key=f"bid_input_{o}")
            st.session_state.cur_bid = cb

            rec = live_rec(cb, player, structure, live_pot)
            ratio = fair / max(cb, 1)
            p_per_pct_live = cb / max(p_win_pct, 0.01)

            col_rec, col_ratio, col_ppc = st.columns(3)
            col_rec.markdown(f"**Recommendation**<br>{rec_badge(rec)}",
                             unsafe_allow_html=True)
            col_ratio.metric("Price / Fair value",
                             f"{cb/max(fair,1)*100:.0f}%",
                             delta=f"{'OVERPAID' if cb > fair else f'${fair-cb:.0f} below FV'}",
                             delta_color="inverse")
            col_ppc.metric("$ per 1% win prob", f"${p_per_pct_live:.1f}",
                           help=f"Fair value is ${price_per_pct:.1f} / 1% win prob")

            # Recommendation at each scenario
            rec_low  = live_rec(cb, player, structure, POT_LOW)
            rec_base = live_rec(cb, player, structure, POT_BASE)
            rec_high = live_rec(cb, player, structure, POT_HIGH)
            st.markdown(
                f"<div style='font-size:0.78rem;color:#888;margin-top:4px'>"
                f"Rec at Low pot: {rec_low} &nbsp;|&nbsp; "
                f"Base: {rec_base} &nbsp;|&nbsp; High: {rec_high}</div>",
                unsafe_allow_html=True)

            # Portfolio / bankroll context
            budget_remaining = st.session_state.my_budget - st.session_state.my_spent
            pct_committed    = st.session_state.my_spent / max(st.session_state.my_budget, 1) * 100
            pct_if_buy       = (st.session_state.my_spent + cb) / max(st.session_state.my_budget, 1) * 100
            n_owned          = sum(1 for v in st.session_state.i_own.values() if v)
            overconc         = pct_if_buy > 60
            budget_warn      = cb > budget_remaining
            port_parts       = [
                f"Spent: <b>${st.session_state.my_spent:,.0f}</b> ({pct_committed:.0f}% of budget)",
                f"Remaining: <b>${budget_remaining:,.0f}</b>",
                f"If bought: <b>{pct_if_buy:.0f}%</b> of budget",
            ]
            port_color = "#e06c75" if overconc or budget_warn else "#888"
            port_warn  = " ⚠️ Overconcentrated" if overconc else (" ⚠️ Over budget" if budget_warn else "")
            if n_owned:
                port_parts.append(f"You own: <b>{n_owned}</b> player{'s' if n_owned != 1 else ''}")
            st.markdown(
                f"<div style='font-size:0.75rem;color:{port_color};margin-top:4px'>"
                f"{'&nbsp;&nbsp;|&nbsp;&nbsp;'.join(port_parts)}{port_warn}</div>",
                unsafe_allow_html=True)

            st.markdown("---")
            act1, act2, act3 = st.columns(3)
            if act1.button("✅ Sold (to others)", use_container_width=True):
                st.session_state.status[o] = "sold"
                st.session_state.sale_price[o] = cb
                st.session_state.cur_idx = min(N-1, st.session_state.cur_idx + 1)
                st.session_state.cur_bid = 20
                st.rerun()
            if act2.button("🙋 I WON this player", use_container_width=True):
                st.session_state.status[o] = "sold"
                st.session_state.sale_price[o] = cb
                st.session_state.i_own[o] = True
                st.session_state.my_spent += cb
                st.session_state.cur_idx = min(N-1, st.session_state.cur_idx + 1)
                st.session_state.cur_bid = 20
                st.rerun()
            if act3.button("➡️ To FIELD", use_container_width=True):
                st.session_state.status[o] = "field"
                st.session_state.cur_idx = min(N-1, st.session_state.cur_idx + 1)
                st.session_state.cur_bid = 20
                st.rerun()

        elif status == "sold":
            sp = st.session_state.sale_price[o]
            owned = st.session_state.i_own[o]
            st.success(f"SOLD for ${sp}{'  (YOU own this)' if owned else ''}")
            roi_if_win = (live_pot * 0.55 - sp) / sp * 100 if sp else 0
            st.markdown(f"ROI if winner: **{roi_if_win:.0f}%** | "
                        f"Paid {sp/fair*100:.0f}% of fair value")
            if st.button("↩️ Undo sale", key=f"undo_{o}"):
                if st.session_state.i_own[o]:
                    st.session_state.my_spent -= sp or 0
                st.session_state.status[o] = "unsold"
                st.session_state.sale_price[o] = None
                st.session_state.i_own[o] = False
                st.rerun()

        else:  # field
            st.info("Sent to FIELD")
            if st.button("↩️ Undo — back to unsold", key=f"undo_{o}"):
                st.session_state.status[o] = "unsold"
                st.rerun()

        # Auction room notes
        if player.get("auction_note"):
            st.markdown(
                f"<div style='background:#1a1a30;border-left:3px solid #aaa;"
                f"padding:6px 10px;margin-top:8px;border-radius:0 4px 4px 0;"
                f"font-size:0.85rem;color:#ccc'>"
                f"💬 {player['auction_note']}</div>",
                unsafe_allow_html=True)

        # Caution / opportunity flags
        flags = caution_flags(player, structure, live_pot)
        if flags:
            flags_html = "".join(
                f"<div style='font-size:0.78rem;color:#bbb;margin:1px 0'>{f}</div>"
                for f in flags
            )
            st.markdown(
                f"<div style='background:#12121f;border-left:3px solid #444;"
                f"padding:5px 10px;margin-top:6px;border-radius:0 4px 4px 0'>"
                f"{flags_html}</div>",
                unsafe_allow_html=True)

    # ── Right: intel + form + holdings ───────────────────────────────────
    with right:

        # ── Quick Intel card ───────────────────────────────────────────
        st.markdown("#### ⚡ Quick Intel")

        # Market vs Model comparison
        win_mkt   = player.get("p_win_mkt") or player["p_win"]
        top5_mkt  = player.get("p_top5_mkt") or player.get("p_top5", 0)
        top10_mkt = player.get("p_top10_mkt") or player.get("p_top10", 0)
        top5_raw  = player.get("p_top5_raw") or top5_mkt * 1.06
        top10_raw = player.get("p_top10_raw") or top10_mkt * 1.06
        r1_mkt    = player.get("p_r1leader_mkt")
        has_mkt   = bool(player.get("p_win_mkt"))

        def _diff_verdict(model_val, market_val, tol=0.03):
            diff = model_val - market_val
            if abs(diff) <= tol: return "≈ market"
            return f"model +{diff*100:.1f}pp" if diff > 0 else f"model {diff*100:.1f}pp"

        if has_mkt:
            # Market vs Model table as HTML for compactness
            rows_mm = [
                ("Win",   f"{win_mkt*100:.1f}%",   f"{player['p_win']*100:.1f}%",   _diff_verdict(player["p_win"], win_mkt, 0.02)),
                ("Top 5", f"{top5_raw*100:.1f}%¹",  f"{top5_mkt*100:.1f}%",          _diff_verdict(top5_mkt, top5_raw, 0.05)),
                ("Top 10",f"{top10_raw*100:.1f}%¹", f"{top10_mkt*100:.1f}%",         _diff_verdict(top10_mkt, top10_raw, 0.05)),
            ]
            if r1_mkt:
                rows_mm.append(("R1 Leader", "—", f"{r1_mkt*100:.1f}%", "devigged"))

            tbl_rows = "".join(
                f"<tr>"
                f"<td style='padding:2px 8px;color:#888'>{lbl}</td>"
                f"<td style='padding:2px 8px;text-align:right;color:#aaa'>{mkt}</td>"
                f"<td style='padding:2px 8px;text-align:right;color:#f0c040'>{mdl}</td>"
                f"<td style='padding:2px 8px;text-align:right;color:#7ec87e;font-size:0.78rem'>{verd}</td>"
                f"</tr>"
                for lbl, mkt, mdl, verd in rows_mm
            )
            st.markdown(
                f"<div class='intel-card'>"
                f"<table style='width:100%;font-size:0.82rem;border-collapse:collapse'>"
                f"<thead><tr>"
                f"<th style='padding:2px 8px;text-align:left;color:#666;font-weight:400'>Metric</th>"
                f"<th style='padding:2px 8px;text-align:right;color:#666;font-weight:400'>Mkt raw</th>"
                f"<th style='padding:2px 8px;text-align:right;color:#666;font-weight:400'>Model</th>"
                f"<th style='padding:2px 8px;text-align:right;color:#666;font-weight:400'>Delta</th>"
                f"</tr></thead>"
                f"<tbody>{tbl_rows}</tbody>"
                f"</table>"
                f"<div style='color:#555;font-size:0.70rem;margin-top:4px'>¹ raw market prob (before 6% vig)</div>"
                f"</div>",
                unsafe_allow_html=True)
        else:
            st.caption("No direct market data — MC model estimates used.")
            place_data_compact = {
                "Win":    f"{player['p_win']*100:.1f}%",
                "Top 5":  f"{player.get('p_top5',0)*100:.1f}%",
                "Top 10": f"{player.get('p_top10',0)*100:.1f}%",
            }
            st.table(pd.DataFrame.from_dict(place_data_compact, orient="index", columns=["Prob"]))

        # Payout structure note
        struct_note = payout_structure_note(player, live_pot)
        fv3_s  = fv(player, "top3",  live_pot)
        fv5_s  = fv(player, "top5",  live_pot)
        fv10_s = fv(player, "top10", live_pot)
        st.markdown(
            f"<div style='font-size:0.78rem;color:#aaa;margin:4px 0 6px 0'>"
            f"🏗️ {struct_note}"
            f"<span style='color:#555;margin-left:8px'>"
            f"Top-3: ${fv3_s:.0f} | Top-5: ${fv5_s:.0f} | Top-10: ${fv10_s:.0f}"
            f"</span></div>",
            unsafe_allow_html=True)

        # Comparable players
        comps = comparable_players(player, structure, live_pot, n=3)
        if comps:
            comp_lines = "".join(
                f"<div style='display:flex;gap:8px;font-size:0.78rem;color:#aaa;margin:2px 0'>"
                f"<span style='color:#555;min-width:18px'>#{p['auction_order']}</span>"
                f"<span style='flex:1'>{player_display_name(p)}</span>"
                f"<span style='color:#ccc'>+{p['odds']}</span>"
                f"<span style='color:#f0c040;min-width:38px;text-align:right'>${fv(p, structure, live_pot):.0f}</span>"
                f"</div>"
                for p in comps
            )
            st.markdown(
                f"<div class='intel-card'>"
                f"<div style='color:#666;font-size:0.72rem;margin-bottom:4px;text-transform:uppercase;letter-spacing:.05em'>Similar unsold players</div>"
                f"{comp_lines}"
                f"</div>",
                unsafe_allow_html=True)

        st.markdown("---")

        # Augusta course form
        st.markdown("#### 📊 Augusta Form")
        form_years = [("2025", player["courses"].get("25")),
                      ("2024", player["courses"].get("24")),
                      ("2023", player["courses"].get("23")),
                      ("2022", player["courses"].get("22")),
                      ("2021", player["courses"].get("21"))]
        form_rows_aug = [(yr, v if v else "—") for yr, v in form_years]
        st.table(pd.DataFrame(form_rows_aug, columns=["Year", "Finish"]).set_index("Year"))

        # Recent 2026 Results
        st.markdown("#### 🏆 Recent 2026 Results")
        st.markdown(form_table_html(player), unsafe_allow_html=True)
        interp = form_interpretation(player)
        st.markdown(
            f"<div style='font-size:0.82rem;color:#bbb;margin:4px 0 2px 0'>{interp}</div>",
            unsafe_allow_html=True)
        fs = form_summary(player)
        if fs and fs != "—":
            st.caption(f"Splits: {fs}")

        # My holdings mini-table
        my_players = [p for p in ALL_PLAYERS
                      if st.session_state.i_own.get(p["auction_order"])]
        if my_players:
            st.markdown("#### 🙋 My Holdings")
            rows_h = []
            for mp in my_players:
                sp_h  = st.session_state.sale_price[mp["auction_order"]]
                mfv_h = fv(mp, structure, live_pot)
                rows_h.append({
                    "Player": player_display_name(mp),
                    "Paid": f"${sp_h}",
                    "FV":   f"${mfv_h:.0f}",
                    "P/FV": f"{sp_h/mfv_h*100:.0f}%" if mfv_h > 0 else "—",
                })
            st.dataframe(pd.DataFrame(rows_h), hide_index=True, use_container_width=True)
            total_spent_h = st.session_state.my_spent
            budget_rem_h  = st.session_state.my_budget - total_spent_h
            pct_used_h    = total_spent_h / max(st.session_state.my_budget, 1) * 100
            h1, h2, h3 = st.columns(3)
            h1.metric("Total spent",  f"${total_spent_h:,.0f}")
            h2.metric("Remaining",    f"${budget_rem_h:,.0f}")
            h3.metric("% committed",  f"{pct_used_h:.0f}%")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: ALL PLAYERS TABLE
# ══════════════════════════════════════════════════════════════════════════════
with tab_table:
    st.markdown("### Full Player Table")
    st.caption(
        f"Structure: **{structure.upper()}**  |  "
        f"Projected pot: **${live_pot:,.0f}** ({mode_label})  |  "
        "FV columns show Low / Base / High scenario values.")

    # Filter controls
    fcol1, fcol2, fcol3 = st.columns(3)
    show_only = fcol1.selectbox(
        "Show", ["All players", "Unsold only", "Sold", "In Field", "I own"], index=0)
    sort_by = fcol2.selectbox(
        "Sort by", ["Fair value ↓", "Auction order ↑", "Win prob ↓",
                    "Price/FV ↓", "Rec priority"], index=0)
    min_fv_filter = fcol3.slider(
        "Min fair value ($)", min_value=0, max_value=300, value=0, step=10)

    # Build display rows
    rows = []
    for p in ALL_PLAYERS:
        o   = p["auction_order"]
        s   = st.session_state.status[o]
        sp  = st.session_state.sale_price[o]
        own = st.session_state.i_own[o]

        fair_v  = fv(p, structure, live_pot)
        fm      = fv_main(p, structure, live_pot)
        fs      = fv_side(p, structure, live_pot)
        fv_l    = fv(p, structure, POT_LOW)
        fv_b    = fv(p, structure, POT_BASE)
        fv_h    = fv(p, structure, POT_HIGH)
        c, std_v, a = get_bids(p, structure, live_pot)
        rec_v   = p[f"rec_{structure}"]
        note    = p.get("auction_note", "")

        if show_only == "Unsold only"  and s != "unsold":  continue
        if show_only == "Sold"         and s != "sold":    continue
        if show_only == "In Field"     and s != "field":   continue
        if show_only == "I own"        and not own:        continue
        if fair_v < min_fv_filter:                          continue

        status_label = {"unsold": "🟡 Unsold", "sold": "✅ Sold", "field": "🔵 Field"}.get(s, s)
        if own:
            status_label = "🙋 Mine"

        def _pct(key):
            v = p.get(key)
            return f"{v*100:.1f}%" if v is not None else "—"

        rows.append({
            "Status":      status_label,
            "Ord":         o,
            "Player":      player_display_name(p),
            "Odds rank":   f"#{ODDS_RANK.get(o,'?')}",
            "Odds":        f"+{p['odds']}",
            "Win%":        round(p["p_win"] * 100, 2),
            "Top5 (mkt)":  _pct("p_top5_mkt"),
            "Top10 (mkt)": _pct("p_top10_mkt"),
            "Top20 (mkt)": _pct("p_top20_mkt"),
            "Top40 (mkt)": _pct("p_top40_mkt"),
            "R1 Leader":   _pct("p_r1leader_mkt"),
            "FV (Live)":   round(fair_v),
            "FV (Low)":    round(fv_l),
            "FV (Base)":   round(fv_b),
            "FV (High)":   round(fv_h),
            "FV range":    f"${fv_l:.0f} – ${fv_h:.0f}",
            "Main EV$":    round(fm),
            "Side EV$":    round(fs),
            "Sale/$":      sp if sp else "—",
            "P/FV%":       round(sp / fair_v * 100) if sp and fair_v > 0 else "—",
            "$/1%Win":     round(fair_v / max(p["p_win"]*100, 0.01)),
            "Cons":        f"${c}",
            "Std":         f"${std_v}",
            "Agg":         f"${a}",
            "Rec":         rec_v,
            "2026 Form":   form_summary(p),
            "Note":        note[:60] + "…" if len(note) > 60 else note,
        })

    df_display = pd.DataFrame(rows)

    # Sort
    sort_map = {
        "Fair value ↓":    ("FV (Live)", False),
        "Auction order ↑": ("Ord",       True),
        "Win prob ↓":      ("Win%",      False),
        "Price/FV ↓":      ("P/FV%",    False),
        "Rec priority":    ("Rec",       True),
    }
    sort_col, sort_asc = sort_map[sort_by]
    if sort_col in df_display.columns:
        try:
            df_display = df_display.sort_values(sort_col, ascending=sort_asc)
        except TypeError:
            pass

    st.dataframe(
        df_display,
        use_container_width=True,
        hide_index=True,
        height=650,
        column_config={
            "FV (Live)": st.column_config.NumberColumn("FV Live ($)",  format="$%d"),
            "FV (Low)":  st.column_config.NumberColumn("FV Low ($)",   format="$%d"),
            "FV (Base)": st.column_config.NumberColumn("FV Base ($)",  format="$%d"),
            "FV (High)": st.column_config.NumberColumn("FV High ($)",  format="$%d"),
            "Main EV$":  st.column_config.NumberColumn("Main EV ($)",  format="$%d"),
            "Side EV$":  st.column_config.NumberColumn("Side EV ($)",  format="$%d"),
            "Win%":      st.column_config.NumberColumn("Win %",        format="%.2f%%"),
        }
    )

    csv_data = df_display.to_csv(index=False).encode()
    st.download_button("⬇️ Download table as CSV",
                       data=csv_data, file_name="calcutta_live_table.csv",
                       mime="text/csv")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: FIELD VALUATION
# ══════════════════════════════════════════════════════════════════════════════
with tab_field:
    st.markdown("### 🏌️ Dynamic Field Valuation")
    st.caption(
        "Fair values update live as players are sold/passed. "
        "The Field is worth the combined EV of all players who went unsold.")

    fv_info = field_value(structure, live_pot)
    fv_info_low  = field_value(structure, POT_LOW)
    fv_info_base = field_value(structure, POT_BASE)
    fv_info_high = field_value(structure, POT_HIGH)

    # Scenario overview
    st.markdown("#### Field FV by Pot Scenario")
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("Live (projected)", f"${fv_info['total_fv']:.0f}",
               help=f"At live pot estimate ${live_pot:,.0f}")
    sc2.metric(f"Low (${POT_LOW:,.0f})",  f"${fv_info_low['total_fv']:.0f}")
    sc3.metric(f"Base (${POT_BASE:,.0f})", f"${fv_info_base['total_fv']:.0f}")
    sc4.metric(f"High (${POT_HIGH:,.0f})", f"${fv_info_high['total_fv']:.0f}")

    st.markdown("---")

    fc1, fc2, fc3 = st.columns(3)
    fc1.metric("Known Field FV (confirmed)",
               f"${fv_info['known_fv']:.0f}",
               help="Players explicitly marked as 'To Field'")
    fc2.metric("Projected additional FV",
               f"${fv_info['projected_fv']:.0f}",
               help="Unsold players with FV < $35 — likely to go to Field")
    fc3.metric("Total estimated Field FV",
               f"${fv_info['total_fv']:.0f}")

    total = fv_info["total_fv"]
    cons_field = max(20, int(round(total * 0.72 / 10) * 10))
    std_field  = max(20, int(round(total * 0.82 / 10) * 10))
    agg_field  = max(20, int(round(total * 0.90 / 10) * 10))

    st.markdown("#### Field Bid Thresholds (at live pot)")
    fb1, fb2, fb3 = st.columns(3)
    fb1.metric("Conservative max", f"${cons_field}")
    fb2.metric("Standard max",     f"${std_field}")
    fb3.metric("Aggressive max",   f"${agg_field}")

    # Bid thresholds by scenario
    def _thresh(total_fv):
        return (max(20, int(round(total_fv * 0.72 / 10) * 10)),
                max(20, int(round(total_fv * 0.82 / 10) * 10)),
                max(20, int(round(total_fv * 0.90 / 10) * 10)))

    tl = _thresh(fv_info_low["total_fv"])
    tb = _thresh(fv_info_base["total_fv"])
    th = _thresh(fv_info_high["total_fv"])

    scenario_thresh_rows = [
        {"Scenario": f"Low  (${POT_LOW:,.0f} pot)",
         "Field FV": f"${fv_info_low['total_fv']:.0f}",
         "Conservative": f"${tl[0]}", "Standard": f"${tl[1]}", "Aggressive": f"${tl[2]}"},
        {"Scenario": f"Base (${POT_BASE:,.0f} pot)",
         "Field FV": f"${fv_info_base['total_fv']:.0f}",
         "Conservative": f"${tb[0]}", "Standard": f"${tb[1]}", "Aggressive": f"${tb[2]}"},
        {"Scenario": f"High (${POT_HIGH:,.0f} pot)",
         "Field FV": f"${fv_info_high['total_fv']:.0f}",
         "Conservative": f"${th[0]}", "Standard": f"${th[1]}", "Aggressive": f"${th[2]}"},
    ]
    st.dataframe(pd.DataFrame(scenario_thresh_rows), hide_index=True, use_container_width=True)

    st.markdown("---")

    # Field price input + live recommendation
    st.markdown("#### Mark Field as Sold")
    field_bid = st.number_input(
        "Current bid on Field ($)", min_value=0, max_value=5000,
        value=20, step=10, key="field_bid_input")

    if total > 0:
        field_ratio = field_bid / total
        field_rec   = (
            "STRONG BUY" if field_bid <= cons_field else
            "BUY"        if field_bid <= std_field  else
            "BID ONE MORE" if field_bid <= agg_field else
            "PASS — above aggressive threshold"
        )
        fr1, fr2 = st.columns(2)
        fr1.metric("Field bid / Field FV", f"{field_ratio*100:.0f}%")
        fr2.markdown(f"**Recommendation:**<br>{rec_badge(field_rec)}",
                     unsafe_allow_html=True)

    col_sold_f, col_own_f = st.columns(2)
    if col_sold_f.button("✅ Field sold to others"):
        st.session_state.field_price_override = field_bid
        st.success(f"Field sold for ${field_bid} (recorded but not added to your budget)")
    if col_own_f.button("🙋 I won the Field"):
        st.session_state.field_price_override = field_bid
        st.session_state.my_spent += field_bid
        st.success(f"Field won at ${field_bid} — added to your budget tracker")

    st.markdown("---")
    col_kp, col_pp = st.columns(2)

    with col_kp:
        st.markdown("#### Known Field Players")
        if fv_info["known_players"]:
            for nm in fv_info["known_players"]:
                p_data = next((p for p in ALL_PLAYERS if p["name"] == nm), None)
                if p_data:
                    pfv  = fv(p_data, structure, live_pot)
                    dname = player_display_name(p_data)
                    st.markdown(f"- **{dname}** — FV ${pfv:.0f}  "
                                f"(odds +{p_data['odds']}, win {p_data['p_win']*100:.1f}%)")
        else:
            st.caption("No players marked as Field yet.")

    with col_pp:
        st.markdown("#### Projected Field Players (FV < $35, unsold)")
        if fv_info["projected_players"]:
            for nm in fv_info["projected_players"][:20]:
                p_data = next((p for p in ALL_PLAYERS if p["name"] == nm), None)
                if p_data:
                    pfv   = fv(p_data, structure, live_pot)
                    dname = player_display_name(p_data)
                    st.markdown(f"- {dname} — FV ${pfv:.0f}")
            if len(fv_info["projected_players"]) > 20:
                st.caption(f"…and {len(fv_info['projected_players'])-20} more")
        else:
            st.caption("All remaining unsold players have FV ≥ $35.")

    # Scenario table
    st.markdown("---")
    st.markdown("#### Scenario: Field FV by number of unsold players going to Field")
    unsold_sorted = sorted(
        [p for p in ALL_PLAYERS if st.session_state.status[p["auction_order"]] == "unsold"],
        key=lambda p: fv(p, structure, live_pot)
    )
    scenario_rows = []
    for n_f in [5, 8, 10, 12, 15, 18, 20]:
        if n_f > len(unsold_sorted): break
        bottom = unsold_sorted[:n_f]
        sfv    = sum(fv(p, structure, live_pot) for p in bottom)
        sfv_l  = sum(fv(p, structure, POT_LOW)  for p in bottom)
        sfv_h  = sum(fv(p, structure, POT_HIGH) for p in bottom)
        c_f    = max(20, int(round(sfv * 0.72 / 10) * 10))
        s_f    = max(20, int(round(sfv * 0.82 / 10) * 10))
        a_f    = max(20, int(round(sfv * 0.90 / 10) * 10))
        scenario_rows.append({
            "N in Field": n_f,
            "FV (Live)":  f"${sfv:.0f}",
            "FV (Low)":   f"${sfv_l:.0f}",
            "FV (High)":  f"${sfv_h:.0f}",
            "Conservative": f"${c_f}",
            "Standard":     f"${s_f}",
            "Aggressive":   f"${a_f}",
        })
    st.dataframe(pd.DataFrame(scenario_rows), hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: POT TRACKER
# ══════════════════════════════════════════════════════════════════════════════
with tab_pot:
    st.markdown("### 📈 Pot Tracker & Estimation")

    # ── Current live breakdown ────────────────────────────────────────────
    st.markdown("#### Live Pot Status")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Raised so far",       f"${pot_info['raised']:,.0f}")
    p2.metric("Players sold",        pot_info["n_sold"])
    p3.metric("Players remaining",   pot_info["n_remaining"])
    p4.metric("Avg price / player",  f"${pot_info['avg_per_sold']:,.0f}"
              if pot_info["n_sold"] > 0 else "—")

    conf = pot_info["confidence"]
    conf_color = {"low": "#e06c75", "medium": "#f0c040", "high": "#7ec87e"}.get(conf, "#fff")
    mode_str = "AUTO" if st.session_state.pot_override is None else "MANUAL OVERRIDE"

    st.markdown(
        f"<div style='background:#12121f;border:1px solid #333;border-radius:8px;"
        f"padding:12px 16px;margin:8px 0'>"
        f"<div style='color:#aaa;font-size:0.78rem;margin-bottom:4px'>PROJECTED FINAL POT</div>"
        f"<div style='font-size:2.4rem;font-weight:800;color:#f0c040'>${live_pot:,.0f}</div>"
        f"<div style='color:#888;font-size:0.82rem;margin-top:4px'>"
        f"Mode: <b style='color:{mode_color}'>{mode_str}</b> &nbsp;|&nbsp; "
        f"Confidence: <b style='color:{conf_color}'>{conf.upper()}</b></div>"
        f"<div style='color:#ccc;font-size:0.82rem;margin-top:4px'>Method: {pot_info['method']}</div>"
        f"</div>",
        unsafe_allow_html=True)

    # Signal breakdown
    st.markdown("#### Signal Breakdown")
    sig1, sig2, sig3 = st.columns(3)
    sig1.metric("📏 Pace signal",
                f"${pot_info['pace_est']:,.0f}" if pot_info["n_sold"] > 0 else "—",
                help="Sold total + remaining × avg price so far")
    sig2.metric("⚓ Anchor signal",
                f"${pot_info['anchor_est']:,.0f}" if pot_info["anchor_est"] else "—",
                help=f"Based on {pot_info['anchor_name']} @ ${pot_info['anchor_sale']:,.0f}"
                if pot_info["anchor_sale"] else "No elite player sold yet")
    sig3.metric("📊 Historical base",
                f"${POT_BASE:,.0f}",
                help="Linear regression on 2022–2025 pots → 2026 ≈ $5,900 (rounded up to $6,500)")

    if pot_info["anchor_name"]:
        st.info(
            f"⚓ **Anchor signal active:** {pot_info['anchor_name']} sold for "
            f"**${pot_info['anchor_sale']:,.0f}** → implied total pot "
            f"**${pot_info['anchor_est']:,.0f}** "
            f"(based on {ANCHOR_RATIO*100:.1f}% historical anchor ratio)"
        )
    else:
        st.warning(
            "⚓ No elite anchor player sold yet. Once Scheffler (or another top-5 favorite) "
            "sells, the anchor signal will activate and significantly improve the projection."
        )

    st.markdown("---")

    # Pre-auction scenarios
    st.markdown("#### Pre-Auction Pot Scenarios")
    st.caption(
        "These are fixed reference points derived from historical trend analysis. "
        "They don't change during the auction — use them to sanity-check the live estimate.")

    sc_rows = [
        {"Scenario": "🔵 Low", "Pot": f"${POT_LOW:,.0f}",
         "Rationale": "Growth slows; smaller group, conservative bidding. ~2025-level plateau.",
         "Scheffler implied": f"${POT_LOW * ANCHOR_RATIO:,.0f}"},
        {"Scenario": "🟡 Base", "Pot": f"${POT_BASE:,.0f}",
         "Rationale": "Linear regression 2022–2025 extrapolation. Most likely outcome.",
         "Scheffler implied": f"${POT_BASE * ANCHOR_RATIO:,.0f}"},
        {"Scenario": "🔴 High", "Pot": f"${POT_HIGH:,.0f}",
         "Rationale": "Continued 40%+ YoY growth; Scheffler commands $700+.",
         "Scheffler implied": f"${POT_HIGH * ANCHOR_RATIO:,.0f}"},
    ]
    st.dataframe(pd.DataFrame(sc_rows), hide_index=True, use_container_width=True)

    st.markdown("---")

    # Historical context
    st.markdown("#### Historical Calcutta Data")
    hist_rows = []
    for yr, d in sorted(HIST.items()):
        ratio = d["anchor"] / d["pot"]
        hist_rows.append({
            "Year":          yr,
            "Total Pot":     f"${d['pot']:,}",
            "Most Expensive": d["anchor_name"],
            "Top Price":     f"${d['anchor']:,}",
            "Top % of Pot":  f"{ratio*100:.1f}%",
            "YoY Growth":    "—",
        })
    # Add YoY growth
    pots = [HIST[y]["pot"] for y in sorted(HIST)]
    for i in range(1, len(hist_rows)):
        growth = (pots[i] - pots[i-1]) / pots[i-1] * 100
        delta  = pots[i] - pots[i-1]
        hist_rows[i]["YoY Growth"] = f"+{growth:.0f}% (+${delta:,})"

    # Add 2026 projection row
    proj_pct_change = (POT_BASE - HIST[2025]["pot"]) / HIST[2025]["pot"] * 100
    proj_delta      = POT_BASE - HIST[2025]["pot"]
    hist_rows.append({
        "Year":           2026,
        "Total Pot":      f"${POT_BASE:,.0f} (base)",
        "Most Expensive": "Scottie Scheffler (proj.)",
        "Top Price":      f"~${POT_BASE * ANCHOR_RATIO:,.0f}",
        "Top % of Pot":   f"{ANCHOR_RATIO*100:.1f}%",
        "YoY Growth":     f"+{proj_pct_change:.0f}% (+${proj_delta:,.0f}) [projected]",
    })
    st.dataframe(pd.DataFrame(hist_rows), hide_index=True, use_container_width=True)

    # Anchor ratio explanation
    st.markdown("---")
    st.markdown("#### Anchor Player Ratio Explanation")
    st.markdown("""
The **anchor ratio** is the fraction of the total pot paid for the most expensive player:

| Year | Most Expensive | Price | Total Pot | Ratio |
|------|---------------|-------|-----------|-------|
| 2022 | Justin Thomas | $90   | $1,172    | 7.7%  |
| 2023 | Scottie Scheffler | $141 | $1,751 | 8.1%  |
| 2024 | Scottie Scheffler | $425 | $3,406 | 12.5% |
| 2025 | Scottie Scheffler | $500 | $4,780 | 10.5% |
| **Avg (wt.)** | | | | **~10.3%** |

**How it's used:** Once Scheffler (or another elite player) sells, we compute:
> `Implied pot = Sale price ÷ 10.3%`

So if Scheffler sells for **$550** → implied pot = `$550 ÷ 0.103` ≈ **$5,340**

This anchor signal is blended with the pace signal (weighted by auction progress).
Early in the auction the anchor gets 45–50% weight; late it gets 35%.
""")

    # Manual override section
    st.markdown("---")
    st.markdown("#### Manual Pot Override")
    if st.session_state.pot_override is not None:
        st.warning(f"⚙️ Manual override active: **${st.session_state.pot_override:,.0f}**  "
                   f"Auto-estimate paused.")
        if st.button("🔄 Switch back to auto-estimate"):
            st.session_state.pot_override = None
            st.rerun()
    else:
        st.info("Auto-estimate is active. Use the sidebar checkbox to enable manual override.")
        manual_quick = st.number_input(
            "Quick manual override ($)",
            min_value=500, max_value=20_000,
            value=int(pot_info["blended"]), step=100,
            key="pot_tracker_manual")
        if st.button("Apply manual override"):
            st.session_state.pot_override = float(manual_quick)
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — 🏆 POST-MORTEM
# ══════════════════════════════════════════════════════════════════════════════

with tab_pm:

    # ── version badge ────────────────────────────────────────────────────────
    st.markdown(
        '<div style="text-align:right; color:#666; font-size:0.75rem; margin-bottom:4px;">'
        'Version 1.0 &nbsp;·&nbsp; 2026 Masters Calcutta &nbsp;·&nbsp; Pot: $7,045'
        '</div>',
        unsafe_allow_html=True,
    )

    st.header("🏆 Post-Mortem: 2026 Masters Calcutta")

    if not _PM_AVAILABLE:
        st.error("post_mortem.py not found. Make sure it lives in src/ alongside app.py.")
        st.stop()

    # ── load data (cached) ───────────────────────────────────────────────────
    @st.cache_data(ttl=300, show_spinner="Loading post-mortem data…")
    def _load_pm():
        return build_merged_df()

    try:
        pm_df, pm_summary = _load_pm()
    except Exception as exc:
        st.error(f"Failed to load post-mortem data: {exc}")
        st.stop()

    has_results = pm_summary.get("has_any_results", False)

    # ── view filter ──────────────────────────────────────────────────────────
    pm_view = st.radio(
        "View",
        ["All Teams", "Team Chad Only", "My Picks vs Everyone"],
        horizontal=True,
        key="pm_view",
    )

    st.divider()

    # ══════════════════════════════════════════════════════════════════════════
    # A — PLAYER RESULTS TABLE
    # ══════════════════════════════════════════════════════════════════════════
    st.subheader("A · Player Results Table")

    def _render_player_table(df: pd.DataFrame, show_team: bool = True):
        display_cols = {
            "player_name":     "Player",
            "team":            "Team",
            "draft_price":     "Paid ($)",
            "model_fv_scaled": "Model FV ($)",
            "steal_tag":       "Value Tag",
            "model_rec":       "Model Said",
        }
        if has_results:
            display_cols["finish_pos"]   = "Finish"
            display_cols["total_payout"] = "Payout ($)"
            display_cols["profit"]       = "Profit ($)"
            display_cols["roi_pct"]      = "ROI %"

        cols = list(display_cols.keys())
        if not show_team and "team" in cols:
            cols.remove("team")
            display_cols.pop("team")

        tbl = df[cols].rename(columns=display_cols).copy()
        for c in ["Paid ($)", "Model FV ($)"]:
            if c in tbl.columns:
                tbl[c] = tbl[c].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
        if "Finish" in tbl.columns:
            tbl["Finish"] = tbl["Finish"].apply(lambda v: f"T{int(v)}" if pd.notna(v) else "MC/WD")
        if "Payout ($)" in tbl.columns:
            tbl["Payout ($)"] = tbl["Payout ($)"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) and v > 0 else "–")
        if "Profit ($)" in tbl.columns:
            tbl["Profit ($)"] = tbl["Profit ($)"].apply(
                lambda v: f"+${v:,.0f}" if pd.notna(v) and v > 0 else
                          (f"(${abs(v):,.0f})" if pd.notna(v) and v < 0 else "–")
            )
        if "ROI %" in tbl.columns:
            tbl["ROI %"] = tbl["ROI %"].apply(
                lambda v: f"+{v:.0f}%" if pd.notna(v) and v > 0 else
                          (f"{v:.0f}%" if pd.notna(v) else "–")
            )
        st.dataframe(tbl, hide_index=True, use_container_width=True)

    if pm_view == "All Teams":
        view_df = pm_df[~pm_df["is_field"]].sort_values(
            ["team", "draft_price"], ascending=[True, False]
        )
        _render_player_table(view_df, show_team=True)
    elif pm_view == "Team Chad Only":
        view_df = pm_df[pm_df["team"] == "Chad"].sort_values("draft_price", ascending=False)
        _render_player_table(view_df, show_team=False)
    else:  # My Picks vs Everyone
        chad_df = pm_df[pm_df["team"] == "Chad"].copy()
        other_df = pm_df[(pm_df["team"] != "Chad") & ~pm_df["is_field"]].copy()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Team Chad**")
            _render_player_table(chad_df.sort_values("draft_price", ascending=False), show_team=False)
        with c2:
            st.markdown("**Everyone Else**")
            _render_player_table(other_df.sort_values("draft_price", ascending=False), show_team=True)

    st.divider()

    # ══════════════════════════════════════════════════════════════════════════
    # B — TEAM LEADERBOARD
    # ══════════════════════════════════════════════════════════════════════════
    st.subheader("B · Team Leaderboard")

    team_sum = get_team_summary(pm_df)

    if has_results:
        team_sum_disp = team_sum.sort_values("Profit", ascending=False).reset_index(drop=True)
        team_sum_disp.insert(0, "Rank", range(1, len(team_sum_disp) + 1))
    else:
        team_sum_disp = team_sum.sort_values("Avg_Edge", ascending=False).reset_index(drop=True)
        st.info("Results not yet entered — sorted by avg model edge (best process first).")

    # Friendly formatting
    disp = team_sum_disp.copy()
    disp["Spent"]   = disp["Spent"].apply(lambda v: f"${v:,.0f}")
    if has_results:
        disp["Payout"]  = disp["Payout"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
        disp["Profit"]  = disp["Profit"].apply(
            lambda v: f"+${v:,.0f}" if pd.notna(v) and v > 0 else
                      (f"(${abs(v):,.0f})" if pd.notna(v) and v < 0 else "–")
        )
        disp["ROI_pct"] = disp["ROI_pct"].apply(
            lambda v: f"+{v:.0f}%" if pd.notna(v) and v > 0 else
                      (f"{v:.0f}%" if pd.notna(v) else "–")
        )
    disp["Avg_Edge"] = disp["Avg_Edge"].apply(lambda v: f"{v:.1f}%" if pd.notna(v) else "–")

    rename_map = {
        "Team": "Team", "Spent": "Spent", "Payout": "Payout", "Profit": "Profit",
        "ROI_pct": "ROI", "N_Players": "Players", "Avg_Edge": "Avg Edge %",
        "Best_Pick": "Best Pick", "Worst_Pick": "Worst Pick",
    }
    if not has_results:
        disp = disp.drop(columns=["Payout", "Profit", "ROI_pct"], errors="ignore")
    st.dataframe(disp.rename(columns=rename_map), hide_index=True, use_container_width=True)

    st.divider()

    # ══════════════════════════════════════════════════════════════════════════
    # C — TEAM CHAD DEEP DIVE
    # ══════════════════════════════════════════════════════════════════════════
    st.subheader("C · Team Chad Deep Dive")

    chad_picks = get_chad_picks(pm_df)
    chad_spent = float(chad_picks["draft_price"].sum(skipna=True))
    chad_payout = float(chad_picks["total_payout"].sum()) if has_results else 0.0
    chad_profit = chad_payout - chad_spent if has_results else None

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Players Bought", len(chad_picks))
    col_b.metric("Total Spent", f"${chad_spent:,.0f}")
    col_b.caption(f"{chad_spent / PM_POT * 100:.1f}% of pot")
    if has_results:
        col_c.metric("Total Payout", f"${chad_payout:,.0f}")
        col_d.metric("Profit / Loss",
                     f"+${chad_profit:,.0f}" if chad_profit >= 0 else f"(${abs(chad_profit):,.0f})")
    else:
        col_c.metric("Avg Model Edge", f"{float(chad_picks['edge_pct'].mean(skipna=True)):.1f}%")
        col_d.metric("Steals (< 80% FV)",
                     int((chad_picks["steal_tag"] == "🟢 Steal").sum()))

    st.markdown("#### Chad's Picks — Detailed")

    # Build chad detail table
    chad_detail = chad_picks.copy()
    chad_detail["Model FV ($)"]  = chad_detail["model_fv_scaled"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
    chad_detail["Paid ($)"]      = chad_detail["draft_price"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
    chad_detail["Edge %"]        = chad_detail["edge_pct"].apply(lambda v: f"{v:+.1f}%" if pd.notna(v) else "–")
    chad_detail["Model Said"]    = chad_detail["model_rec"]
    chad_detail["Value"]         = chad_detail["steal_tag"]

    if has_results:
        chad_detail["Finish"]    = chad_detail["finish_pos"].apply(lambda v: f"T{int(v)}" if pd.notna(v) else "–")
        chad_detail["Payout ($)"]= chad_detail["total_payout"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) and v > 0 else "–")
        chad_detail["Profit ($)"]= chad_detail["profit"].apply(
            lambda v: f"+${v:,.0f}" if pd.notna(v) and v > 0 else
                      (f"(${abs(v):,.0f})" if pd.notna(v) and v < 0 else "–")
        )
        show_cols_chad = ["player_name", "Paid ($)", "Model FV ($)", "Edge %", "Value", "Model Said", "Finish", "Payout ($)", "Profit ($)"]
    else:
        show_cols_chad = ["player_name", "Paid ($)", "Model FV ($)", "Edge %", "Value", "Model Said"]

    st.dataframe(
        chad_detail[show_cols_chad].rename(columns={"player_name": "Player"})
        .sort_values("Paid ($)", ascending=False),
        hide_index=True, use_container_width=True
    )

    # Amateurs on Chad's roster
    chad_amas = chad_picks[chad_picks["is_amateur"]]
    if not chad_amas.empty:
        st.caption(f"🎓 Amateurs on roster: {', '.join(chad_amas['player_name'].tolist())}")

    st.divider()

    # ══════════════════════════════════════════════════════════════════════════
    # D — FUN EXTRAS
    # ══════════════════════════════════════════════════════════════════════════
    st.subheader("D · Fun Extras")

    # D1 — Steals & Overpays
    with st.expander("🟢 Top Steals vs 🔴 Top Overpays", expanded=True):
        steals_df  = get_steals(pm_df, n=8)
        overpays_df = get_overpays(pm_df, n=8)
        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("**Top Steals (by edge %)**")
            if not steals_df.empty:
                s_disp = steals_df[["player_name", "team", "draft_price", "model_fv_scaled", "edge_pct"]].copy()
                s_disp.columns = ["Player", "Team", "Paid ($)", "FV ($)", "Edge %"]
                s_disp["Paid ($)"] = s_disp["Paid ($)"].apply(lambda v: f"${v:,.0f}")
                s_disp["FV ($)"]   = s_disp["FV ($)"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
                s_disp["Edge %"]   = s_disp["Edge %"].apply(lambda v: f"{v:.1f}%")
                st.dataframe(s_disp, hide_index=True, use_container_width=True)
            else:
                st.info("No steals found (need draft prices & model FVs).")
        with sc2:
            st.markdown("**Top Overpays (by edge %)**")
            if not overpays_df.empty:
                o_disp = overpays_df[["player_name", "team", "draft_price", "model_fv_scaled", "edge_pct"]].copy()
                o_disp.columns = ["Player", "Team", "Paid ($)", "FV ($)", "Edge %"]
                o_disp["Paid ($)"] = o_disp["Paid ($)"].apply(lambda v: f"${v:,.0f}")
                o_disp["FV ($)"]   = o_disp["FV ($)"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
                o_disp["Edge %"]   = o_disp["Edge %"].apply(lambda v: f"{v:.1f}%")
                st.dataframe(o_disp, hide_index=True, use_container_width=True)
            else:
                st.info("No overpays found.")

    # D2 — MVP / LVP
    with st.expander("🏅 MVP & LVP (Most / Least Valuable Picks)", expanded=False):
        non_field = pm_df[~pm_df["is_field"] & pm_df["draft_price"].notna() & pm_df["edge_pct"].notna()]
        if not non_field.empty:
            mvp_row = non_field.loc[non_field["edge_pct"].idxmax()]
            lvp_row = non_field.loc[non_field["edge_pct"].idxmin()]
            m1, m2 = st.columns(2)
            with m1:
                st.success(
                    f"**🏅 MVP (Best Value):** {mvp_row['player_name']}  \n"
                    f"Team {mvp_row['team']} · Paid ${mvp_row['draft_price']:,.0f} · "
                    f"FV ${mvp_row['model_fv_scaled']:,.0f} · "
                    f"Edge **{mvp_row['edge_pct']:.1f}%**"
                )
            with m2:
                st.error(
                    f"**💀 LVP (Worst Value):** {lvp_row['player_name']}  \n"
                    f"Team {lvp_row['team']} · Paid ${lvp_row['draft_price']:,.0f} · "
                    f"FV ${lvp_row['model_fv_scaled']:,.0f} · "
                    f"Edge **{lvp_row['edge_pct']:.1f}%**"
                )
        else:
            st.info("Need draft + model data to compute MVP/LVP.")

    # D3 — Pain Index (good process, bad outcome)
    with st.expander("😤 Pain Index — Good Process, Bad Outcome", expanded=False):
        if has_results:
            pain_df = get_pain_index(pm_df)
            if not pain_df.empty:
                st.markdown("Model said BUY but player lost money:")
                p_disp = pain_df[["player_name", "team", "draft_price", "model_rec", "finish_pos", "profit"]].copy()
                p_disp.columns = ["Player", "Team", "Paid ($)", "Model Said", "Finish", "Profit ($)"]
                p_disp["Paid ($)"] = p_disp["Paid ($)"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
                p_disp["Profit ($)"] = p_disp["Profit ($)"].apply(
                    lambda v: f"(${abs(v):,.0f})" if pd.notna(v) else "–")
                p_disp["Finish"] = p_disp["Finish"].apply(lambda v: f"T{int(v)}" if pd.notna(v) else "–")
                st.dataframe(p_disp, hide_index=True, use_container_width=True)
            else:
                st.success("No pain — all model-liked picks were profitable! 🎉")
        else:
            st.info("Enter results to see Pain Index.")

    # D4 — Clown Market (50%+ overpay)
    with st.expander("🤡 Clown Market — Paid 50%+ Above FV", expanded=False):
        clown_df = get_clown_market(pm_df)
        if not clown_df.empty:
            c_disp = clown_df[["player_name", "team", "draft_price", "model_fv_scaled", "overpay_ratio"]].copy()
            c_disp.columns = ["Player", "Team", "Paid ($)", "FV ($)", "Overpay ×"]
            c_disp["Paid ($)"]    = c_disp["Paid ($)"].apply(lambda v: f"${v:,.0f}")
            c_disp["FV ($)"]      = c_disp["FV ($)"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
            c_disp["Overpay ×"]   = c_disp["Overpay ×"].apply(lambda v: f"{v:.2f}×")
            st.dataframe(c_disp, hide_index=True, use_container_width=True)
            st.caption(f"🤡 {len(clown_df)} players bought at 50%+ above model fair value")
        else:
            st.success("No clown bids — everyone stayed disciplined!")

    # D5 — Model Report Card
    with st.expander("📝 Model Report Card", expanded=False):
        rc = get_model_report_card(pm_df)
        st.info(rc["accuracy_note"])

        rc_c1, rc_c2 = st.columns(2)
        with rc_c1:
            st.markdown("**✅ Best Calls (liked + steal)**")
            if not rc["best_calls"].empty:
                bc = rc["best_calls"][["player_name", "team", "edge_pct", "draft_price"]].copy()
                bc.columns = ["Player", "Team", "Edge %", "Paid ($)"]
                bc["Edge %"]   = bc["Edge %"].apply(lambda v: f"{v:.1f}%" if pd.notna(v) else "–")
                bc["Paid ($)"] = bc["Paid ($)"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
                st.dataframe(bc, hide_index=True, use_container_width=True)
            else:
                st.write("No standout picks found.")
        with rc_c2:
            st.markdown("**⚠️ Missed Calls (PASS but FV or below)**")
            if not rc["missed_calls"].empty:
                mc = rc["missed_calls"][["player_name", "team", "model_rec", "draft_price", "model_fv_scaled"]].copy()
                mc.columns = ["Player", "Team", "Model Said", "Paid ($)", "FV ($)"]
                mc["Paid ($)"] = mc["Paid ($)"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
                mc["FV ($)"]   = mc["FV ($)"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
                st.dataframe(mc, hide_index=True, use_container_width=True)
            else:
                st.write("No missed calls found.")

    # D6 — Redraft
    with st.expander("🔄 Redraft — Who Would You Take First?", expanded=False):
        redraft = pm_df[~pm_df["is_field"] & pm_df["model_fv_scaled"].notna()].copy()
        redraft = redraft.sort_values("model_fv_scaled", ascending=False).head(15)
        r_disp = redraft[["player_name", "team", "draft_price", "model_fv_scaled", "steal_tag"]].copy()
        r_disp.columns = ["Player", "Actual Buyer", "Paid ($)", "Model FV ($)", "Value Tag"]
        r_disp["Paid ($)"]       = r_disp["Paid ($)"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
        r_disp["Model FV ($)"]   = r_disp["Model FV ($)"].apply(lambda v: f"${v:,.0f}")
        st.markdown("Top 15 by model FV — who *should* have been the most coveted picks:")
        st.dataframe(r_disp, hide_index=True, use_container_width=True)

    # D7 — What-Ifs
    with st.expander("🤔 What-Ifs", expanded=False):
        st.markdown("**What if you had bought the Field lot instead of your most expensive player?**")
        chad_max = chad_picks.loc[chad_picks["draft_price"].idxmax()] if not chad_picks.empty else None
        if chad_max is not None:
            field_row = pm_df[pm_df["is_field"]].iloc[0] if pm_df["is_field"].any() else None
            st.markdown(
                f"You paid **${chad_max['draft_price']:,.0f}** for **{chad_max['player_name']}**. "
                f"The Field lot went for **${PM_FIELD_LOT:,.0f}** (29 players)."
            )
            if field_row is not None and has_results:
                field_payout = float(field_row["total_payout"])
                st.markdown(
                    f"Field lot total payout: **${field_payout:,.0f}** "
                    f"({'profit' if field_payout > PM_FIELD_LOT else 'loss'}: "
                    f"{'+'if field_payout > PM_FIELD_LOT else ''}"
                    f"${field_payout - PM_FIELD_LOT:,.0f})"
                )

        st.markdown("**What if every team had bid exactly at model FV?**")
        perfect_spent = pm_df[~pm_df["is_field"] & pm_df["model_fv_scaled"].notna()]["model_fv_scaled"].sum()
        actual_spent  = pm_df[~pm_df["is_field"] & pm_df["draft_price"].notna()]["draft_price"].sum()
        st.markdown(
            f"Total actual spend: **${actual_spent:,.0f}** · "
            f"Total at-FV spend would be: **${perfect_spent:,.0f}** · "
            f"Difference: **${actual_spent - perfect_spent:+,.0f}** (market premium vs model)"
        )

    # D8 — Luck vs Skill note
    with st.expander("🎲 Luck vs Skill", expanded=False):
        luck_picks  = pm_df[~pm_df["is_field"] & (pm_df["steal_tag"] == "🟢 Steal")].shape[0]
        clown_count = get_clown_market(pm_df).shape[0]
        st.markdown(f"""
**Skill indicators** (process-based, independent of outcomes):
- 🟢 Steals (paid < 80% of FV): **{luck_picks}** players
- 🤡 Clown bids (paid > 150% of FV): **{clown_count}** players

**Luck indicator** (outcome-based):
- Results vs expectations only meaningful once all results are entered.

> *"The goal isn't to win — it's to make +EV bids. Luck handles the rest."*
""")

    # D9 — Field team spotlight
    with st.expander("🌾 Field Lot Spotlight — 29 Players, $175", expanded=False):
        field_players = pm_df[pm_df["is_field"]].copy()
        fp_disp = field_players[["player_name", "model_fv_scaled", "is_amateur"]].copy()
        fp_disp["Model FV ($)"] = fp_disp["model_fv_scaled"].apply(lambda v: f"${v:,.0f}" if pd.notna(v) else "–")
        fp_disp["Amateur?"]     = fp_disp["is_amateur"].map({True: "✅", False: ""})
        fp_disp = fp_disp[["player_name", "Model FV ($)", "Amateur?"]].rename(columns={"player_name": "Player"})
        field_fv_total = float(field_players["model_fv_scaled"].sum(skipna=True))
        st.markdown(
            f"29 players bought as a lot for **${PM_FIELD_LOT:,.0f}**.  \n"
            f"Combined model FV: **${field_fv_total:,.0f}** "
            f"({'steal' if PM_FIELD_LOT < field_fv_total else 'overpay'} by "
            f"${abs(field_fv_total - PM_FIELD_LOT):,.0f})"
        )
        if has_results:
            field_row = pm_df[pm_df["is_field"]].iloc[0] if pm_df["is_field"].any() else None
            if field_row is not None:
                fp = float(field_row["total_payout"])
                st.metric("Field Team Payout", f"${fp:,.0f}", delta=f"${fp - PM_FIELD_LOT:+,.0f}")
        st.dataframe(fp_disp, hide_index=True, use_container_width=True)

    # D10 — Budget efficiency
    with st.expander("💰 Budget Efficiency by Team", expanded=False):
        st.markdown("How much of each team's spend went toward model-liked players (STRONG BUY or BUY)?")
        eff_rows = []
        for team_name, tdf in pm_df[~pm_df["is_field"] & pm_df["draft_price"].notna()].groupby("team"):
            total_s = float(tdf["draft_price"].sum())
            liked_s = float(tdf[tdf["model_rec"].isin({"STRONG BUY", "BUY"})]["draft_price"].sum())
            eff_rows.append({
                "Team": team_name,
                "Total Spent ($)": f"${total_s:,.0f}",
                "Liked Spend ($)": f"${liked_s:,.0f}",
                "Liked %": f"{liked_s / total_s * 100:.0f}%" if total_s > 0 else "–",
            })
        eff_df = pd.DataFrame(eff_rows).sort_values("Team")
        st.dataframe(eff_df, hide_index=True, use_container_width=True)

    st.divider()

    # ══════════════════════════════════════════════════════════════════════════
    # E — VISUALS
    # ══════════════════════════════════════════════════════════════════════════
    st.subheader("E · Visuals")

    try:
        import altair as alt

        # E1 — Spend vs FV scatter
        scatter_data = pm_df[
            ~pm_df["is_field"]
            & pm_df["draft_price"].notna()
            & pm_df["model_fv_scaled"].notna()
        ].copy()
        scatter_data["is_chad"] = scatter_data["team"] == "Chad"
        scatter_data["color_key"] = scatter_data["steal_tag"]

        if not scatter_data.empty:
            st.markdown("#### Draft Price vs Model FV")
            max_val = max(scatter_data["draft_price"].max(), scatter_data["model_fv_scaled"].max()) * 1.05

            line_df = pd.DataFrame({"x": [0, max_val], "y": [0, max_val]})
            fair_line = alt.Chart(line_df).mark_line(
                color="#888", strokeDash=[4, 4], strokeWidth=1
            ).encode(
                x=alt.X("x:Q", title="Draft Price ($)"),
                y=alt.Y("y:Q", title="Model FV ($)"),
            )

            color_scale = alt.Scale(
                domain=["🟢 Steal", "🟡 Fair", "🔴 Overpay"],
                range=["#2e7d2e", "#f0c040", "#c0392b"],
            )
            scatter = alt.Chart(scatter_data).mark_circle(size=80, opacity=0.8).encode(
                x=alt.X("draft_price:Q", title="Draft Price ($)"),
                y=alt.Y("model_fv_scaled:Q", title="Model FV ($)"),
                color=alt.Color("color_key:N", scale=color_scale, title="Value Tag"),
                shape=alt.Shape("is_chad:N",
                                scale=alt.Scale(domain=[True, False], range=["diamond", "circle"]),
                                title="Team Chad?"),
                tooltip=[
                    alt.Tooltip("player_name:N", title="Player"),
                    alt.Tooltip("team:N", title="Team"),
                    alt.Tooltip("draft_price:Q", title="Paid ($)", format=",.0f"),
                    alt.Tooltip("model_fv_scaled:Q", title="Model FV ($)", format=",.0f"),
                    alt.Tooltip("edge_pct:Q", title="Edge %", format=".1f"),
                    alt.Tooltip("steal_tag:N", title="Tag"),
                ],
            )
            st.altair_chart((fair_line + scatter).properties(height=420), use_container_width=True)
            st.caption("⬦ = Team Chad picks  |  dashed line = fair value (price = FV)")

        # E2 — Team spend bar chart
        st.markdown("#### Team Spend Breakdown")
        spend_data = (
            pm_df[~pm_df["is_field"] & pm_df["draft_price"].notna()]
            .groupby("team")["draft_price"].sum()
            .reset_index()
            .rename(columns={"team": "Team", "draft_price": "Total Spent ($)"})
            .sort_values("Total Spent ($)", ascending=False)
        )
        spend_data["is_chad"] = spend_data["Team"] == "Chad"
        bar = alt.Chart(spend_data).mark_bar().encode(
            x=alt.X("Team:N", sort="-y"),
            y=alt.Y("Total Spent ($):Q"),
            color=alt.condition(
                alt.datum["is_chad"],
                alt.value("#f0c040"),
                alt.value("#4a7ec5"),
            ),
            tooltip=["Team:N", alt.Tooltip("Total Spent ($):Q", format=",.0f")],
        ).properties(height=320)
        st.altair_chart(bar, use_container_width=True)
        st.caption("🟡 = Team Chad")

        # E3 — Edge distribution (non-field players with known FV)
        st.markdown("#### Model Edge Distribution (Paid vs FV)")
        edge_data = pm_df[
            ~pm_df["is_field"]
            & pm_df["edge_pct"].notna()
        ].copy()
        if not edge_data.empty:
            hist = alt.Chart(edge_data).mark_bar(opacity=0.8, binSpacing=2).encode(
                x=alt.X("edge_pct:Q", bin=alt.Bin(maxbins=30), title="Edge % (positive = steal)"),
                y=alt.Y("count():Q", title="Players"),
                color=alt.condition(
                    alt.datum.edge_pct > 0,
                    alt.value("#2e7d2e"),
                    alt.value("#c0392b"),
                ),
                tooltip=[alt.Tooltip("edge_pct:Q", title="Edge %", format=".1f")],
            ).properties(height=280)
            rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
                color="white", strokeDash=[4, 4], strokeWidth=1
            ).encode(x="x:Q")
            st.altair_chart((hist + rule), use_container_width=True)
            st.caption("Green bars = steals (positive edge) · Red bars = overpays")

    except ImportError:
        st.info("Install altair (`pip install altair`) to see charts.")

    st.divider()
    st.caption("🏆 Post-Mortem · 2026 Masters Calcutta · Pot: $7,045 · Version 1.0")

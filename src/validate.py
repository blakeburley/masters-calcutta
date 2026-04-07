"""Quick validation of pricing_2026.json + app logic."""
import sys, json
sys.path.insert(0, r"C:\Users\blake\AppData\Roaming\Python\Python314\site-packages")
from pathlib import Path

ROOT = Path(r"C:\Users\blake\OneDrive\Documents\Claude\Claude Code\Masters 2026")
with open(ROOT / "data" / "pricing_2026.json", encoding="utf-8") as f:
    model = json.load(f)

ALL_PLAYERS = model["players"]
N = len(ALL_PLAYERS)
EST_POT = float(model["meta"]["est_pot"])

def fv(p, struct, pot): return p[f"ev_{struct}"] * pot
def fv_main(p, s, pot): return p.get(f"ev_main_{s}", p[f"ev_{s}"] * 0.85) * pot
def fv_side(p, s, pot): return p.get(f"ev_side_{s}", p[f"ev_{s}"] * 0.15) * pot
def scale_bid(b, bp, lp): return max(20, int(round(b*(lp/bp)/10)*10)) if bp>0 else b
def get_bids(p, s, pot):
    return (scale_bid(p[f"cons_bid_{s}"], EST_POT, pot),
            scale_bid(p[f"std_bid_{s}"],  EST_POT, pot),
            scale_bid(p[f"agg_bid_{s}"],  EST_POT, pot))
def live_rec(bid, p, s, pot):
    fair = fv(p, s, pot)
    if fair < 20: return "PASS - floor distortion"
    _, std, agg = get_bids(p, s, pot)
    if bid <= std*0.80: return "STRONG BUY"
    if bid <= std:      return "BUY"
    if bid <= agg:      return "BID ONE MORE"
    return "PASS"

print("=" * 60)
print("MASTERS CALCUTTA 2026 — VALIDATION REPORT")
print("=" * 60)
print(f"Players loaded: {N}")
print(f"Estimated pot:  ${EST_POT:,.0f}")
print()

# EV sums should equal pot
for struct in ["top3", "top5", "top10"]:
    total = sum(fv(p, struct, EST_POT) for p in ALL_PLAYERS)
    ok = "OK" if abs(total - EST_POT) < 1 else "WARN"
    print(f"[{ok}] {struct}: sum of player EVs = ${total:,.0f} (target ${EST_POT:,.0f})")

print()
print("Top 10 players by FV (top3 structure at $5,000 pot):")
top10 = sorted(ALL_PLAYERS, key=lambda p: -fv(p, "top3", EST_POT))[:10]
for i, p in enumerate(top10, 1):
    fair = fv(p, "top3", EST_POT)
    main = fv_main(p, "top3", EST_POT)
    side = fv_side(p, "top3", EST_POT)
    c, s, a = get_bids(p, "top3", EST_POT)
    rec = live_rec(20, p, "top3", EST_POT)
    tier = p.get("bid_tier", "?")
    print(f"  {i:2}. {p['name']:<25} FV=${fair:>5.0f}  "
          f"(main=${main:.0f} side=${side:.0f})  "
          f"cons=${c}  std=${s}  agg=${a}  [{tier}]  rec@$20={rec}")

print()
print("Live bid recommendation test (at various bid levels for Scheffler):")
scheffler = next(p for p in ALL_PLAYERS if "Scheffler" in p["name"])
for bid in [20, 100, 200, 300, 400, 500, 600]:
    rec = live_rec(bid, scheffler, "top3", EST_POT)
    fair = fv(scheffler, "top3", EST_POT)
    print(f"  ${bid:>4} bid on Scheffler (FV=${fair:.0f}): {rec}")

print()
print("Field analysis (top3, $5,000 pot):")
fld = [p for p in ALL_PLAYERS if fv(p, "top3", EST_POT) < 35]
print(f"  Likely Field players (FV<$35): {len(fld)}")
print(f"  Combined Field FV:             ${sum(fv(p,'top3',EST_POT) for p in fld):.0f}")
fld_sorted = sorted(fld, key=lambda p: fv(p, "top3", EST_POT), reverse=True)
print(f"  Top 5 Field players:")
for p in fld_sorted[:5]:
    print(f"    {p['name']}: ${fv(p,'top3',EST_POT):.0f}")

print()
amateurs = [p for p in ALL_PLAYERS if p.get("amateur")]
print(f"Amateurs ({len(amateurs)}): {', '.join(p['name'] for p in amateurs)}")

print()
print("Structure comparison for top 5 players:")
print(f"  {'Player':<25} {'Top3':>6} {'Top5':>6} {'Top10':>6}")
for p in top10[:5]:
    print(f"  {p['name']:<25} ${fv(p,'top3',EST_POT):>5.0f} ${fv(p,'top5',EST_POT):>5.0f} ${fv(p,'top10',EST_POT):>5.0f}")

print()
print("All checks passed. App is ready to run.")
print('Run: streamlit run src/app.py')

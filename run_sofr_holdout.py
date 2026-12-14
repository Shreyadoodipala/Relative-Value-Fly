"""
Stage 5 - SOFR holdout run, frozen settings (D11-D13). Mirrors notebook 04 exactly but on the
SOFR strategy: PCA windows = warm_up + holdout, trade window = holdout, window end 31 Dec 2025.
Run once. Writes step9_sofr_* outputs and prints every acceptance check.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
import pricing, pca, backtest  # noqa: E402

CLEAN = ROOT / "data" / "clean"

CURVE, TRADE_WINDOW = "sofr", "holdout"
WINDOWS = pca.STRATEGY_WINDOWS[CURVE]["pca_windows"]
print(f"PCA windows feeding the holdout: {WINDOWS}; trade window: {TRADE_WINDOW}; "
      f"window end {backtest.WINDOW_END[CURVE].date()}")

vals = pd.read_csv(CLEAN / f"step4_{CURVE}_values_clean.csv", index_col="date", parse_dates=["date"])
info = pd.read_csv(CLEAN / f"step4_{CURVE}_info_clean.csv", index_col="date", parse_dates=["date"])
fwd = pca.load_forwards(CLEAN / f"step7_{CURVE}_forwards.csv")
pca_df = pd.read_csv(CLEAN / f"step8_{CURVE}_pca.csv", index_col="signal_date",
                     parse_dates=["signal_date", "lookback_start"])
curves = backtest.build_curves(vals, info, fwd, CURVE, WINDOWS)
print(f"{CURVE.upper()} {TRADE_WINDOW}: {len(curves)} priced curves built; "
      f"{int(pca_df.pca_eligible.sum())} PCA-eligible signal dates")

# ---- index-switch safeguard: no daily change ever crosses the LIBOR->SOFR switch and the
#      30 Jun 2021 -> 1 Jul 2021 warm-up/holdout boundary is never bridged (D1b, D12 pairs rule).
pairs = pca.build_pairs(fwd, WINDOWS)
cross = pairs[pairs["valid"] & (pairs["window"] != fwd["window"].shift(1).reindex(pairs.index))]
boundary = pairs.loc[pairs.index == pd.Timestamp("2021-07-01")]
print("\n--- index-switch safeguard ---")
print(f"valid pairs that cross a window boundary: {len(cross)} (must be 0)")
if len(boundary):
    print(f"30 Jun -> 1 Jul 2021 pair valid flag: {bool(boundary['valid'].iloc[0])} (must be False)")
assert len(cross) == 0, "a valid pair crosses the index switch"

# ============================ Stage A - signals (main: direction) ============================
sig = backtest.build_signals(fwd, pca_df, WINDOWS, sizing="direction")
ok = sig[sig.signal_ok]
print("\n--- Stage A: signals ---")
print(f"signals formed: {len(ok)} of {len(sig)} scheduled | z observations {ok.z_obs.min()}-{ok.z_obs.max()} | "
      f"min fly sd {ok.fly_sd_bp.min():.2f}bp")
print(f"a=+1 (receive belly): {int((ok.a>0).sum())} | a=-1 (pay belly): {int((ok.a<0).sum())} | "
      f"a=0: {int((ok.a==0).sum())} | sign changes: {int((np.sign(ok.a).diff().fillna(0)!=0).sum())}")

# ============================ Stage B - backtest run ============================
res = backtest.run_backtest(fwd, curves, sig, CURVE, TRADE_WINDOW)
ev = res["events"]
print("\n--- Stage B: event log ---")
print(ev.event.value_counts().to_string())
print(ev[ev.event.isin(["cancelled", "liquidated", "unliquidated"])].to_string(index=False))

# ============================ Stage C - trades, held gross DV01 ============================
tr = res["trades"]
first_exec = tr["date"].min()
print("\n--- Stage C: first execution", first_exec.date(), "---")
print(tr[tr.date == first_exec][["fly", "leg", "side", "signed_dv01", "notional", "rate_pct",
                                 "annuity", "cost"]].to_string(index=False))
held = res["ledger"]["held_gross_dv01"].unstack("fly")
held = held[(held > 0).any(axis=1)]
print("held gross DV01 between rolls ($/bp; entry = 10,000):")
print(held.describe().loc[["min", "50%", "max"]].round(1).to_string())

# ============================ Stage D - first-hold reconciliation ============================
rec, checks = backtest.reconcile_first_hold(res, curves, fwd)
print("\n--- Stage D: first-hold reconciliation ---")
print(checks.round(4).to_string())
assert (checks.loc["roll_plus_market_minus_exit_value"].abs() < 1e-8).all()
assert (checks.loc["ledger_minus_exit_values"].abs() < 1e-8).all()
assert np.allclose(checks.loc["gross_entry_dv01"], backtest.GROSS_BUDGET)
for k in ["entry_cost_minus_trade_log", "exit_cost_minus_trade_log", "net_minus_marks_less_costs"]:
    assert (checks.loc[k].abs() < 1e-8).all(), k
print("first-hold reconciliation ties for both flies: marks, gross DV01, entry and exit costs, net P&L")

# ============================ Stage E - ledger and monthly checks ============================
L = res["ledger"]
print("\n--- Stage E: ledger checks ---")
for f in backtest.FLIES:
    x = L.xs(f, level="fly")
    total = x["net"].sum()
    parts = x["roll"].fillna(0).sum() + x["market"].fillna(0).sum() - x["exit_cost"].sum() - x["entry_cost"].sum()
    trade_costs = res["trades"].loc[res["trades"].fly == f, "cost"].sum()
    print(f"{f.upper():3s}: net {total:,.2f} = roll+market-costs {parts:,.2f} | ledger costs "
          f"{x['exit_cost'].sum()+x['entry_cost'].sum():,.2f} = trade-log costs {trade_costs:,.2f} | "
          f"marks spanning >1 session: {int((x['sessions_spanned']>1).sum())} | "
          f"contracts at end: {int(x['contracts'].iloc[-1])}")
    assert abs(total - parts) < 1e-6
    assert abs((x['exit_cost'].sum()+x['entry_cost'].sum()) - trade_costs) < 1e-6
    assert int(x['contracts'].iloc[-1]) == 0

monthly = backtest.monthly_pnl(res["ledger"], fwd, TRADE_WINDOW)
for f in backtest.FLIES:
    m = monthly.xs(f, level="fly")
    assert abs(m["net"].sum() - L.xs(f, level="fly")["net"].sum()) < 1e-6
print("monthly net P&L sums to the daily ledger for both flies")
em = backtest.evaluation_months(monthly, res)
months = em.index.get_level_values("valuation_date")
print(f"evaluation sample: {months.nunique()} months, {months.min().date()} to {months.max().date()} "
      f"(of {monthly.index.get_level_values('valuation_date').nunique()} holdout months)")

# ============================ terminal-collision test (S6) ============================
t, coll = backtest.terminal_collision_test(fwd, curves, sig, CURVE, TRADE_WINDOW)
print("\n--- S6 terminal-collision test, window end moved onto", t.date(), "---")
print(pd.Series(coll).to_string())
assert all(coll.values()), "terminal rule failed"

# ============================ Stage F - proportional sensitivity + summary ============================
sig_p = backtest.build_signals(fwd, pca_df, WINDOWS, sizing="proportional")
res_p = backtest.run_backtest(fwd, curves, sig_p, CURVE, TRADE_WINDOW)
monthly_p = backtest.monthly_pnl(res_p["ledger"], fwd, TRADE_WINDOW)
summary = pd.DataFrame({"direction (main)": backtest.summarise(res, monthly, "direction"),
                        "proportional (sensitivity)": backtest.summarise(res_p, monthly_p, "proportional")})
print("\n--- Stage F: run summary ---")
pd.set_option("display.float_format", "{:,.2f}".format)
print(summary.to_string())
pd.reset_option("display.float_format")

# ============================ outputs ============================
sig.to_csv(CLEAN / f"step9_{CURVE}_signals.csv")
res["trades"].to_csv(CLEAN / f"step9_{CURVE}_trades.csv", index=False)
res["events"].to_csv(CLEAN / f"step9_{CURVE}_events.csv", index=False)
res["ledger"].to_csv(CLEAN / f"step9_{CURVE}_daily.csv")
monthly.to_csv(CLEAN / f"step9_{CURVE}_monthly.csv")
rec.to_csv(CLEAN / f"step9_{CURVE}_first_hold_reconciliation.csv", index=False)
print("\nwritten: step9_sofr_{signals,trades,events,daily,monthly,first_hold_reconciliation}.csv")

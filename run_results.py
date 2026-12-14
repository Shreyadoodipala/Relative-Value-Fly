"""
Stage 6 - Results. Runs the results tests (src/results.py) on the common post-inception
evaluation sample for both strategies: SOFR holdout (headline, out of sample) and LIBOR
development (comparison). Rebuilds each run through the frozen backtest so the evaluation-month
rule (backtest.evaluation_months) is applied identically, then:

  T1a stylised-shock ENTRY RISK, RMS $/bp (parallel, symmetric steepening)      [M3]
  T1b realised DIRECTION-ADJUSTED level/slope betas, Newey-West t-stats          [M1]
      + the original pooled betas, side by side, for disclosure                  [M4]
  T1d PRIMARY TEST (D15/M5): (equal-DV01 - PCA) direction-adjusted difference    [M2]
      regressed on level/slope, Newey-West t-stats
  T2  paired monthly difference (paired t-test, PCA - eq)
  T3  moving-block bootstrap of the paired mean difference, CENTRED null p-value [M6]
  T4  D6 breakevens and the 0/0.25/0.5/1bp cost grid; no crossover number        [M7]

Writes step10_<curve>_* outputs.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
import pricing, pca, backtest, results  # noqa: E402

CLEAN = ROOT / "data" / "clean"
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 40)


def load_run(curve):
    """Rebuild one run's monthly table, evaluation sample and independent curve factors."""
    windows = pca.STRATEGY_WINDOWS[curve]["pca_windows"]
    trade_window = pca.STRATEGY_WINDOWS[curve]["trade_window"]
    vals = pd.read_csv(CLEAN / f"step4_{curve}_values_clean.csv", index_col="date", parse_dates=["date"])
    info = pd.read_csv(CLEAN / f"step4_{curve}_info_clean.csv", index_col="date", parse_dates=["date"])
    fwd = pca.load_forwards(CLEAN / f"step7_{curve}_forwards.csv")
    pca_df = pd.read_csv(CLEAN / f"step8_{curve}_pca.csv", index_col="signal_date",
                         parse_dates=["signal_date", "lookback_start"])
    curves = backtest.build_curves(vals, info, fwd, curve, windows)
    sig = backtest.build_signals(fwd, pca_df, windows, sizing="direction")
    res = backtest.run_backtest(fwd, curves, sig, curve, trade_window)
    monthly = backtest.monthly_pnl(res["ledger"], fwd, trade_window)
    em = backtest.evaluation_months(monthly, res)
    val_dates = em.index.get_level_values("valuation_date").unique().sort_values()
    factors = results.curve_factors(fwd, val_dates)
    return {"fwd": fwd, "sig": sig, "res": res, "monthly": monthly, "eval": em,
            "val_dates": val_dates, "factors": factors, "trade_window": trade_window}


def report(curve, run):
    em, factors = run["eval"], run["factors"]
    res, sig, fwd, tw = run["res"], run["sig"], run["fwd"], run["trade_window"]
    tag = {"sofr": "SOFR holdout (out of sample, PRIMARY sample)",
           "libor": "LIBOR development (comparison)"}[curve]
    print("\n" + "=" * 78)
    print(f"RESULTS - {tag}")
    print("=" * 78)
    vd = run["val_dates"]
    print(f"evaluation sample: {len(vd)} months, {vd.min().date()} to {vd.max().date()}")

    # ---- T1a stylised-shock entry risk (M3)
    shock = results.stylised_shock_risk(res)
    print("\nT1a. Entry risk to STYLISED shocks ($/bp, RMS over executions) - equal-DV01 is zero "
          "by construction:")
    print(shock.round({"rms_parallel_per_bp": 1, "rms_steepen_per_bp": 1}).to_string())

    # ---- T1b realised direction-adjusted betas (M1) + original pooled (M4)
    expo = results.level_slope_exposure(em, factors, res=res, signals=sig, fwd=fwd, trade_window=tw)
    print("\nT1b. REALISED exposure to independent level/slope moves - DIRECTION-ADJUSTED "
          "($/bp, Newey-West t):")
    show = expo[["n", "nw_lag", "level_beta", "level_t", "slope_beta", "slope_t", "r2"]].round(
        {"level_beta": 1, "level_t": 2, "slope_beta": 1, "slope_t": 2, "r2": 3})
    print(show.to_string())
    for f in ("pca", "eq"):
        r = expo.loc[(f, "da_gross")]
        print(f"   {f:>3}: |level beta| {abs(r['level_beta']):.0f}, |slope beta| "
              f"{abs(r['slope_beta']):.0f}; level+slope explain R2 = {r['r2']:.0%} of its P&L")

    pooled = results.level_slope_exposure_pooled(em, factors)
    print("\n   [M4 disclosure] ORIGINAL pooled betas (raw net P&L, no direction adjustment, "
          "plain OLS) - superseded:")
    ps = pooled.xs("net", level="target")[["level_beta", "level_t", "slope_beta", "slope_t", "r2"]]
    print("   " + ps.round({"level_beta": 1, "level_t": 2, "slope_beta": 1, "slope_t": 2,
                            "r2": 3}).to_string().replace("\n", "\n   "))

    # ---- T1d PRIMARY difference test (M2, D15/M5)
    diff = results.difference_exposure(factors, res, sig, fwd, tw)
    primary = " *** PRIMARY TEST (D15) ***" if curve == "sofr" else ""
    print(f"\nT1d. DIFFERENCE exposure (equal-DV01 - PCA), direction-adjusted, Newey-West"
          f"{primary}:")
    print(f"   level beta {diff['level_beta']:,.1f} (t {diff['level_t']:.2f}) | "
          f"slope beta {diff['slope_beta']:,.1f} (t {diff['slope_t']:.2f}) | "
          f"R2 {diff['r2']:.3f} | n {int(diff['n'])} | NW lag {int(diff['nw_lag'])}")
    sig_lvl = "yes" if abs(diff["level_t"]) > 1.96 else "no"
    sig_slp = "yes" if abs(diff["slope_t"]) > 1.96 else "no"
    print(f"   equal-DV01 carries MORE exposure than PCA?  level: {sig_lvl}  slope: {sig_slp}  "
          f"(|t| > 1.96)")

    # ---- T2 paired monthly difference
    paired = backtest.paired_monthly(em)
    d = paired["pca_minus_eq"].to_numpy()
    tt = results.paired_t(d)
    print("\nT2. Paired monthly difference, PCA - equal-DV01 ($/month):")
    print(f"   mean {tt['mean_diff']:,.1f} | sd {tt['sd_diff']:,.1f} | t = {tt['t']:.2f} | "
          f"p = {tt['p_value']:.3f} | 95% CI [{tt['ci95_lo']:,.1f}, {tt['ci95_hi']:,.1f}] | n = {int(tt['n'])}")
    print(f"   total advantage over the sample: {d.sum():,.0f}")

    # ---- T3 centred block bootstrap (M6)
    bb = results.block_bootstrap_mean(d)
    print(f"\nT3. Moving-block bootstrap of the mean paired difference "
          f"(block {int(bb['block_len'])} months, {int(bb['n_boot']):,} resamples, seed {results.SEED}):")
    print(f"   boot mean {bb['boot_mean']:,.1f} | 95% CI [{bb['ci95_lo']:,.1f}, {bb['ci95_hi']:,.1f}] | "
          f"centred null p = {bb['p_value_centred']:.3f}  [M6]")

    # ---- T4 breakevens
    be = results.breakevens(em)
    print("\nT4. D6 breakevens and cost sensitivity:")
    print("   totals at 0.25bp ($):")
    print(be["totals"].round(0).to_string().replace("\n", "\n     "))
    bc = be["breakeven_cost_bp"]
    def _fmt(x): return f"{x:.3f}bp" if np.isfinite(x) else "none (loses at zero cost)"
    print(f"   breakeven half-spread: PCA {_fmt(bc['pca'])} | eq {_fmt(bc['eq'])}")
    print("   net P&L on the cost grid ($):")
    print(be["cost_grid"].round(0).to_string().replace("\n", "\n     "))
    print(f"   PCA - eq advantage crosses zero on the 0-1bp grid? "
          f"{be['advantage_crosses_zero_on_grid']}  -> no cost 'crossover' reported (M7); the gap "
          f"is cost-insensitive")

    # ---- write outputs
    expo.to_csv(CLEAN / f"step10_{curve}_level_slope_exposure.csv")
    pooled.to_csv(CLEAN / f"step10_{curve}_level_slope_exposure_pooled_original.csv")
    diff.to_frame("difference_exposure").to_csv(CLEAN / f"step10_{curve}_difference_exposure.csv")
    shock.to_csv(CLEAN / f"step10_{curve}_stylised_shock_risk.csv")
    paired.to_csv(CLEAN / f"step10_{curve}_paired_monthly.csv")
    pd.concat([tt.rename("paired_t"), bb.rename("block_bootstrap")], axis=1).to_csv(
        CLEAN / f"step10_{curve}_paired_tests.csv")
    be["cost_grid"].to_csv(CLEAN / f"step10_{curve}_cost_grid.csv")
    be["breakeven_cost_bp"].to_frame("breakeven_bp").to_csv(CLEAN / f"step10_{curve}_breakevens.csv")
    run["factors"].to_csv(CLEAN / f"step10_{curve}_curve_factors.csv")
    return {"expo": expo, "pooled": pooled, "diff": diff, "shock": shock,
            "paired_t": tt, "boot": bb, "breakevens": be}


runs = {c: load_run(c) for c in ("sofr", "libor")}
out = {c: report(c, runs[c]) for c in ("sofr", "libor")}
print("\nwritten: step10_{sofr,libor}_{level_slope_exposure,level_slope_exposure_pooled_original,"
      "difference_exposure,stylised_shock_risk,paired_monthly,paired_tests,cost_grid,breakevens,"
      "curve_factors}.csv")

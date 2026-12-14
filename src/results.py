"""
results.py - Stage 6 (Results) for the butterfly project. See Methodology_Decision_Log.md,
research question, D4, D6, D15.

The tests run on the monthly P&L table (step9_<curve>_monthly.csv) over the common
post-inception evaluation sample (backtest.evaluation_months). The exposure stage was rebuilt
on 10 Dec 2026 to address review points M1-M4 (see Methodology_Decision_Log.md, "Results review
(M1-M8)") and corrected on 11 Dec 2026 for the roll-day sign (see held_direction_daily). The
direction-adjusted exposure tests were chosen AFTER the SOFR holdout had been seen, so they are a
POST-HOC HOLDOUT DIAGNOSTIC (D15), reported next to the original pooled result, not a
pre-registered confirmatory test. The headline diagnostic is the direction-adjusted regression of
(equal-DV01 - PCA) monthly P&L on independent level and slope moves, with Newey-West t-stats.

  T1  Exposure, reported under two clearly separated definitions (M3):

      (a) Entry risk to stylised shocks ($ per bp, RMS over executions). At each executed
          rebalance each fly enters at the frozen gross budget. We shock the three traded
          forwards by two stylised moves and read the fly's instantaneous P&L from its signed
          entry leg DV01s d_i (exec-date):
            parallel 1bp   : P = d_2y + d_5y + d_10y
            symmetric steep: P = 0.5 * (d_10y - d_2y)   (1y10y +0.5bp, 1y2y -0.5bp, belly flat)
          The equal-DV01 fly is ZERO on both by construction (its wings are symmetric and sum to
          the belly), so this definition grades only against stylised shocks and cannot favour
          the hedge. Reported as the root-mean-square $/bp across all entry dates.

      (b) Realised P&L betas to independent, data-defined level and slope moves. Level and slope
          are fixed linear combinations of the three traded forward par rates, chosen
          INDEPENDENTLY of the rolling hedge PCA (D4):
            level  L = (f1y2y + f1y5y + f1y10y) / 3   (bp)
            slope  S = f1y10y - f1y2y                 (bp)
          We regress each fly's DIRECTION-ADJUSTED monthly P&L on the monthly changes (dL, dS)
          with an intercept. Direction adjustment (M1): the signal flips the whole book with
          a = sign(z), so a raw regression pools long- and short-fly months and the exposure
          cancels. We multiply each day's mark P&L by the signed position of the book that EARNED
          it, i.e. the book held coming into that close, before any close-time rebalance
          (+1 receive-belly, -1 pay-belly, 0 flat), built FROM THE DAILY LEDGER so roll months
          are exact, then sum to the month. The betas are then the realised $-DV01 exposure per
          bp of a level / slope move held as a long fly; a smaller |beta| means the fly was
          better neutralised out of sample. t-stats are Newey-West (HAC), robust to monthly
          autocorrelation and heteroskedasticity.

          For disclosure (M4) we also return the ORIGINAL pooled betas (raw monthly net P&L on
          dL, dS, no direction adjustment, plain OLS) so the pre-correction numbers sit next to
          the corrected ones.

  T1diff  Difference exposure (M2; the headline POST-HOC HOLDOUT DIAGNOSTIC, D15). A single
          regression of the direction-adjusted (equal-DV01 - PCA) monthly P&L on [dL, dS],
          Newey-West t-stats. It tests whether the two flies' SIGNED realised betas differ. It
          supports a lower ABSOLUTE exposure for PCA only where the two flies' betas share a sign
          (then signed and absolute gaps coincide); where the signs are opposite the signed
          difference adds the two betas and overstates the absolute gap, so the absolute reading
          is inconclusive (see absolute_exposure_reading).

  T2  Paired monthly difference. d_t = net_pca_t - net_eq_t over the evaluation months. Paired
      two-sided t-test of mean(d) = 0. The pairing removes the common market move.

  T3  Block bootstrap of the paired difference (moving block, pre-declared length and seed).
      Reported as the CENTRED null test (M6): resample the de-meaned series, so the p-value is
      a proper two-sided null probability for mean(d) = 0, not an uncentred tail probability.
      The 95% percentile interval is from the uncentred resamples and is reported too.

  T4  D6 breakevens and cost sensitivity. Gross P&L is cost-independent; total cost scales
      linearly with the half-spread c, so net_f(c) = gross_f - (c / 0.25) * cost_f@0.25.
      Per-fly breakeven half-spread c*_f = 0.25 * gross_f / cost_f@0.25 (only when gross_f > 0).
      The PCA-vs-eq cost "crossover" is NOT reported as a number (M7): the two flies trade the
      same gross DV01, so their costs nearly cancel in the difference and the gap is
      cost-insensitive (no crossover anywhere on the 0-1bp grid).

  T5  Volatility comparison (M9). Pitman-Morgan test of equal variances for paired samples:
      for the paired monthly net P&L series a (PCA) and b (equal-DV01), var(a) = var(b) exactly
      when corr(a + b, a - b) = 0, tested with t = r sqrt(n - 2) / sqrt(1 - r^2), n - 2 dof.
      Reported with the sd ratio, under both sizing rules (direction-only main and the
      pre-declared proportional sensitivity), because the ranking differs between them.

  R1  Robustness of T1 to the factor definition. The T1b/T1d regressions are re-run with level
      and slope built from the SPOT par swap rates (2Y, 5Y, 10Y) instead of the traded forwards,
      so the factors share no construction with the hedge PCA:
        level  L = (s2Y + s5Y + s10Y) / 3   (bp)
        slope  S = s10Y - s2Y               (bp)
"""
import numpy as np
import pandas as pd

FORWARD_NAMES = ["1y2y", "1y5y", "1y10y"]
BASE_COST_BP = 0.25           # the half-spread the monthly table was charged at (D6 main)
COST_GRID_BP = [0.0, 0.25, 0.5, 1.0]
BLOCK_LEN = 6                 # months; pre-declared for the block bootstrap
N_BOOT = 10_000
SEED = 20261209


# --------------------------------------------------------------- independent curve factors
def curve_factors(fwd, valuation_dates):
    """Level = mean of the three forwards, Slope = 1y10y - 1y2y, in bp, on each valuation date,
    then the month-to-month changes (dL, dS). Independent of the hedge PCA (D4)."""
    f = fwd.loc[valuation_dates, FORWARD_NAMES] * 1e4         # bp
    level = f.mean(axis=1)
    slope = f["1y10y"] - f["1y2y"]
    fac = pd.DataFrame({"level_bp": level, "slope_bp": slope})
    fac["dL"] = fac["level_bp"].diff()
    fac["dS"] = fac["slope_bp"].diff()
    return fac


def spot_curve_factors(values, valuation_dates):
    """R1 robustness factors from the SPOT par swap rates (step4 values, percentage points):
    level = mean of 2Y, 5Y, 10Y; slope = 10Y - 2Y; in bp, then month-to-month changes (dL, dS).
    Same column names as curve_factors so the T1 functions accept either."""
    v = values.loc[valuation_dates, ["2Y", "5Y", "10Y"]] * 100.0      # pct points -> bp
    fac = pd.DataFrame({"level_bp": v.mean(axis=1), "slope_bp": v["10Y"] - v["2Y"]})
    fac["dL"] = fac["level_bp"].diff()
    fac["dS"] = fac["slope_bp"].diff()
    return fac


# --------------------------------------------------------------- OLS / Newey-West
def nw_lag(n):
    """Automatic Newey-West bandwidth, the standard rule L = floor(4 (n/100)^(2/9))."""
    return int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def _ols(y, X, hac_lag=None):
    """OLS with intercept (X is the regressor columns, no constant). Returns betas, standard
    errors, t-stats, R^2 and residual dof. If hac_lag is None the errors are the classical
    homoskedastic OLS SEs; if hac_lag is an int >= 0 they are Newey-West (Bartlett-kernel HAC)
    standard errors, robust to autocorrelation and heteroskedasticity."""
    y = np.asarray(y, float)
    n = len(y)
    Xc = np.column_stack([np.ones(n), np.asarray(X, float)])
    k = Xc.shape[1]
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    resid = y - Xc @ beta
    tss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid @ resid) / tss
    XtXi = np.linalg.inv(Xc.T @ Xc)
    if hac_lag is None:
        sigma2 = (resid @ resid) / (n - k)
        cov = sigma2 * XtXi
    else:
        S = (Xc * resid[:, None]).T @ (Xc * resid[:, None])
        for l in range(1, hac_lag + 1):
            w = 1.0 - l / (hac_lag + 1.0)
            g = (Xc[l:] * resid[l:, None]).T @ (Xc[:-l] * resid[:-l, None])
            S += w * (g + g.T)
        cov = XtXi @ S @ XtXi * n / (n - k)     # small-sample dof scaling
    se = np.sqrt(np.diag(cov))
    return beta, se, beta / se, r2, n - k


# --------------------------------------------------------------- held direction (M1)
def held_direction_daily(fwd, signals, res, trade_window):
    """Daily sign of the book that EARNED each day's mark P&L, over the trade window.

    The ledger books the mark P&L into close d (roll + market) to the book held COMING INTO that
    close: on a roll date the aged book is marked through the close and then closed, and the fresh
    book is opened at par at that same close, so it earns nothing on its opening day. The sign for
    day d is therefore the position held BEFORE any close-time rebalance on d:
      +1 receiving the belly, -1 paying the belly, 0 flat (before the first execution, after a roll
      to flat under the D14 band, and after liquidation).
    The state is updated AFTER stamping the day: on an executed rebalance it becomes sign(a) of the
    executed signal (0 for a roll to flat), and on liquidation it becomes 0.

    Correction (11 Dec 2026): the 10 Dec version updated the state BEFORE stamping the day, so on a
    sign-flip roll the aged book's last-day P&L got the new book's sign, and on a roll to flat it
    was multiplied by 0 and dropped. Trading P&L was never affected; only this measurement.
    Both flies share the same signal, so one series applies to both. Validated independently
    against the holds table by validate_direction_adjustment."""
    cal = fwd.index[fwd["window"] == trade_window]
    ev = res["events"]
    execs = {r["date"]: float(np.sign(signals.at[r["signal_date"], "a"]))
             for _, r in ev[ev.event == "executed"].iterrows()}
    liq = set(ev[ev.event.isin(["liquidated", "unliquidated"])]["date"])
    s = pd.Series(0.0, index=cal)
    cur = 0.0
    for d in cal:
        s[d] = cur                    # P&L into close d belongs to the book held coming in
        if d in execs:
            cur = execs[d]            # fresh book (or flat) from this close onwards
        if d in liq:
            cur = 0.0
    return s


def held_direction_from_holds(fwd, res, trade_window, belly="1y5y"):
    """INDEPENDENT reconstruction of the same daily sign from the holds table (one row per
    contract, with trade_date, exit_date and its receive/pay sign). A contract earns mark P&L on
    every day d with trade_date < d <= exit_date (opened at par at the trade-date close, marked
    through its exit close). The belly leg's sign is the fly's direction for both flies (belly
    weight > 0). Used only to check held_direction_daily; shares no code with it."""
    cal = fwd.index[fwd["window"] == trade_window]
    s = pd.Series(0.0, index=cal)
    h = res["holds"]
    h = h[(h["fly"] == "pca") & (h["leg"] == belly)]
    for _, r in h.iterrows():
        end = r["exit_date"] if pd.notna(r["exit_date"]) else cal.max()
        mask = (cal > r["trade_date"]) & (cal <= end)
        if (s[mask] != 0).any():
            raise AssertionError(f"overlapping holds around {r['trade_date']}")
        s[mask] = float(np.sign(r["sign"]))
    return s


def validate_direction_adjustment(fwd, signals, res, trade_window, flies=("pca", "eq"),
                                  tol=1e-6):
    """Checks the direction adjustment on a real run, two independent ways, and raises on failure:
      (1) held_direction_daily equals the holds-table reconstruction on every trade-window day;
      (2) per fly, the total direction-adjusted mark P&L equals the sum over holds of
          belly-sign x exit_value (the hold P&L already reconciled leg by leg in Stage 5), so
          every day's P&L is signed by the book that earned it, roll days included.
    Returns a one-row summary: days checked, executed rolls, sign flips, rolls to flat."""
    held = held_direction_daily(fwd, signals, res, trade_window)
    ref = held_direction_from_holds(fwd, res, trade_window)
    bad = held.index[held != ref]
    if len(bad):
        raise AssertionError(f"held direction differs from holds table on {len(bad)} day(s), "
                             f"first {bad[0].date()}")
    led = res["ledger"]
    h = res["holds"]
    for f in flies:
        x = led.xs(f, level="fly")
        mark = (x["roll"].fillna(0.0) + x["market"].fillna(0.0))
        adj_total = float((held.reindex(mark.index).fillna(0.0) * mark).sum())
        hf = h[h["fly"] == f]
        sign = hf[hf["leg"] == "1y5y"].set_index(["signal_date", "trade_date"])["sign"]
        per_hold = hf.groupby(["signal_date", "trade_date"])["exit_value"].sum()
        ref_total = float((np.sign(sign.reindex(per_hold.index)) * per_hold).sum())
        if abs(adj_total - ref_total) > tol * max(1.0, abs(ref_total)):
            raise AssertionError(f"{f}: direction-adjusted total {adj_total:,.4f} != holds "
                                 f"{ref_total:,.4f}")
    ev = res["events"]
    ex = ev[ev.event == "executed"]
    signs = [float(np.sign(signals.at[sd, "a"])) for sd in ex["signal_date"]]
    prev = [0.0] + signs[:-1]
    flips = sum(1 for a, b in zip(prev, signs) if a != 0 and b != 0 and a != b)
    to_flat = sum(1 for a, b in zip(prev, signs) if a != 0 and b == 0)
    return pd.Series({"days_checked": len(held), "executed_rolls": len(ex),
                      "sign_flips": flips, "rolls_to_flat": to_flat,
                      "direction_matches_holds": True, "totals_match_holds": True})


def roll_day_sign_check():
    """Synthetic unit test of held_direction_daily on a 10-day calendar with every roll type:
      d1 open +1 (from flat) | d3 SIGN FLIP to -1 | d5 ROLL TO FLAT (a = 0) | d6 open +1 |
      d8 LIQUIDATION.
    Raw fly marks: d2 10, d3 20, d4 5, d5 7, d7 3, d8 4 (0 elsewhere; a book earns nothing on its
    opening day). Correct signs (book held coming into each close): d2 +1, d3 +1 (old book),
    d4 -1, d5 -1 (old book), d7 +1, d8 +1 (liquidated book), else 0. Expected direction-adjusted
    total = 10 + 20 - 5 - 7 + 3 + 4 = 25. The 10 Dec logic gives 10 - 20 - 5 + 0 + 3 + 4 = -8.
    Raises on failure; returns the check table."""
    cal = pd.bdate_range("2030-01-01", periods=10)
    d = list(cal)
    fwd = pd.DataFrame({"window": "w"}, index=cal)
    sig_dates = [d[0], d[2], d[4], d[5]]
    signals = pd.DataFrame({"a": [1.0, -1.0, 0.0, 1.0]}, index=pd.DatetimeIndex(sig_dates))
    events = pd.DataFrame([
        {"date": d[1], "event": "executed", "signal_date": d[0]},
        {"date": d[3], "event": "executed", "signal_date": d[2]},
        {"date": d[5], "event": "executed", "signal_date": d[4]},   # roll to flat
        {"date": d[6], "event": "executed", "signal_date": d[5]},
        {"date": d[8], "event": "liquidated", "signal_date": pd.NaT}])
    raw = pd.Series(0.0, index=cal)
    raw[d[2]], raw[d[3]], raw[d[4]], raw[d[5]], raw[d[7]], raw[d[8]] = 10, 20, 5, 7, 3, 4
    ledger = pd.concat({"pca": pd.DataFrame({"roll": 0.0, "market": raw})}, names=["fly", "date"])
    ledger = ledger.swaplevel().sort_index()
    holds = pd.DataFrame([
        {"fly": "pca", "leg": "1y5y", "signal_date": d[0], "trade_date": d[1], "exit_date": d[3],
         "sign": 1.0, "exit_value": 30.0},
        {"fly": "pca", "leg": "1y5y", "signal_date": d[2], "trade_date": d[3], "exit_date": d[5],
         "sign": -1.0, "exit_value": 12.0},
        {"fly": "pca", "leg": "1y5y", "signal_date": d[5], "trade_date": d[6], "exit_date": d[8],
         "sign": 1.0, "exit_value": 7.0}])
    res = {"events": events, "ledger": ledger, "holds": holds}
    held = held_direction_daily(fwd, signals, res, "w")
    expected = pd.Series([0, 0, 1, 1, -1, -1, 0, 1, 1, 0], index=cal, dtype=float)
    adj_total = float((held * raw).sum())
    table = pd.DataFrame({"raw_mark": raw, "expected_sign": expected, "held_sign": held,
                          "adjusted": held * raw})
    if not held.equals(expected):
        raise AssertionError("roll_day_sign_check: held signs wrong\n" + table.to_string())
    if abs(adj_total - 25.0) > 1e-12:
        raise AssertionError(f"roll_day_sign_check: adjusted total {adj_total} != 25")
    if not held_direction_from_holds(fwd, res, "w").equals(expected):
        raise AssertionError("roll_day_sign_check: holds reconstruction disagrees")
    validate_direction_adjustment(fwd, signals, res, "w", flies=("pca",))
    return table


def direction_adjusted_monthly(res, held_sign, valuation_dates, flies=("pca", "eq")):
    """Direction-adjusted monthly P&L per fly, summed FROM THE DAILY LEDGER (M1). Each day's mark
    P&L (roll + market, before costs) is multiplied by that day's held signed position, so the
    series is expressed as a consistently long fly (receive-belly); the sum over a month is exact
    even when the book rolls mid-month. Returned on the common valuation-month grid (one value per
    evaluation month), so it lines up with curve_factors(..).dL/dS."""
    led = res["ledger"]
    vd = pd.DatetimeIndex(valuation_dates)
    out = {}
    for f in flies:
        x = led.xs(f, level="fly")
        mark = x["roll"].fillna(0.0) + x["market"].fillna(0.0)
        adj = held_sign.reindex(mark.index).to_numpy() * mark.to_numpy()
        s = pd.Series(adj, index=mark.index)
        monthly = s.groupby(s.index.to_period("M")).sum()
        out[f] = monthly.reindex(vd.to_period("M")).to_numpy()
    return pd.DataFrame(out, index=vd)


# --------------------------------------------------------------- T1 realised betas (M1, M4)
def level_slope_exposure(monthly_eval, factors, res=None, signals=None, fwd=None,
                         trade_window=None, flies=("pca", "eq")):
    """Realised level/slope betas, direction-adjusted (M1), with Newey-West t-stats.

    Needs res, signals, fwd and trade_window to rebuild the held-direction series and the
    direction-adjusted monthly P&L from the daily ledger. One row per fly and target:
      target "da_gross" : direction-adjusted gross P&L (roll + market), the headline (costs are a
                          near-constant drag that only adds noise to the betas).
    The first evaluation month has no prior valuation date (dL/dS are NaN) and drops out.
    """
    if res is None or signals is None or fwd is None or trade_window is None:
        raise ValueError("level_slope_exposure now needs res, signals, fwd, trade_window "
                         "(direction-adjusted betas, M1)")
    vd = factors.index
    da = direction_adjusted_monthly(res, held_direction_daily(fwd, signals, res, trade_window),
                                    vd, flies)
    rows = []
    for f in flies:
        df = pd.DataFrame({"y": da[f].to_numpy(), "dL": factors["dL"].to_numpy(),
                           "dS": factors["dS"].to_numpy()}, index=vd).dropna()
        X = df[["dL", "dS"]].to_numpy()
        L = nw_lag(len(df))
        beta, se, t, r2, dof = _ols(df["y"].to_numpy(), X, hac_lag=L)
        rows.append({"fly": f, "target": "da_gross", "n": len(df), "nw_lag": L,
                     "level_beta": beta[1], "level_t": t[1],
                     "slope_beta": beta[2], "slope_t": t[2],
                     "intercept": beta[0], "r2": r2})
    return pd.DataFrame(rows).set_index(["fly", "target"])


def level_slope_exposure_pooled(monthly_eval, factors, flies=("pca", "eq")):
    """ORIGINAL (pre-correction) T1 for disclosure (M4): raw monthly net and gross P&L regressed
    on [dL, dS] with plain OLS, NO direction adjustment. These are the pooled numbers that M1
    showed to be misleading (long and short months cancel); kept only to sit next to the
    corrected betas."""
    rows = []
    for f in flies:
        m = monthly_eval.xs(f, level="fly")
        gross = m["roll"] + m["market"]
        df = pd.DataFrame({"net": m["net"], "gross": gross,
                           "dL": factors["dL"], "dS": factors["dS"]}).dropna()
        X = df[["dL", "dS"]].to_numpy()
        for target in ("net", "gross"):
            beta, se, t, r2, dof = _ols(df[target].to_numpy(), X)
            rows.append({"fly": f, "target": target, "n": len(df),
                         "level_beta": beta[1], "level_t": t[1],
                         "slope_beta": beta[2], "slope_t": t[2],
                         "intercept": beta[0], "r2": r2})
    return pd.DataFrame(rows).set_index(["fly", "target"])


def difference_exposure(factors, res, signals, fwd, trade_window):
    """Headline POST-HOC HOLDOUT DIAGNOSTIC (D15, M2). Regress the direction-adjusted
    (equal-DV01 - PCA) monthly P&L on [dL, dS] with a Newey-West HAC covariance. A negative,
    significant beta means the equal-DV01 fly's SIGNED beta is below the PCA fly's; it is
    evidence of a lower ABSOLUTE exposure for PCA only when the two betas share a sign
    (absolute_exposure_reading). Returns a one-row Series with both betas, their Newey-West
    t-stats, the lag and the R^2."""
    vd = factors.index
    da = direction_adjusted_monthly(res, held_direction_daily(fwd, signals, res, trade_window),
                                    vd, flies=("pca", "eq"))
    diff = da["eq"] - da["pca"]
    df = pd.DataFrame({"y": diff.to_numpy(), "dL": factors["dL"].to_numpy(),
                       "dS": factors["dS"].to_numpy()}, index=vd).dropna()
    L = nw_lag(len(df))
    beta, se, t, r2, dof = _ols(df["y"].to_numpy(), df[["dL", "dS"]].to_numpy(), hac_lag=L)
    return pd.Series({"n": len(df), "nw_lag": L,
                      "level_beta": beta[1], "level_se": se[1], "level_t": t[1],
                      "slope_beta": beta[2], "slope_se": se[2], "slope_t": t[2],
                      "intercept": beta[0], "r2": r2})


def absolute_exposure_reading(expo, diff, t_crit=1.96):
    """How far the SIGNED difference test supports a lower ABSOLUTE exposure for the PCA fly,
    per factor. Supported only if (i) the difference (eq - PCA) is significant, (ii) the two
    flies' betas share a sign, so the signed gap equals the absolute gap, and (iii) |beta_eq| >
    |beta_pca|. With opposite signs the signed difference adds the two betas and overstates the
    absolute gap, so the reading is 'inconclusive'."""
    rows = {}
    for fac in ("level", "slope"):
        bp = expo.loc[("pca", "da_gross"), f"{fac}_beta"]
        be = expo.loc[("eq", "da_gross"), f"{fac}_beta"]
        same = bool(np.sign(bp) == np.sign(be))
        sig = bool(abs(diff[f"{fac}_t"]) > t_crit)
        if sig and same and abs(be) > abs(bp):
            verdict = "lower absolute exposure for PCA supported"
        elif sig and not same:
            verdict = "inconclusive: opposite signs, signed test overstates the absolute gap"
        elif not sig:
            verdict = "no significant difference"
        else:
            verdict = "not supported: |PCA beta| >= |eq beta|"
        rows[fac] = {"beta_pca": bp, "beta_eq": be, "same_sign": same,
                     "abs_gap_eq_minus_pca": abs(be) - abs(bp),
                     "signed_diff_beta": diff[f"{fac}_beta"], "signed_diff_t": diff[f"{fac}_t"],
                     "reading": verdict}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------- T1 stylised entry risk (M3)
def stylised_shock_risk(res, flies=("pca", "eq")):
    """Entry risk ($ per bp, RMS over executed rebalances) to two stylised shocks, from each
    fly's signed entry leg DV01s on the execution date (M3). Independent of realised moves:
      parallel 1bp    : P = sum of the three signed leg DV01s
      symmetric steep : P = 0.5 * (d_1y10y - d_1y2y)   (1y10y +0.5bp, 1y2y -0.5bp, belly flat)
    The equal-DV01 fly is zero on both by construction. Returns a DataFrame indexed by fly with
    the RMS $/bp to each shock and the number of entry dates."""
    tr = res["trades"]
    opens = tr[tr["side"] == "open"]
    rows = {}
    for f in flies:
        o = opens[opens["fly"] == f]
        wide = o.pivot_table(index="date", columns="leg", values="signed_dv01")
        parallel = wide[FORWARD_NAMES].sum(axis=1)
        steepen = 0.5 * (wide["1y10y"] - wide["1y2y"])
        rows[f] = {"n_entries": int(wide.shape[0]),
                   "rms_parallel_per_bp": float(np.sqrt((parallel ** 2).mean())),
                   "rms_steepen_per_bp": float(np.sqrt((steepen ** 2).mean()))}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------- T2 paired t-test
def paired_t(diff):
    """Two-sided paired t-test of mean(diff) = 0 (the diff is already PCA - eq per month)."""
    from scipy import stats
    d = np.asarray(diff, float)
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    t = mean / se
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    return pd.Series({"n": n, "mean_diff": mean, "sd_diff": sd, "se": se, "t": t, "p_value": p,
                      "ci95_lo": mean - stats.t.ppf(0.975, n - 1) * se,
                      "ci95_hi": mean + stats.t.ppf(0.975, n - 1) * se})


# --------------------------------------------------------------- T5 volatility (M9)
def variance_test(net_pca, net_eq):
    """Pitman-Morgan test of equal variances for two PAIRED series (same months). var(a) = var(b)
    exactly when corr(a + b, a - b) = 0; t = r sqrt(n - 2) / sqrt(1 - r^2) with n - 2 dof,
    two-sided. Returns both sds, their ratio (PCA / equal-DV01) and the test."""
    from scipy import stats
    a, b = np.asarray(net_pca, float), np.asarray(net_eq, float)
    n = len(a)
    r = np.corrcoef(a + b, a - b)[0, 1]
    t = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
    p = 2 * stats.t.sf(abs(t), df=n - 2)
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    return pd.Series({"n": n, "sd_pca": sa, "sd_eq": sb, "sd_ratio_pca_over_eq": sa / sb,
                      "pm_corr": r, "pm_t": t, "p_value": p})


# --------------------------------------------------------------- T3 block bootstrap (M6 centred)
def block_bootstrap_mean(diff, block_len=BLOCK_LEN, n_boot=N_BOOT, seed=SEED):
    """Moving-block bootstrap of the mean of `diff`, reported as a CENTRED null test (M6).

    The 95% percentile CI comes from resampling the observed (uncentred) series. The two-sided
    p-value comes from resampling the DE-MEANED series d - mean(d): under that null the true mean
    is 0, so p = share of centred resample means at least as far from 0 as the observed mean. This
    is a proper null probability, unlike an uncentred tail probability (which overstates
    precision). Overlapping blocks of length block_len keep within-block autocorrelation."""
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float)
    n = len(d)
    obs = d.mean()
    centred = d - obs
    n_blocks = int(np.ceil(n / block_len))
    starts_max = n - block_len
    means_unc = np.empty(n_boot)      # uncentred, for the CI
    means_c = np.empty(n_boot)        # centred, for the null p-value
    for b in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]
        means_unc[b] = d[idx].mean()
        means_c[b] = centred[idx].mean()
    lo, hi = np.percentile(means_unc, [2.5, 97.5])
    p = float(np.mean(np.abs(means_c) >= abs(obs)))
    return pd.Series({"obs_mean": obs, "boot_mean": means_unc.mean(), "ci95_lo": lo, "ci95_hi": hi,
                      "p_value_centred": p, "block_len": block_len, "n_boot": n_boot})


# --------------------------------------------------------------- T4 breakevens
def totals_at_base(monthly_eval, flies=("pca", "eq")):
    """Gross P&L (roll + market) and total cost at the base 0.25bp half-spread, per fly, summed
    over the evaluation sample. Net = gross - cost at the base cost."""
    out = {}
    for f in flies:
        m = monthly_eval.xs(f, level="fly")
        gross = (m["roll"] + m["market"]).sum()
        cost = (m["exit_cost"] + m["entry_cost"]).sum()
        out[f] = {"gross": gross, "cost_at_base": cost, "net_at_base": gross - cost}
    return out


def _net_at_cost(tot, c):
    return tot["gross"] - (c / BASE_COST_BP) * tot["cost_at_base"]


def breakevens(monthly_eval, flies=("pca", "eq")):
    """D6 breakevens. Per fly: breakeven half-spread c* where net = 0 (NaN if gross <= 0, i.e.
    the fly loses even at zero cost). The net P&L on the 0 / 0.25 / 0.5 / 1 bp grid for both flies
    and the PCA - eq difference is reported too.

    No PCA-vs-eq cost "crossover" number is returned (M7): both flies trade the same gross DV01,
    so their costs nearly cancel in the difference and the gap is cost-insensitive. We report the
    gap on the grid instead and flag whether it ever changes sign (it does not on 0-1bp)."""
    tot = totals_at_base(monthly_eval, flies)
    be = {}
    for f in flies:
        g, cb = tot[f]["gross"], tot[f]["cost_at_base"]
        be[f] = BASE_COST_BP * g / cb if (g > 0 and cb > 0) else np.nan
    grid = []
    for c in COST_GRID_BP:
        npca, neq = _net_at_cost(tot["pca"], c), _net_at_cost(tot["eq"], c)
        grid.append({"half_spread_bp": c, "net_pca": npca, "net_eq": neq,
                     "pca_minus_eq": npca - neq})
    grid = pd.DataFrame(grid).set_index("half_spread_bp")
    adv = grid["pca_minus_eq"]
    crossover = bool(adv.min() < 0 < adv.max())      # sign change on the 0-1bp grid?
    return {"totals": pd.DataFrame(tot).T,
            "breakeven_cost_bp": pd.Series(be),
            "cost_grid": grid,
            "advantage_crosses_zero_on_grid": crossover}
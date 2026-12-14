"""
backtest.py - signal, sizing, execution, daily marking, costs and P&L split for both butterflies.

Stage 4 of the project (after valid pairs and PCA). See Methodology_Decision_Log.md, D6, D10, D12, D13.
The notebook notebooks/04_signal_execution.ipynb calls these functions. Inputs: the cleaned curves
(step4 values/info, to rebuild each day's discount curve with src/pricing.py), the full-calendar
forward panels (step7) and the PCA signal table (step8).

Rules (D13, agreed 8 Dec 2026; D6 cost wording amended the same day):
  S1 Signal   Fly level F = f(1y5y) - 1/2 [f(1y2y) + f(1y10y)] in bp at each priced close.
              z = (F_s - mean) / sd over priced sessions in (s - 1 calendar year, s] inside the
              strategy's windows (warm-up feeds SOFR). Needs >= 200 observations and sd > 0, else
              no signal for either fly (logged). z > 0 = belly rich = receive the belly.
  S2 Size     Direction only (main): a = sign(z); a = 0 (exact zero) targets flat.
              Sensitivity: proportional, a = clip(z / 2, -1, 1).
  S3 Sizing   Weights w_i (gross-normalised, step8) and a are frozen at the signal close. At the
              execution close the signed leg DV01 target is d_i = a * G * w_i (G = $10,000/bp at
              full size), notional N_i = |d_i| / (A_i * 1e-4) with the execution-date annuity A_i;
              d_i > 0 = receive fixed. Every nonzero trade starts at gross DV01 |a| * G for both
              flies. Notionals stay fixed between rolls; held gross DV01 drifts as positions age
              and is logged at every mark.
  S4 Execute  First priced close after the signal date, within 5 sessions on the original
              calendar and in the same window (D10); otherwise the rebalance is cancelled and
              logged. At every executed rebalance the whole book is rolled: aged contracts are
              closed and fresh 1-year forwards are opened at par.
  S5 Skipped  A skipped or cancelled signal leaves the existing book open (aging). Flat before
              the first executed signal. No contract may be valued past its start (asserted).
  S6 End      Forced liquidation at the PREDECLARED window-end session (the last weekday on or
              before the window end date). If that session is absent or unpriced, the book is
              logged as unliquidated and its last available mark is reported separately. No fresh
              book is opened on that session: a rebalance pending there is cancelled and logged.
  S7 Costs    0.25bp x |dollar DV01 traded| on every executed leg: exit side = DV01 of the aged
              contract closed (N * A_aged * 1e-4), entry side = |d_i| of the fresh contract opened.
              Reported as exit and entry costs; together they equal total cost.
  Ledger      On a roll date the old book is marked and its P&L booked through that close, then
              its exit cost and the new book's entry cost are charged. Marks on unpriced days are
              NaN; the next valid mark carries P&L since the last valid mark (D10). Attribution
              per mark interval: roll-down = age on the prior curve first, market = reprice on the
              new curve at the same remaining term (pricing.pnl_split). Monthly net P&L is the
              change in cumulative net P&L between common valuation dates (last priced session of
              each month, a reporting date only), so a mark spanning a gap enters exactly once.
              Monthly statistics use the common post-inception sample (first execution month
              through the liquidation month, later skipped months kept).
"""
import numpy as np
import pandas as pd

import pricing

FORWARD_NAMES = ["1y2y", "1y5y", "1y10y"]
FLIES = ["pca", "eq"]                      # PCA fly, equal-DV01 fly
LEGS = {name: pricing.FORWARDS[name] for name in FORWARD_NAMES}   # (start, length)
GROSS_BUDGET = 10_000.0                    # $ per bp of gross DV01 at full size (S3)
COST_BP = 0.25                             # half-spread per leg in bp (D6)
Z_LOOKBACK_YEARS = 1
Z_MIN_OBS = 200
EXEC_MAX_SESSIONS = 5                      # D10
WINDOW_END = {"libor": pd.Timestamp("2021-06-30"), "sofr": pd.Timestamp("2025-12-31")}


# --------------------------------------------------------------- curves
def build_curves(values, info, fwd, curve_name, windows, config=None):
    """Discount curve (pricing.ZeroCurve) for every priced date in `windows`, main D11 config."""
    cfg = pricing.MAIN_CONFIG if config is None else config
    dates = fwd.index[fwd["priced"] & fwd["window"].isin(windows)]
    return {d: pricing.curve_from_row(values.loc[d], curve_name, **cfg) for d in dates}


# --------------------------------------------------------------- Stage A/B: signal
def fly_level_bp(fwd):
    """F = f(1y5y) - 1/2 [f(1y2y) + f(1y10y)] in bp (NaN where not priced)."""
    return (fwd["1y5y"] - 0.5 * (fwd["1y2y"] + fwd["1y10y"])) * 1e4


Z_BAND = 1.0                               # threshold for the band (D14) signal: trade only |z| > 1


def position_scale(z, sizing="direction", z_band=Z_BAND):
    """S2 sizing rules (a = signed full-size scale in [-1, 1]):

      "direction"    a = sign(z)                          main baseline (any z>0 receive belly)
      "proportional" a = clip(z / 2, -1, 1)               pre-declared sensitivity
      "band"         a = sign(z) if |z| > z_band else 0   second signal (D14): trade only on
                     conviction; the dead zone -z_band < z < z_band targets FLAT (go/stay flat).

    The band rule is deliberately "flat in the band": inside (-1, 1) the target gross DV01 is 0,
    so at the next scheduled rebalance the book is rolled to flat (old contracts closed, no fresh
    leg opened). This is the literal reading of "z>1 receive the belly, z<-1 pay the belly" and is
    the turnover-reducing lever, which matters because costs dominate P&L. A "hold through the
    band" (hysteresis) variant is available as position_scale_hysteresis for a sensitivity run."""
    if sizing == "direction":
        return float(np.sign(z))
    if sizing == "proportional":
        return float(np.clip(z / 2.0, -1.0, 1.0))
    if sizing == "band":
        return float(np.sign(z)) if abs(z) > z_band else 0.0
    raise ValueError("sizing must be 'direction', 'proportional' or 'band'")


def build_signals(fwd, pca_df, windows, sizing="direction", z_band=Z_BAND):
    """One row per scheduled signal date (from step8): z-score inputs, z, a, and the frozen
    gross-normalised weights of both flies. signal_ok = PCA-eligible AND z defined.
    z_band is the threshold used only when sizing == "band" (trade only when |z| > z_band)."""
    ok = fwd["priced"] & fwd["window"].isin(windows)
    F = fly_level_bp(fwd)[ok]
    rows = []
    for s, r in pca_df.iterrows():
        row = {"signal_date": s, "pca_eligible": bool(r["pca_eligible"]), "skip_reason": r["skip_reason"]
               if isinstance(r["skip_reason"], str) else ""}
        hist = F[(F.index > s - pd.DateOffset(years=Z_LOOKBACK_YEARS)) & (F.index <= s)]
        row["z_obs"] = len(hist)
        if row["pca_eligible"]:
            sd = hist.std(ddof=1) if len(hist) > 1 else np.nan
            row.update({"fly_bp": F.get(s, np.nan), "fly_mean_bp": hist.mean(), "fly_sd_bp": sd})
            if len(hist) < Z_MIN_OBS:
                row["skip_reason"] = f"fewer than {Z_MIN_OBS} z-score observations"
            elif not np.isfinite(sd) or sd <= 0:
                row["skip_reason"] = "zero or undefined fly volatility"
            else:
                row["z"] = (row["fly_bp"] - row["fly_mean_bp"]) / sd
                row["a"] = position_scale(row["z"], sizing, z_band=z_band)
                for n in FORWARD_NAMES:
                    row[f"w_pca_{n}"] = r[f"pca_g_{n}"]
                    row[f"w_eq_{n}"] = r[f"eq_g_{n}"]
        row["signal_ok"] = row["pca_eligible"] and "z" in row
        rows.append(row)
    return pd.DataFrame(rows).set_index("signal_date")


# --------------------------------------------------------------- contract helpers
def _value(curve, c, d):
    """Mark-to-market ($) of one contract on date d: signed notional x receiver value per unit."""
    yrs = pricing.year_fraction(c["trade_date"], d)
    return c["sign"] * c["notional"] * pricing.age_forward(curve, c["start"], c["length"], c["K"], yrs)


def _held_dv01(curve, c, d):
    """$ per bp of one contract on date d (aged annuity)."""
    yrs = pricing.year_fraction(c["trade_date"], d)
    return c["notional"] * pricing.annuity(curve, c["start"] - yrs, c["length"]) * 1e-4


# --------------------------------------------------------------- Stage C-E: the backtest
def run_backtest(fwd, curves, signals, curve_name, trade_window, gross_budget=GROSS_BUDGET,
                 cost_bp=COST_BP, window_end=None):
    """Event loop over the calendar rows of `trade_window`.

    Returns a dict with:
      ledger  - one row per calendar date and fly: mark P&L split (roll, market), exit/entry cost,
                net, cumulative net, held gross DV01, contracts held, sessions spanned, event
      trades  - one row per contract opened or closed (date, fly, leg, side, notional, K, DV01, cost)
      events  - signal / execution / cancellation / liquidation log
      holds   - per-contract record (entry and exit) for reconciliation
    window_end overrides WINDOW_END[curve_name] (used only by the terminal-collision test); the
    loop stops after the window-end session.
    """
    cal = fwd.index[fwd["window"] == trade_window]
    pos_in_cal = {d: i for i, d in enumerate(cal)}
    window_end = WINDOW_END[curve_name] if window_end is None else pd.Timestamp(window_end)
    end_session = window_end
    while end_session.weekday() >= 5:
        end_session -= pd.Timedelta(days=1)

    book = {f: [] for f in FLIES}
    last_mark = {f: None for f in FLIES}        # date of the last valid mark of the current book
    pending = None
    ledger, trades, events, holds = [], [], [], []
    cum = {f: 0.0 for f in FLIES}
    unliquidated = None

    for d in cal:
        priced = bool(fwd.at[d, "priced"])
        curve = curves.get(d) if priced else None
        row = {f: {"date": d, "fly": f, "priced": priced, "roll": 0.0, "market": 0.0, "exit_cost": 0.0,
                   "entry_cost": 0.0, "sessions_spanned": np.nan, "event": ""} for f in FLIES}

        # 1. mark the existing book through this close (D10: no mark on unpriced days)
        for f in FLIES:
            if not book[f]:
                continue
            if not priced:
                row[f]["roll"] = row[f]["market"] = np.nan
                continue
            t0 = last_mark[f]
            c0 = curves[t0]
            roll = market = 0.0
            for c in book[f]:
                y0 = pricing.year_fraction(c["trade_date"], t0)
                y1 = pricing.year_fraction(c["trade_date"], d)
                sp = pricing.pnl_split(c0, curve, c["start"], c["length"], c["K"], y0, y1,
                                       notional=c["notional"], receive_fixed=c["sign"] > 0)
                roll += sp["roll"]
                market += sp["market"]
            row[f]["roll"], row[f]["market"] = roll, market
            row[f]["sessions_spanned"] = pos_in_cal[d] - pos_in_cal[t0]
            last_mark[f] = d

        # 2. execute a pending signal (first priced close within 5 sessions, same window).
        #    No fresh book is ever opened on the forced-liquidation session (S6).
        if pending is not None and d == end_session:
            events.append({"date": d, "event": "cancelled", "signal_date": pending["signal_date"],
                           "detail": "window-end session: no fresh book opened"})
            pending = None
        if pending is not None:
            if pos_in_cal[d] - pending["pos"] > EXEC_MAX_SESSIONS:
                events.append({"date": d, "event": "cancelled", "signal_date": pending["signal_date"],
                               "detail": "no eligible close within 5 sessions"})
                pending = None
            elif priced:
                s = pending["signal_date"]
                sig = signals.loc[s]
                for f in FLIES:
                    _close_book(book, f, d, curve, cost_bp, row, trades, holds, reason="roll")
                    a = sig["a"]
                    for n in FORWARD_NAMES:
                        target = a * gross_budget * sig[f"w_{f}_{n}"]
                        if target == 0:
                            continue
                        A = float(fwd.at[d, f"A_{n}"])
                        st, ln = LEGS[n]
                        c = {"fly": f, "leg": n, "start": st, "length": ln, "trade_date": d,
                             "signal_date": s, "K": float(fwd.at[d, n]), "sign": np.sign(target),
                             "notional": abs(target) / (A * 1e-4), "entry_dv01": abs(target), "entry_A": A}
                        cost = cost_bp * abs(target)
                        row[f]["entry_cost"] += cost
                        book[f].append(c)
                        trades.append({"date": d, "fly": f, "leg": n, "side": "open", "signal_date": s,
                                       "signed_dv01": target, "notional": c["notional"] * c["sign"],
                                       "rate_pct": c["K"] * 100, "annuity": A, "cost": cost})
                    last_mark[f] = d if book[f] else None
                    row[f]["event"] = (row[f]["event"] + " open").strip()
                events.append({"date": d, "event": "executed", "signal_date": s,
                               "detail": f"a = {sig['a']:+.2f}, z = {sig['z']:+.3f}, "
                                         f"{pos_in_cal[d] - pending['pos']} session(s) after signal"})
                pending = None

        # 3. form a new signal at a scheduled signal close
        if d in signals.index:
            sig = signals.loc[d]
            if sig["signal_ok"]:
                pending = {"signal_date": d, "pos": pos_in_cal[d]}
                events.append({"date": d, "event": "signal", "signal_date": d,
                               "detail": f"z = {sig['z']:+.3f}, a = {sig['a']:+.2f}"})
            else:
                events.append({"date": d, "event": "no signal", "signal_date": d,
                               "detail": sig["skip_reason"] or "not eligible"})

        # 4. forced liquidation at the predeclared window-end session (a signal formed at this
        #    close has no session left to execute and is cancelled)
        if d == end_session:
            if priced:
                for f in FLIES:
                    _close_book(book, f, d, curve, cost_bp, row, trades, holds, reason="window end")
                    last_mark[f] = None
                events.append({"date": d, "event": "liquidated", "signal_date": pd.NaT,
                               "detail": "predeclared window-end session"})
                if pending is not None:
                    events.append({"date": d, "event": "cancelled", "signal_date": pending["signal_date"],
                                   "detail": "window ended before execution"})
                    pending = None
            else:
                unliquidated = {f: list(book[f]) for f in FLIES}
                events.append({"date": d, "event": "unliquidated", "signal_date": pd.NaT,
                               "detail": "window-end session not priced; last mark reported separately"})

        # 5. ledger
        for f in FLIES:
            r = row[f]
            mark = (r["roll"] + r["market"]) if not (isinstance(r["roll"], float) and np.isnan(r["roll"])) else np.nan
            r["mark_pnl"] = mark
            r["net"] = (0.0 if np.isnan(mark) else mark) - r["exit_cost"] - r["entry_cost"]
            cum[f] += r["net"]
            r["cum_net"] = cum[f]
            r["contracts"] = len(book[f])
            r["held_gross_dv01"] = (sum(_held_dv01(curve, c, d) for c in book[f]) if (priced and book[f])
                                    else (0.0 if not book[f] else np.nan))
            ledger.append(r)
        if d == end_session:
            break

    led = pd.DataFrame(ledger).set_index(["date", "fly"]).sort_index()
    return {"ledger": led, "trades": pd.DataFrame(trades), "events": pd.DataFrame(events),
            "holds": pd.DataFrame(holds), "unliquidated": unliquidated}


def _close_book(book, f, d, curve, cost_bp, row, trades, holds, reason):
    """Close every contract of fly f at the close of d (already marked through d): charge the
    exit cost on the aged DV01 and record the hold for reconciliation."""
    for c in book[f]:
        yrs = pricing.year_fraction(c["trade_date"], d)
        if c["start"] - yrs < -1e-12:
            raise AssertionError(f"{c['fly']} {c['leg']} traded {c['trade_date'].date()} valued past its start")
        dv01 = _held_dv01(curve, c, d)
        cost = cost_bp * dv01
        value = _value(curve, c, d)
        row[f]["exit_cost"] += cost
        trades.append({"date": d, "fly": f, "leg": c["leg"], "side": f"close ({reason})",
                       "signal_date": c["signal_date"], "signed_dv01": -c["sign"] * dv01,
                       "notional": -c["notional"] * c["sign"],
                       "rate_pct": pricing.forward_swap_rate(curve, c["start"] - yrs, c["length"]) * 100,
                       "annuity": dv01 / c["notional"] / 1e-4, "cost": cost})
        holds.append({**{k: c[k] for k in ["fly", "leg", "signal_date", "trade_date", "K", "sign",
                                           "notional", "entry_dv01", "entry_A"]},
                      "exit_date": d, "exit_value": value, "exit_dv01": dv01, "exit_cost": cost,
                      "entry_cost": cost_bp * c["entry_dv01"], "reason": reason})
    if book[f]:
        row[f]["event"] = (row[f]["event"] + f" close ({reason})").strip()
    book[f].clear()


# --------------------------------------------------------------- monthly P&L (main comparison)
def monthly_pnl(ledger, fwd, trade_window):
    """Monthly P&L per fly between common valuation dates (last priced session of each month in
    the window - a reporting date only). Each component is the change in its cumulative sum, so a
    mark spanning a gap enters exactly once."""
    cal = fwd.index[(fwd["window"] == trade_window) & fwd["priced"]]
    val_dates = pd.Series(cal, index=cal).groupby(cal.to_period("M")).max().values
    out = []
    for f in FLIES:
        L = ledger.xs(f, level="fly").copy()
        comp = pd.DataFrame({
            "roll": L["roll"].fillna(0).cumsum(), "market": L["market"].fillna(0).cumsum(),
            "exit_cost": L["exit_cost"].cumsum(), "entry_cost": L["entry_cost"].cumsum(),
            "cum_net": L["cum_net"]})
        at = comp.loc[val_dates]
        m = at.diff()
        m.iloc[0] = at.iloc[0]
        m = m.rename(columns={"cum_net": "net"})
        m["fly"] = f
        m["held_gross_dv01"] = L.loc[val_dates, "held_gross_dv01"].values
        out.append(m)
    res = pd.concat(out)
    res.index.name = "valuation_date"
    res = res.reset_index()
    res = res.set_index(["valuation_date", "fly"]).sort_index()
    return res


def evaluation_months(monthly, res):
    """Common post-inception evaluation sample for monthly statistics: every valuation month from
    the month of the first execution through the month of the window-end liquidation, inclusive
    (later skipped or flat months stay in). Applied identically to both flies and both windows."""
    ev = res["events"]
    start = ev.loc[ev.event == "executed", "date"].min().to_period("M")
    end_ev = ev.loc[ev.event.isin(["liquidated", "unliquidated"]), "date"]
    end = (end_ev.max() if len(end_ev) else ev["date"].max()).to_period("M")
    months = monthly.index.get_level_values("valuation_date").to_period("M")
    return monthly[(months >= start) & (months <= end)]


def paired_monthly(monthly):
    """Wide monthly table: net P&L of each fly and the paired difference (PCA - equal-DV01)."""
    w = monthly["net"].unstack("fly")
    w["pca_minus_eq"] = w["pca"] - w["eq"]
    return w


# --------------------------------------------------------------- acceptance check
def reconcile_first_hold(res, curves, fwd):
    """Leg-by-leg reconciliation of the first holding period of both flies (from its entry to its
    exit at the next executed rebalance or liquidation).

    Per leg: entry (par rate, annuity, signed notional, DV01, entry cost), the two attribution
    marks over the whole hold - aged on the ENTRY curve to the exit date, then repriced on the EXIT
    curve - and the exit (value, aged DV01, exit cost). Checks: roll + market = exit value
    (entry value is 0 at par); the sum of the daily ledger's mark P&L over the hold equals the exit
    value; net hold P&L = exit value - entry cost - exit cost."""
    holds = res["holds"]
    first_trade = holds["trade_date"].min()
    h = holds[holds["trade_date"] == first_trade].copy()
    rows = []
    for _, c in h.iterrows():
        t0, t1 = c["trade_date"], c["exit_date"]
        y1 = pricing.year_fraction(t0, t1)
        st, ln = LEGS[c["leg"]]
        aged_on_entry = c["sign"] * c["notional"] * pricing.age_forward(curves[t0], st, ln, c["K"], y1)
        on_exit = c["sign"] * c["notional"] * pricing.age_forward(curves[t1], st, ln, c["K"], y1)
        rows.append({"fly": c["fly"], "leg": c["leg"], "entry_date": t0.date(), "exit_date": t1.date(),
                     "years_held": y1, "entry_rate_pct": c["K"] * 100, "entry_annuity": c["entry_A"],
                     "signed_notional": c["sign"] * c["notional"], "signed_entry_dv01": c["sign"] * c["entry_dv01"],
                     "mark_aged_on_entry_curve": aged_on_entry, "mark_on_exit_curve": on_exit,
                     "roll_down": aged_on_entry, "market_move": on_exit - aged_on_entry,
                     "exit_value": c["exit_value"], "exit_dv01": c["exit_dv01"],
                     "entry_cost": c["entry_cost"], "exit_cost": c["exit_cost"],
                     "net_hold_pnl": c["exit_value"] - c["entry_cost"] - c["exit_cost"]})
    rec = pd.DataFrame(rows)
    checks = {}
    for f in FLIES:
        r = rec[rec.fly == f]
        L = res["ledger"].xs(f, level="fly")
        t0, t1 = h["trade_date"].iloc[0], h["exit_date"].iloc[0]
        span = L.loc[(L.index > t0) & (L.index <= t1)]
        checks[f] = {
            "gross_entry_dv01": r["signed_entry_dv01"].abs().sum(),
            "roll_plus_market_minus_exit_value": (r["roll_down"] + r["market_move"] - r["exit_value"]).abs().max(),
            "daily_ledger_mark_pnl": span["mark_pnl"].sum(),
            "sum_exit_values": r["exit_value"].sum(),
            "ledger_minus_exit_values": span["mark_pnl"].sum() - r["exit_value"].sum(),
            "daily_roll_sum": span["roll"].sum(), "one_step_roll": r["roll_down"].sum(),
            "net_hold_pnl": r["net_hold_pnl"].sum(),
        }
        tr = res["trades"]
        opened = tr[(tr.fly == f) & (tr.date == t0) & (tr.side == "open")]
        closed = tr[(tr.fly == f) & (tr.date == t1) & tr.side.str.startswith("close")]
        checks[f].update({
            "entry_cost_minus_trade_log": r["entry_cost"].sum() - opened["cost"].sum(),
            "exit_cost_minus_trade_log": r["exit_cost"].sum() - closed["cost"].sum(),
            "net_minus_marks_less_costs": r["net_hold_pnl"].sum()
                - (span["mark_pnl"].sum() - opened["cost"].sum() - closed["cost"].sum()),
        })
    return rec, pd.DataFrame(checks)


def summarise(res, monthly, label):
    """Headline counts and totals for one run (development diagnostics, not holdout results).
    Totals use every month (flat months add zero); monthly statistics use the common
    post-inception evaluation sample (evaluation_months)."""
    ev = res["events"]
    em = evaluation_months(monthly, res)
    n_eval = em.index.get_level_values("valuation_date").nunique()
    out = {"run": label,
           "signals": int((ev.event == "signal").sum()), "executed": int((ev.event == "executed").sum()),
           "cancelled": int((ev.event == "cancelled").sum()),
           "first_execution": ev.loc[ev.event == "executed", "date"].min().date(),
           "liquidated_at_window_end": bool((ev.event == "liquidated").any()),
           "evaluation_months": n_eval}
    for f in FLIES:
        m = monthly.xs(f, level="fly")
        e = em.xs(f, level="fly")
        out.update({f"{f}_net_total": m["net"].sum(), f"{f}_roll_total": m["roll"].sum(),
                    f"{f}_market_total": m["market"].sum(),
                    f"{f}_gross_total": m["roll"].sum() + m["market"].sum(),
                    f"{f}_cost_total": m["exit_cost"].sum() + m["entry_cost"].sum(),
                    f"{f}_monthly_sd": e["net"].std(ddof=1)})
    out["pca_minus_eq_net"] = out["pca_net_total"] - out["eq_net_total"]
    return pd.Series(out)


def terminal_collision_test(fwd, curves, signals, curve_name, trade_window):
    """S6 test: move the window end onto an actual execution date of the main run and check that
    (i) no fresh book is opened on that session, (ii) the pending rebalance is logged as cancelled,
    (iii) the old book is liquidated there, only exit costs are charged that day (entry cost 0) and
    both books end flat. Returns the test date and a dict of check results (all should be True)."""
    base = run_backtest(fwd, curves, signals, curve_name, trade_window)
    ev = base["events"]
    t = ev.loc[ev.event == "executed", "date"].iloc[1]          # the second executed rebalance
    test = run_backtest(fwd, curves, signals, curve_name, trade_window, window_end=t)
    tr, tev, led = test["trades"], test["events"], test["ledger"]
    checks = {
        "no_open_on_window_end": not ((tr["date"] == t) & (tr["side"] == "open")).any(),
        "pending_cancelled": bool(((tev["date"] == t) & (tev["event"] == "cancelled")
                                   & tev["detail"].str.contains("window-end")).any()),
        "old_book_liquidated": bool(((tr["date"] == t) & tr["side"].str.contains("window end")).any()),
        "books_flat_at_end": bool((led.xs(t, level="date")["contracts"] == 0).all()),
        "only_exit_costs_charged": bool((led.xs(t, level="date")["entry_cost"] == 0).all()
                                        and (led.xs(t, level="date")["exit_cost"] > 0).all()),
        "loop_stopped_at_window_end": led.index.get_level_values("date").max() == t,
    }
    return t, checks
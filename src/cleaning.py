"""
cleaning.py - data cleaning functions for the PCA swap butterfly project.
Each step of notebooks/01_data_cleaning.ipynb calls one function here.

Rates stay in percentage points (1.2865 = 1.2865%) throughout cleaning;
they are converted to decimals only in the pricing code.
"""
import datetime as dt
import numpy as np
import pandas as pd
import openpyxl

SHEETS = ["LIBOR CURVE", "SOFR"]   # 'LIBOR Rates 1' repeats the USSWAP data, so it is not read


# ---------------------------------------------------------------- STEP 1
def excel_date_to_number(cell_date):
    """A number that Excel shows in date format. Excel counts days from 1-Jan-1900 = 1
    and has a fake 29-Feb-1900, so dates before 1-Mar-1900 start one day later."""
    start = dt.datetime(1899, 12, 31) if cell_date < dt.datetime(1900, 3, 1) else dt.datetime(1899, 12, 30)
    return (cell_date - start).total_seconds() / 86400


def _is_ticker(text):
    return isinstance(text, str) and ("Curncy" in text or "Index" in text)


def _read_sheet(ws):
    """Each ticker sits in the header row; under it are its own date column and,
    one column to the right, its value column."""
    rows = list(ws.iter_rows(values_only=True))
    header_row = next(i for i, r in enumerate(rows[:3]) if any(_is_ticker(c) for c in r))
    records, repairs = [], []
    for col, ticker in enumerate(rows[header_row]):
        if not _is_ticker(ticker):
            continue
        for r in rows[header_row + 1:]:
            if col + 1 >= len(r):
                continue
            date, value = r[col], r[col + 1]
            if not isinstance(date, dt.datetime) or value is None:
                continue                                    # blank rows below a shorter series
            if isinstance(value, dt.datetime):              # REPAIR: number stored in date format
                fixed = excel_date_to_number(value)
                repairs.append({"sheet": ws.title, "ticker": ticker, "date": date.date(),
                                "shown_as": str(value), "repaired_value": round(fixed, 6)})
                value = fixed
            if isinstance(value, (int, float)):
                records.append({"ticker": ticker, "date": date.date(), "value": float(value)})
    return records, repairs


def step1_read_and_repair(xlsx_path):
    """Read every ticker block, repair date-formatted numbers.
    Returns (raw, repairs, summary):
      raw      one row per (ticker, date, value)
      repairs  every repaired cell
      summary  start, end, count, min and max per ticker"""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    records, repairs = [], []
    for name in SHEETS:
        rec, rep = _read_sheet(wb[name])
        records += rec
        repairs += rep
    raw = pd.DataFrame(records)
    raw["date"] = pd.to_datetime(raw["date"])
    summary = (raw.groupby("ticker")
                  .agg(start=("date", "min"), end=("date", "max"), n_quotes=("value", "size"),
                       min_pct=("value", "min"), max_pct=("value", "max"))
                  .reset_index())
    return raw, pd.DataFrame(repairs), summary


# ---------------------------------------------------------------- STEP 2
# Tenor label -> Bloomberg ticker, per curve
LIBOR_TICKERS = {"ON": "US00O/N Index", "1M": "US0001M Index", "3M": "US0003M Index",
                 "6M": "US0006M Index", "12M": "US0012M Index",
                 **{f"{t}Y": f"USSWAP{t} Curncy" for t in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]}}
SOFR_TICKERS = {"ON": "SOFRRATE Index", "1M": "USOSFRA Curncy", "3M": "USOSFRC Curncy",
                "6M": "USOSFRF Curncy", "9M": "USOSFRI Curncy",
                **{f"{t}Y": f"USOSFR{t} Curncy" for t in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]}}

# Sample windows (agreed after the review). End dates are inclusive.
WINDOWS = pd.DataFrame([
    ("LIBOR", "development",  "2009-09-30", "2021-06-30", "Build and tune the strategy (first LIBOR swap quote: 30 Sep 2009)"),
    ("LIBOR", "overlap",      "2021-07-01", "2023-06-30", "Descriptive checks only: LIBOR-SOFR spread, data quality"),
    ("SOFR",  "early",        "2018-04-02", "2019-06-30", "Reference only: thin market, gaps and repeated quotes"),
    ("SOFR",  "warm_up",      "2019-07-01", "2021-06-30", "Main warm-up for the holdout (historical marks with unverified pricing provenance)"),
    ("SOFR",  "holdout",      "2021-07-01", "2025-12-31", "Out-of-sample test, run once with frozen settings"),
], columns=["curve", "window", "start", "end", "purpose"])
WINDOWS[["start", "end"]] = WINDOWS[["start", "end"]].apply(pd.to_datetime)


def _label_window(dates, curve):
    """Name of the window each date falls in (None if outside every window)."""
    lab = pd.Series(None, index=dates.index, dtype="object")
    for _, w in WINDOWS[WINDOWS.curve == curve].iterrows():
        lab[(dates >= w.start) & (dates <= w.end)] = w.window
    return lab


def step2_select_sample(raw):
    """Keep each curve's tickers inside its windows and tag every quote with its window.
    SOFR values before 2 Apr 2018 (they predate SOFR) are dropped.
    Returns (libor, sofr, dropped):
      libor, sofr  long tables: ticker, tenor, date, value (pct points), window
      dropped      count of quotes removed per curve and reason"""
    out, dropped = {}, []
    for curve, mapping in [("LIBOR", LIBOR_TICKERS), ("SOFR", SOFR_TICKERS)]:
        tenor_of = {v: k for k, v in mapping.items()}
        df = raw[raw.ticker.isin(tenor_of)].copy()
        df["tenor"] = df.ticker.map(tenor_of)
        df["window"] = _label_window(df.date, curve)
        before = df.date < WINDOWS[WINDOWS.curve == curve].start.min()
        after = df.date > WINDOWS[WINDOWS.curve == curve].end.max()
        dropped += [{"curve": curve, "reason": "before first window", "quotes": int(before.sum())},
                    {"curve": curve, "reason": "after last window", "quotes": int(after.sum())}]
        out[curve] = df[df.window.notna()].sort_values(["tenor", "date"]).reset_index(drop=True)
    return out["LIBOR"], out["SOFR"], pd.DataFrame(dropped)


def sofr_quote_quality(sofr):
    """Quote quality of each SOFR tenor in each window, measured on SOFR fixing dates
    (the dates with a SOFRRATE value), using raw quotes before any filling.
      missing        fixing dates with no quote
      repeats        adjacent fixing dates with the exact same quote (both present)
      longest_run    longest streak of consecutive repeats"""
    wide = sofr.pivot(index="date", columns="tenor", values="value")
    fixing_dates = wide["ON"].dropna().index
    swap_tenors = [t for t in SOFR_TICKERS if t != "ON"]
    rows = []
    for _, w in WINDOWS[WINDOWS.curve == "SOFR"].iterrows():
        d = fixing_dates[(fixing_dates >= w.start) & (fixing_dates <= w.end)]
        sub = wide.reindex(d)
        for t in swap_tenors:
            s = sub[t]
            both = s.notna() & s.shift().notna()
            rep = both & (s.diff() == 0)
            run = longest = 0
            for r in rep:
                run = run + 1 if r else 0
                longest = max(longest, run)
            rows.append({"window": w.window, "tenor": t, "fixing_dates": len(d),
                         "missing": int(s.isna().sum()), "adjacent_pairs": int(both.sum()),
                         "repeats": int(rep.sum()), "longest_run": longest})
        model = [t for t in swap_tenors if t != "15Y"]           # 1M-12Y: the inputs the model uses
        complete = int(sub[model].notna().all(axis=1).sum())
        rows.append({"window": w.window, "tenor": "ALL 1M-12Y complete", "fixing_dates": len(d),
                     "missing": len(d) - complete, "adjacent_pairs": None, "repeats": None, "longest_run": None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- STEP 3
# Inputs the baseline curve requires on a date (D5b). 15Y is kept for diagnostics only.
LIBOR_SWAPS = [f"{t}Y" for t in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]]
REQUIRED = {"LIBOR": ["3M"] + LIBOR_SWAPS,
            "SOFR": ["1M", "3M", "6M", "9M"] + [f"{t}Y" for t in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]]}
OPTIONAL = {"LIBOR": ["6M", "12M"],          # pricing sensitivity only (D5b)
            "SOFR": []}


def step3_align(long, curve):
    """Put one curve on its working calendar, keeping every calendar row (no fill, no drop).
      calendar  SOFR: SOFR fixing value dates (dates with a SOFRRATE value).
                LIBOR: union of dates with any required LIBOR swap quote.
    Returns (values, observed, info):
      values    wide table, rows = calendar dates, columns = tenors, raw values (NaN = no quote)
      observed  same shape, True where a raw value is present
      info      per date: window, complete_raw_curve, complete_with_optional, n_required_missing
    complete_raw_curve = all REQUIRED inputs observed. It is a prerequisite for PCA and
    execution; final eligibility also needs the quote checks, a successful bootstrap and the windows."""
    wide = long.pivot(index="date", columns="tenor", values="value").sort_index()
    if curve == "SOFR":
        cal = wide["ON"].dropna().index
    else:
        cal = wide[LIBOR_SWAPS].dropna(how="all").index
    values = wide.reindex(cal)
    observed = values.notna()
    req, opt = REQUIRED[curve], OPTIONAL[curve]
    info = pd.DataFrame(index=cal)
    info["window"] = _label_window(pd.Series(cal, index=cal), curve)
    info["complete_raw_curve"] = observed[req].all(axis=1)
    info["complete_with_optional"] = observed[req + opt].all(axis=1)
    info["n_required_missing"] = (~observed[req]).sum(axis=1)
    off_calendar = int(long[~long.date.isin(cal)].shape[0])   # quotes on dates outside the calendar: inventory only
    info.attrs["off_calendar_quotes"] = off_calendar
    return values, observed, info


def step3_summary(info, observed, curve):
    """Complete-curve counts per window, and missing counts per required tenor."""
    by_window = (info.groupby("window")
                     .agg(dates=("complete_raw_curve", "size"),
                          complete=("complete_raw_curve", "sum"),
                          complete_with_optional=("complete_with_optional", "sum")))
    missing = (~observed[REQUIRED[curve]]).groupby(info["window"]).sum().T
    return by_window, missing


# ---------------------------------------------------------------- STEP 4
# Frozen thresholds for the isolated-spike screen, in basis points (D9).
# Moves are converted to bp and rounded to BP_DECIMALS before comparing, so exact boundaries
# (e.g. a 10.0bp return) are not tipped across a threshold by floating-point error.
SPIKE_RULE = {"jump_bp": 25, "reversal_bp": 25, "return_within_bp": 10, "peer_move_max_bp": 5, "min_peers": 6}
BP_DECIMALS = 6


def _bp(x):
    """Percentage-point difference -> basis points, rounded to a fixed precision."""
    return (x * 100).round(BP_DECIMALS)


def _swap_tenors(curve):
    """Required inputs that are swaps (the screen is not applied to fixings, which spike for real)."""
    return [t for t in REQUIRED[curve] if t not in ("ON", "3M")] if curve == "LIBOR" else list(REQUIRED[curve])


def step4_flag_spikes(values, info, curve, rule=SPIKE_RULE):
    """Flag isolated one-session spikes in required swap tenors. A quote on session t is flagged if:
      - the tenor is observed on sessions t-1, t and t+1 (adjacent calendar sessions, no bridging)
      - |move t-1 -> t| > jump_bp, |move t -> t+1| > reversal_bp, and the two moves have opposite signs
      - |x_t+1 - x_t-1| < return_within_bp (it comes back to where it started)
      - the median |move t-1 -> t| across the OTHER required swap tenors is < peer_move_max_bp,
        with at least min_peers peers observed on both t-1 and t (15Y is not a peer)
    All comparisons are strict and made in bp at fixed precision (BP_DECIMALS).
    The flag becomes knowable only on t+1 (flag_known_on), because the rule uses the next quote.
    Enforcing flag_known_on when building each PCA window is a STRATEGY requirement; this step
    only records it and exports a retrospectively masked copy.
    Returns (flags, cleaned_values, cleaned_info):
      flags          one row per flagged quote, with the evidence
      cleaned_values copy of values with flagged quotes masked (source values are untouched)
      cleaned_info   info with completeness recomputed on the cleaned copy"""
    swaps = _swap_tenors(curve)
    moves_bp = _bp(values[swaps].diff())               # move from the previous calendar session, in bp
    idx = list(values.index)
    rows = []
    for t in swaps:
        x = values[t]
        prev, nxt = x.shift(1), x.shift(-1)
        d1, d2, net = _bp(x - prev), _bp(nxt - x), _bp(nxt - prev)
        peers = [p for p in swaps if p != t]
        peer_abs = moves_bp[peers].abs()
        peer_med = peer_abs.median(axis=1).round(BP_DECIMALS)
        peer_n = peer_abs.notna().sum(axis=1)
        hit = (x.notna() & prev.notna() & nxt.notna()
               & (d1.abs() > rule["jump_bp"]) & (d2.abs() > rule["reversal_bp"])
               & (np.sign(d1) != np.sign(d2))
               & (net.abs() < rule["return_within_bp"])
               & (peer_n >= rule["min_peers"]) & (peer_med < rule["peer_move_max_bp"]))
        for d in hit[hit].index:
            k = idx.index(d)
            rows.append({"curve": curve, "tenor": t, "date": d, "prev_date": idx[k - 1], "flag_known_on": idx[k + 1],
                         "prev": prev[d], "value": x[d], "next": nxt[d],
                         "move_bp": round(d1[d], 2), "reversal_bp": round(d2[d], 2), "net_bp": round(net[d], 2),
                         "peer_median_bp": round(peer_med[d], 2), "peers_observed": int(peer_n[d])})
    flags = pd.DataFrame(rows, columns=["curve", "tenor", "date", "prev_date", "flag_known_on", "prev", "value", "next",
                                        "move_bp", "reversal_bp", "net_bp", "peer_median_bp", "peers_observed"])
    for col in ["date", "prev_date", "flag_known_on"]:
        flags[col] = pd.to_datetime(flags[col])          # keeps date type even when there are no flags
    cleaned = values.copy()
    for _, f in flags.iterrows():
        cleaned.at[f.date, f.tenor] = np.nan            # masked only in the cleaned copy
    cleaned_info = info.copy()
    obs = cleaned.notna()
    cleaned_info["complete_raw_curve"] = obs[REQUIRED[curve]].all(axis=1)
    cleaned_info["complete_with_optional"] = obs[REQUIRED[curve] + OPTIONAL[curve]].all(axis=1)
    cleaned_info["n_required_missing"] = (~obs[REQUIRED[curve]]).sum(axis=1)
    cleaned_info["masked_bad_quote"] = False
    cleaned_info.loc[flags.date, "masked_bad_quote"] = True
    return flags, cleaned, cleaned_info


def step4_boundary_tests():
    """Synthetic checks of the exact thresholds. Each case puts one SOFR 5Y spike (a -> b -> c)
    on a flat curve whose other tenors all move by `peer` on the spike day.
    Returns a table: case, expected flag, actual flag, pass."""
    cases = [
        ("jump exactly 25bp (0.30 -> 0.55 -> 0.30)", 0.30, 0.55, 0.30, 0.0, False),
        ("jump 25.01bp",                              0.30, 0.5501, 0.30, 0.0, True),
        ("reversal exactly 25bp (1.00 -> 1.30 -> 1.05)", 1.00, 1.30, 1.05, 0.0, False),
        ("reversal 25.01bp",                          1.00, 1.30, 1.0499, 0.0, True),
        ("return exactly 10bp (0.90 -> 1.60 -> 1.00)", 0.90, 1.60, 1.00, 0.0, False),
        ("return 9.99bp",                             0.90, 1.60, 0.9999, 0.0, True),
        ("peer median exactly 5bp",                   2.00, 3.00, 2.00, 0.05, False),
        ("peer median 4.99bp",                        2.00, 3.00, 2.00, 0.0499, True),
        ("same-sign second move",                     2.00, 2.50, 3.00, 0.0, False),
    ]
    dates = pd.bdate_range("2020-01-06", periods=4)
    tenors = REQUIRED["SOFR"]
    out = []
    for name, a, b, c, peer, expected in cases:
        v = pd.DataFrame(2.0, index=dates, columns=["ON"] + tenors)
        v.loc[dates[2]:, [t for t in tenors if t != "5Y"]] += peer      # peers move by `peer` on the spike day
        v["5Y"] = [a, a, b, c]
        info = pd.DataFrame(index=dates)
        flags, _, _ = step4_flag_spikes(v, info, "SOFR")
        got = bool(((flags.tenor == "5Y") & (flags.date == dates[2])).any())
        out.append({"case": name, "expected_flag": expected, "flagged": got, "pass": got == expected})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- STEP 5
CARRY_MAX_SESSIONS = 3      # reporting sensitivity only: carry a usable quote forward at most 3 sessions


def _longest_run(mask):
    """Longest streak of consecutive True values."""
    run = longest = 0
    for m in mask:
        run = run + 1 if m else 0
        longest = max(longest, run)
    return longest


def step5_quote_age(cleaned_values, curve):
    """Sessions since the last USABLE quote, per tenor and calendar date, counted on the original calendar.
    Usable = present in the cleaned copy, so a masked suspect quote does not reset the age to zero.
    0 = usable quote today; NaN = no usable quote yet (before the first one)."""
    cols = REQUIRED[curve] + OPTIONAL[curve]
    usable = cleaned_values[cols].notna()
    pos = pd.Series(np.arange(len(cleaned_values)), index=cleaned_values.index)
    age = pd.DataFrame(index=cleaned_values.index, columns=cols, dtype="float64")
    for t in cols:
        last = pos.where(usable[t]).ffill()             # position of the last usable quote (NaN before the first)
        age[t] = pos - last
    return age


def step5_input_coverage(cleaned_values, cleaned_info, curve, max_age=CARRY_MAX_SESSIONS):
    """Daily INPUT coverage for marking (quote coverage only; an actual mark also needs successful pricing).
    Baseline (a): inputs_complete = all required inputs present in the cleaned copy. On other dates there is
      no mark (NaN, not zero P&L); positions stay open, and the next valid mark reports the P&L since the
      last valid mark. sessions_spanned = calendar sessions since the previous input-complete date.
    Sensitivity (b): carry the last usable quote forward for up to max_age sessions (past usable quotes
      only; a masked quote is never the source), and record which tenors were carried.
    Returns (coverage, carried_values)."""
    req = REQUIRED[curve]
    cov = pd.DataFrame(index=cleaned_values.index)
    cov["window"] = cleaned_info["window"]
    cov["inputs_complete"] = cleaned_info["complete_raw_curve"]
    pos = pd.Series(np.arange(len(cov)), index=cov.index)
    prev_ok = pos.where(cov["inputs_complete"]).ffill().shift(1)
    cov["sessions_spanned"] = (pos - prev_ok).where(cov["inputs_complete"])
    carried_values = cleaned_values[req].ffill(limit=max_age)           # only past usable quotes are carried
    carried = carried_values.notna() & cleaned_values[req].isna()
    cov["inputs_complete_with_carry"] = carried_values.notna().all(axis=1)
    cov["n_tenors_carried"] = carried.sum(axis=1)
    cov["tenors_carried"] = carried.apply(lambda r: ",".join(r.index[r]), axis=1).where(carried.any(axis=1), "")
    return cov, carried_values


def step5_input_pairs(cleaned_info):
    """Adjacent-session INPUT pairs before pricing: sessions t-1 and t are adjacent on the original calendar,
    both have a complete cleaned curve, and both fall in the same window (a pair never straddles a window
    boundary). A gap is never bridged. These are candidate pairs only; after the forwards are built, a pair
    counts toward the PCA minimum only if all three forwards price successfully at both ends."""
    c = cleaned_info["complete_raw_curve"]
    w = cleaned_info["window"]
    pair = c & c.shift(1, fill_value=False) & (w == w.shift(1))
    return pd.DataFrame({"window": w, "input_pair": pair})


def step5_report(cleaned_info, age, coverage, pairs, curve):
    """Quote-coverage report per window (not marks: actual marks also depend on successful pricing)."""
    rows = []
    for w, g in cleaned_info.groupby("window"):
        cv = coverage.loc[g.index]
        rows.append({"window": w, "dates": len(g),
                     "incomplete_days": int((~g.complete_raw_curve).sum()),
                     "longest_incomplete_run": _longest_run(~g.complete_raw_curve),
                     "input_pairs": int(pairs.loc[g.index, "input_pair"].sum()),
                     "intervals_between_complete_input_dates_spanning_2plus_sessions":
                         int((cv.sessions_spanned > 1).sum()),
                     "extra_input_complete_days_with_carry":
                         int((cv.inputs_complete_with_carry & ~cv.inputs_complete).sum())})
    by_window = pd.DataFrame(rows).set_index("window")
    max_age = age[REQUIRED[curve]].groupby(cleaned_info["window"]).max().T
    return by_window, max_age


# ---------------------------------------------------------------- STEP 6
TENOR_YEARS = {"ON": 1 / 360, "1M": 1 / 12, "3M": 0.25, "6M": 0.5, "9M": 0.75, "12M": 1.0,
               **{f"{t}Y": float(t) for t in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]}}
SPREAD_TENORS = [f"{t}Y" for t in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]]


def step6_reconciliation(info_raw, info_clean, curve):
    """Per window: calendar rows, complete raw curves, complete cleaned curves, and adjacent input pairs
    (raw and cleaned). Ties the cleaning decisions to the inputs the backtest will use."""
    pr, pc = step5_input_pairs(info_raw), step5_input_pairs(info_clean)
    out = pd.DataFrame({
        "calendar_rows": info_raw.groupby("window").size(),
        "complete_raw_curves": info_raw.groupby("window").complete_raw_curve.sum(),
        "complete_cleaned_curves": info_clean.groupby("window").complete_raw_curve.sum(),
        "input_pairs_raw": pr.groupby("window").input_pair.sum(),
        "input_pairs_cleaned": pc.groupby("window").input_pair.sum(),
    })
    out.insert(0, "curve", curve)
    return out


def step6_libor_sofr_spread(raw, start="2021-07-01", end="2023-06-30"):
    """LIBOR minus SOFR spot swap rate (bp) by tenor, on ALL dates in the overlap where both raw quotes exist
    (matched raw quote dates, independent of the curve calendars). Descriptive only: not a threshold."""
    w = raw.pivot(index="date", columns="ticker", values="value").loc[start:end]
    rows = []
    for t in SPREAD_TENORS:
        a, b = LIBOR_TICKERS[t], SOFR_TICKERS[t]
        j = w[[a, b]].dropna()
        s = (j[a] - j[b]) * 100
        rows.append({"tenor": t, "matched_dates": len(s), "median_bp": round(s.median(), 2),
                     "p10_bp": round(s.quantile(0.10), 2), "p90_bp": round(s.quantile(0.90), 2)})
    return pd.DataFrame(rows).set_index("tenor")


def step6_ranges(values, info, curve):
    """Min and max of each required input per window on the raw calendar values (suspect quote included),
    with the date each was reached."""
    rows = []
    for w, g in info.groupby("window"):
        v = values.loc[g.index, REQUIRED[curve]]
        for t in REQUIRED[curve]:
            s = v[t].dropna()
            if s.empty:
                continue
            rows.append({"curve": curve, "window": w, "tenor": t,
                         "min_pct": s.min(), "min_date": s.idxmin().date(),
                         "max_pct": s.max(), "max_date": s.idxmax().date()})
    return pd.DataFrame(rows)


def nearest_session(values, date):
    """Last calendar session on or before `date`."""
    return values.index[values.index <= pd.Timestamp(date)][-1]


def plot_tenor_history(values, curve, path=None):
    """Each required input over time (raw calendar values; gaps stay visible)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    tenors = REQUIRED[curve]
    colors = plt.cm.viridis(np.linspace(0, 0.95, len(tenors)))   # short tenors dark, long tenors light
    for t, c in zip(tenors, colors):
        ax.plot(values.index, values[t], lw=0.8, color=c, label=t)
    ax.set_title(f"{curve}: required inputs over time (raw quotes, %)")
    ax.set_ylabel("Rate (%)")
    ax.legend(ncol=8, fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


def plot_curve_snapshots(values, curve, dates, path=None):
    """Raw required inputs on selected dates, plotted as points against tenor (years). Lines join only
    neighbouring observed points, so a missing tenor leaves a visible gap. For LIBOR, the 3M fixing is
    marked separately from the swap quotes. Visual diagnostic: inversions and humps can be genuine; look for
    an isolated tenor that jumps out relative to its neighbours."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    swaps = [t for t in REQUIRED[curve] if not (curve == "LIBOR" and t == "3M")]
    x = [TENOR_YEARS[t] for t in swaps]
    for label, d in dates:
        s = nearest_session(values, d)
        y = values.loc[s, swaps].astype(float).to_numpy()
        line, = ax.plot(x, y, marker="o", ms=4, lw=1, label=f"{label} ({s.date()})")
        if curve == "LIBOR":
            ax.plot([TENOR_YEARS["3M"]], [values.loc[s, "3M"]], marker="s", ms=7, mfc="none",
                    color=line.get_color(), ls="none")
    if curve == "LIBOR":
        ax.plot([], [], marker="s", mfc="none", color="gray", ls="none", label="3M LIBOR fixing (hollow square)")
    ax.set_title(f"{curve}: raw required inputs on selected dates")
    ax.set_xlabel("Tenor (years)")
    ax.set_ylabel("Rate (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig
"""
pricing.py - curve bootstrap and 1-year-forward swap pricing for the PCA butterfly project.

Stage 2 of the project (after cleaning). See Methodology_Decision_Log.md, D5 and D11.
The notebook notebooks/02_curve_and_pricing.ipynb calls these functions.

Settings (D11, as amended after the curve review of 8 Dec 2026):
  P1  interpolation: linear on continuously-compounded zero rates (main). Robustness variants:
      linear on log discount factor, natural cubic spline on zero rates. ALL THREE hold the
      zero rate flat beyond the first and last nodes.
  P2  accrual: a fixed 365-day approximation to ACT/360, alpha = 365/360 per annual fixed
      period (true ACT/360 would use the actual days in each period, e.g. 366/360 across a
      leap year). Payment and node times stay at whole years (no dated schedule, no holiday
      calendar). The curve object carries its alpha, so the bootstrap, the annuity and aged
      valuation always use the same value.
  P3  forward start: exactly 1.0y from the valuation date; legs run exactly 2 / 5 / 10 years.
  P4  discounting: single-curve, self-discounting (approximation, not dual-curve / OIS).
  P5  validation: internal checks (par repricing, short-end anchors, zero at entry, DV01
      sizing and risk checks). Bloomberg SWPM comparison of fresh and aged forwards is OPEN.
  P6  short-end anchors: LIBOR 3M deposit at T = 0.25; SOFR 1M / 3M / 6M / 9M OIS anchors at
      T = 1/12, 0.25, 0.5, 0.75, each a single payment at maturity:
          D(T) = 1 / (1 + r * alpha * T).
      Simplification: actual OIS conventions can include a payment lag, which is ignored.

Time coordinate: actual calendar days / 365 (year_fraction). A forward that would be valued
past its start date raises an error - positions roll before they start.

Rates arrive from cleaning in PERCENTAGE POINTS (1.2865 = 1.2865%) and are converted to
decimals here. All curve functions work in decimals and in years.

Conventions are UNVERIFIED pending Bloomberg confirmation; they are stated in CONVENTIONS.
"""
import numpy as np
import pandas as pd

# --------------------------------------------------------------- settings (D11)
ALPHA_ACT360 = 365.0 / 360.0          # P2 main: fixed 365-day approximation to ACT/360
ALPHA_SIMPLE = 1.0                    # old P2-B setting, kept for the comparison runs

CONVENTIONS = {
    "fixed_frequency_per_year": 1,
    "fixed_day_count": "ACT/360 (Control sheet), approximated as alpha = 365/360 per annual period (P2)",
    "short_end": "LIBOR 3M deposit; SOFR 1M/3M/6M/9M single-payment OIS anchors, payment lag ignored (P6)",
    "floating_index": "3M LIBOR historically; daily SOFR on the Control sheet (unverified)",
    "settlement": "T+2 not modelled; exact 1.0y forward start (P3)",
    "discounting": "single-curve, self-discounting (P4); approximation, not OIS/dual-curve",
    "compounding": "continuous zero rates for interpolation (P1)",
    "time_coordinate": "actual calendar days / 365",
}

# Par-swap tenors used to bootstrap the curve, in integer years (required inputs, 1Y-12Y).
# 15Y is a diagnostic only and is not a curve node.
SWAP_TENOR_YEARS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12]

# P6: short-end anchors per curve, column label -> node time in years.
SHORT_END_NODES = {
    "libor": {"3M": 0.25},
    "sofr": {"1M": 1.0 / 12.0, "3M": 0.25, "6M": 0.5, "9M": 0.75},
}

# The three traded 1-year-forward swaps (D2): label -> (forward start years, swap length years).
FORWARDS = {"1y2y": (1.0, 2.0), "1y5y": (1.0, 5.0), "1y10y": (1.0, 10.0)}

DEFAULT_INTERP = "zero_linear"

# The frozen main configuration, and the comparison runs used to test each amendment (E1).
MAIN_CONFIG = {"short_end": True, "alpha": ALPHA_ACT360, "method": DEFAULT_INTERP}
COMPARISON_RUNS = {
    "base (old D11)":    {"short_end": False, "alpha": ALPHA_SIMPLE, "method": "zero_linear"},
    "i short end only":  {"short_end": True,  "alpha": ALPHA_SIMPLE, "method": "zero_linear"},
    "ii accrual only":   {"short_end": False, "alpha": ALPHA_ACT360, "method": "zero_linear"},
    "iii both (main)":   {"short_end": True,  "alpha": ALPHA_ACT360, "method": "zero_linear"},
    "iv both, log-DF":   {"short_end": True,  "alpha": ALPHA_ACT360, "method": "logdf_linear"},
}


class CurveInputError(ValueError):
    """Raised when a date's curve cannot be built from its inputs (missing tenor, bad value)."""


# --------------------------------------------------------------- interpolation (P1 / D5)
# One registry of functions f(t, node_years, zero_rates) -> continuously-compounded zero rate.
# ZeroCurve and the 11Y bootstrap gap both route through the SAME function. Every method holds
# the zero rate flat before the first node and after the last node.
def _interp_zero_linear(t, node_years, zero_rates):
    """P1 main: piecewise-linear on the zero rate, flat zero beyond the end nodes."""
    return np.interp(t, node_years, zero_rates, left=zero_rates[0], right=zero_rates[-1])


def _interp_logdf_linear(t, node_years, zero_rates):
    """D5 robustness: piecewise-linear on ln D(T) = -z(T) T between nodes (piecewise-constant
    instantaneous forwards), flat ZERO RATE beyond the end nodes (same boundary rule as the
    main method; holding ln D flat would instead make the zero rate explode near t = 0)."""
    t = np.asarray(t, dtype=float)
    ln_df = np.interp(t, node_years, -zero_rates * node_years)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_inside = -ln_df / np.where(t > 0, t, 1.0)
    return np.where(t <= node_years[0], zero_rates[0],
                    np.where(t >= node_years[-1], zero_rates[-1], z_inside))


def _interp_zero_cubic(t, node_years, zero_rates):
    """D5 robustness: natural cubic spline on the zero rate, flat zero beyond the end nodes.
    Falls back to linear-on-zero if SciPy is unavailable or there are fewer than 4 nodes."""
    try:
        from scipy.interpolate import CubicSpline
    except ImportError:
        return _interp_zero_linear(t, node_years, zero_rates)
    if node_years.size < 4:
        return _interp_zero_linear(t, node_years, zero_rates)
    cs = CubicSpline(node_years, zero_rates, bc_type="natural")
    t = np.asarray(t, dtype=float)
    return cs(np.clip(t, node_years[0], node_years[-1]))


INTERPOLATORS = {
    "zero_linear": _interp_zero_linear,
    "logdf_linear": _interp_logdf_linear,
    "zero_cubic": _interp_zero_cubic,
}


# --------------------------------------------------------------- curve object
class ZeroCurve:
    """A single-curve discount model on one valuation date.

    Holds continuously-compounded zero rates at the node times (short-end anchors and swap
    tenors), interpolated with `method`. Carries `alpha`, the accrual per annual fixed period
    used to build it, so every annuity priced off this curve uses the same accrual (P2).
    All times are in years from the valuation date; all rates are decimals.
    """
    def __init__(self, node_years, zero_rates, method=DEFAULT_INTERP, alpha=ALPHA_ACT360):
        node_years = np.asarray(node_years, dtype=float)
        zero_rates = np.asarray(zero_rates, dtype=float)
        if node_years.size == 0:
            raise ValueError("ZeroCurve needs at least one node")
        if method not in INTERPOLATORS:
            raise ValueError(f"unknown interpolation method {method!r}; choose from {list(INTERPOLATORS)}")
        order = np.argsort(node_years)
        self.node_years = node_years[order]
        self.zero_rates = zero_rates[order]
        self.method = method
        self.alpha = float(alpha)

    def zero_rate(self, t):
        """Continuously-compounded zero rate at time t (years)."""
        return INTERPOLATORS[self.method](t, self.node_years, self.zero_rates)

    def discount(self, t):
        """Discount factor D(t) = exp(-z(t) * t). D(0) = 1."""
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero_rate(t) * t)

    def shifted(self, bump):
        """A copy with every zero rate shifted by `bump` (decimal), same method and alpha."""
        return ZeroCurve(self.node_years, self.zero_rates + bump, self.method, self.alpha)


# --------------------------------------------------------------- bootstrap (Stage B)
def _fixed_payment_times(start_years, length_years, freq=None):
    """Fixed-leg payment times (years from valuation): start+1, start+2, ..., start+length."""
    freq = CONVENTIONS["fixed_frequency_per_year"] if freq is None else freq
    n = int(round(length_years * freq))
    return start_years + (1.0 / freq) * np.arange(1, n + 1)


def short_end_discount(rate_pct, t, alpha=ALPHA_ACT360):
    """P6 anchor: single payment at maturity, D(T) = 1 / (1 + r * alpha * T)."""
    return 1.0 / (1.0 + rate_pct / 100.0 * alpha * t)


def bootstrap_curve(par_rates_pct, tenor_years=SWAP_TENOR_YEARS, method=DEFAULT_INTERP,
                    alpha=ALPHA_ACT360, short_rates_pct=None):
    """Bootstrap a self-discounting zero curve (P2, P4, P6).

    par_rates_pct   : mapping tenor-years -> spot par swap rate (percentage points).
    short_rates_pct : optional mapping node time (years, < 1) -> short-end rate (pct points).
                      Each becomes a node with D(T) = 1 / (1 + r * alpha * T).
    alpha           : accrual per annual fixed period (P2), stored on the curve.

    Swaps: a spot par swap of maturity T satisfies c * alpha * sum_{i=1..T} D(i) + D(T) = 1,
    solved outward from 1Y:
        D(1) = 1 / (1 + c_1 alpha)
        D(T) = (1 - c_T alpha sum_{i<T} D(i)) / (1 + c_T alpha).
    The 11Y gap (between the 10Y and 12Y nodes) is solved jointly with 12Y by _solve_one_gap,
    interpolated with the same `method`. The short-end anchors only add nodes below 1Y; they
    do not enter any swap equation, so fresh 1-year-forward rates do not depend on them under
    the local (linear) interpolators.
    """
    missing = [t for t in tenor_years if t not in par_rates_pct or pd.isna(par_rates_pct[t])]
    if missing:
        raise CurveInputError(f"missing par rates for tenors {missing}")

    short = {}
    for t, r in (short_rates_pct or {}).items():
        if pd.isna(r):
            raise CurveInputError(f"missing short-end rate at {t:.4f}y")
        if not 0 < t < 1:
            raise CurveInputError(f"short-end node {t}y must lie strictly between 0 and 1")
        short[float(t)] = short_end_discount(float(r), float(t), alpha)

    D = {0: 1.0}
    for T in sorted(tenor_years):
        c = par_rates_pct[T] / 100.0
        gap = [yr for yr in range(1, T) if yr not in D]
        if not gap:
            D[T] = (1.0 - c * alpha * sum(D[yr] for yr in range(1, T))) / (1.0 + c * alpha)
        elif gap == [T - 1]:
            D[T], D[T - 1] = _solve_one_gap(D, short, T, c, alpha, method)
        else:
            raise CurveInputError(f"unsupported multi-year gap {gap} before tenor {T}")

    nodes = sorted(short) + [float(t) for t in sorted(tenor_years)]
    disc = np.array([short[t] for t in sorted(short)] + [D[t] for t in sorted(tenor_years)])
    if np.any(~np.isfinite(disc)) or np.any(disc <= 0):
        raise CurveInputError("bootstrap produced a non-positive or non-finite discount factor")
    node_years = np.array(nodes, dtype=float)
    return ZeroCurve(node_years, -np.log(disc) / node_years, method=method, alpha=alpha)


def _solve_one_gap(D, short, T, c, alpha, method):
    """Solve D(T) and the single missing interior node D(T-1) together (the 11Y gap).

    For a trial D(T), build a curve from every solved node (short-end anchors included) plus
    (T, D(T)), read D(T-1) off it with the curve's own `method`, and require the par equation
        c * alpha * (S + D(T-1) + D(T)) + D(T) = 1,
    with S the sum of solved annual discount factors below T-1. Bisection on (0, 1].
    """
    solved = sorted([(t, d) for t, d in short.items()] + [(yr, D[yr]) for yr in D if yr != 0])
    S = sum(D[yr] for yr in D if 0 < yr < T - 1)
    base_years = [t for t, _ in solved]
    base_disc = [d for _, d in solved]

    def d_mid_of(dT):
        years = np.array(base_years + [T], dtype=float)
        disc = np.array(base_disc + [dT], dtype=float)
        trial = ZeroCurve(years, -np.log(disc) / years, method=method, alpha=alpha)
        return float(trial.discount(T - 1))

    def resid(dT):
        return c * alpha * (S + d_mid_of(dT) + dT) + dT - 1.0

    lo, hi = 1e-12, 1.0
    f_lo = resid(lo)
    if f_lo * resid(hi) > 0:
        raise CurveInputError("gap solver did not bracket a root")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        f_mid = resid(mid)
        if f_mid * f_lo <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    dT = 0.5 * (lo + hi)
    return dT, d_mid_of(dT)


# --------------------------------------------------------------- swap / forward pricing (Stage C)
def annuity(curve, start_years, length_years):
    """Fixed-leg annuity A = sum_i alpha * D(t_i), with the curve's own alpha (P2)."""
    times = _fixed_payment_times(start_years, length_years)
    return float(np.sum(curve.alpha * curve.discount(times)))


def forward_swap_rate(curve, start_years, length_years):
    """Par rate (decimal) of a swap starting at start_years: s = (D(start) - D(end)) / A.
    start_years = 0 gives the spot par rate."""
    d_start = float(curve.discount(start_years))
    d_end = float(curve.discount(start_years + length_years))
    return (d_start - d_end) / annuity(curve, start_years, length_years)


def swap_value(curve, start_years, length_years, fixed_rate, notional=1.0, receive_fixed=True):
    """Value to the fixed RECEIVER (default): V = notional * (K - s) * A. Pay fixed flips sign."""
    s = forward_swap_rate(curve, start_years, length_years)
    v = notional * (fixed_rate - s) * annuity(curve, start_years, length_years)
    return v if receive_fixed else -v


def forward_rates(curve, forwards=FORWARDS):
    """Par rates (decimals) of the three traded forwards on one date."""
    return {name: forward_swap_rate(curve, st, ln) for name, (st, ln) in forwards.items()}


def forward_annuities(curve, forwards=FORWARDS):
    """Annuities (per unit notional) of the three traded forwards; DV01 = A * 1e-4 (sizing)."""
    return {name: annuity(curve, st, ln) for name, (st, ln) in forwards.items()}


# --------------------------------------------------------------- curve from a cleaned row
def curve_from_row(values_row, curve_name, short_end=True, alpha=ALPHA_ACT360,
                   method=DEFAULT_INTERP, tenor_years=SWAP_TENOR_YEARS):
    """Build a ZeroCurve from one row of the cleaned wide values table (pct points).

    curve_name : 'libor' or 'sofr' (selects the P6 short-end anchors).
    short_end  : include the P6 anchors (main: True).
    Raises CurveInputError if a required input is missing - an incomplete curve is never
    priced (D10); price_forwards_panel records the reason instead of stopping.
    """
    if curve_name not in SHORT_END_NODES:
        raise ValueError(f"curve_name must be one of {list(SHORT_END_NODES)}")
    par, missing = {}, []
    for t in tenor_years:
        v = values_row.get(f"{t}Y")
        if v is None or pd.isna(v):
            missing.append(f"{t}Y")
        else:
            par[t] = float(v)
    short = {}
    if short_end:
        for label, t in SHORT_END_NODES[curve_name].items():
            v = values_row.get(label)
            if v is None or pd.isna(v):
                missing.append(label)
            else:
                short[t] = float(v)
    if missing:
        raise CurveInputError(f"missing inputs {missing}")
    return bootstrap_curve(par, tenor_years, method=method, alpha=alpha, short_rates_pct=short)


def price_forwards_panel(values, info, curve_name, short_end=True, alpha=ALPHA_ACT360,
                         method=DEFAULT_INTERP, forwards=FORWARDS):
    """Price the traded forwards on EVERY row of the cleaned calendar.

    Returns one row per calendar date (no rows dropped) with:
      window, complete_raw_curve, priced (bool), fail_reason (empty when priced),
      the forward par rates (decimals) and annuities A_<name> (per unit notional).
    Days that are not complete (D10) or fail to bootstrap get NaN and a reason, and the run
    continues. Keeping the full calendar means a later .diff() cannot silently bridge a gap.
    """
    complete = info["complete_raw_curve"].reindex(values.index).fillna(False).astype(bool)
    window = info["window"].reindex(values.index)
    rows = []
    for d in values.index:
        row = {"date": d, "window": window.loc[d], "complete_raw_curve": bool(complete.loc[d]),
               "priced": False, "fail_reason": ""}
        nan_cols = {n: np.nan for n in forwards} | {f"A_{n}": np.nan for n in forwards}
        if not complete.loc[d]:
            rows.append(row | nan_cols | {"fail_reason": "incomplete curve (D10)"})
            continue
        try:
            curve = curve_from_row(values.loc[d], curve_name, short_end, alpha, method)
            fr, an = forward_rates(curve, forwards), forward_annuities(curve, forwards)
            rows.append(row | fr | {f"A_{n}": a for n, a in an.items()} | {"priced": True})
        except (ValueError, FloatingPointError) as e:
            rows.append(row | nan_cols | {"fail_reason": f"bootstrap: {e}"})
    out = pd.DataFrame(rows).set_index("date")
    out.attrs["config"] = {"curve": curve_name, "short_end": short_end, "alpha": alpha, "method": method}
    return out


# --------------------------------------------------------------- validation (Stage D, P5)
def check_reprice_par(curve, par_rates_pct, tenor_years=SWAP_TENOR_YEARS):
    """Re-price each input par swap off the curve; diff_bp should be ~0."""
    rows = []
    for t in tenor_years:
        s = forward_swap_rate(curve, 0.0, float(t)) * 100.0
        rows.append({"tenor_years": t, "input_pct": par_rates_pct[t], "repriced_pct": s,
                     "diff_bp": (s - par_rates_pct[t]) * 100.0})
    return pd.DataFrame(rows)


def check_short_end(curve, values_row, curve_name):
    """Re-price each P6 anchor: implied r = (1/D(T) - 1) / (alpha T); diff_bp should be ~0."""
    rows = []
    for label, t in SHORT_END_NODES[curve_name].items():
        implied = (1.0 / float(curve.discount(t)) - 1.0) / (curve.alpha * t) * 100.0
        quote = float(values_row[label])
        rows.append({"anchor": label, "t_years": t, "input_pct": quote, "repriced_pct": implied,
                     "diff_bp": (implied - quote) * 100.0})
    return pd.DataFrame(rows)


def check_zero_at_entry(curve, forwards=FORWARDS):
    """A swap struck at today's par rate is worth zero."""
    rows = []
    for name, (st, ln) in forwards.items():
        s = forward_swap_rate(curve, st, ln)
        rows.append({"forward": name, "par_rate_pct": s * 100.0,
                     "value_at_entry": swap_value(curve, st, ln, fixed_rate=s)})
    return pd.DataFrame(rows)


def dv01_sizing(curve, start_years, length_years, bump_bp=1.0, notional=1.0):
    """SIZING DV01 (used to size the fly legs): a direct bump of the forward par rate with
    the annuity held fixed. For a receiver struck at s, V = N (s - (s + b)) A = -N A b."""
    a = annuity(curve, start_years, length_years)
    return {"annuity": a, "sizing_dv01": -notional * a * bump_bp * 1e-4}


def dv01_zero_bump_check(curve, start_years, length_years, bump_bp=1.0, notional=1.0):
    """RISK CHECK (separate from sizing): shift every zero rate by bump_bp and revalue a
    receiver struck at today's par rate. The exact identity is
        dV = -N * A_bumped * dS,
    where dS is the change in the forward par rate. dS is not exactly 1bp (a parallel zero
    shift moves the par rate by slightly more than 1bp), which is why dV differs from the
    sizing DV01 -N A 1bp. This is not convexity."""
    b = bump_bp * 1e-4
    s0 = forward_swap_rate(curve, start_years, length_years)
    bumped = curve.shifted(b)
    s1 = forward_swap_rate(bumped, start_years, length_years)
    fd = swap_value(bumped, start_years, length_years, s0, notional) \
        - swap_value(curve, start_years, length_years, s0, notional)
    identity = -notional * annuity(bumped, start_years, length_years) * (s1 - s0)
    sizing = -notional * annuity(curve, start_years, length_years) * b
    return {"dS_bp": (s1 - s0) * 1e4, "fd_value_change": fd, "minus_A_bumped_dS": identity,
            "identity_diff": fd - identity, "sizing_dv01": sizing, "fd_over_sizing": fd / sizing}


# --------------------------------------------------------------- aged marks (Stage E)
def year_fraction(d0, d1):
    """Model time between two dates: actual calendar days / 365."""
    return (pd.Timestamp(d1) - pd.Timestamp(d0)).days / 365.0


def age_forward(curve_t1, start_years_at_entry, length_years, fixed_rate, years_elapsed,
                notional=1.0, receive_fixed=True):
    """Mark a forward struck earlier on a later curve (D10 marking).

    The start moves closer by years_elapsed; the leg length is unchanged. Valuing past the
    start date raises ValueError: positions roll before they start (P3), and a started swap
    would need its accrued and paid periods handled, which this model does not do.
    """
    if years_elapsed < 0:
        raise ValueError("years_elapsed must be non-negative")
    start_rem = start_years_at_entry - years_elapsed
    if start_rem < -1e-12:
        raise ValueError(f"forward has started ({-start_rem:.4f}y ago); roll before the start date")
    return swap_value(curve_t1, max(start_rem, 0.0), length_years, fixed_rate, notional, receive_fixed)


def mark_forward(curve_t1, entry_date, mark_date, start_years_at_entry, length_years, fixed_rate,
                 notional=1.0, receive_fixed=True):
    """age_forward with the elapsed time taken from calendar dates (days / 365)."""
    return age_forward(curve_t1, start_years_at_entry, length_years, fixed_rate,
                       year_fraction(entry_date, mark_date), notional, receive_fixed)


def rolldown_bp(curve, start_years, length_years, horizon_years):
    """Roll-down of the forward par rate over horizon_years on an unchanged curve (bp):
    s(start - h, length) - s(start, length)."""
    if horizon_years > start_years + 1e-12:
        raise ValueError("horizon runs past the forward start")
    return (forward_swap_rate(curve, start_years - horizon_years, length_years)
            - forward_swap_rate(curve, start_years, length_years)) * 1e4


def pnl_split(curve_t0, curve_t1, start_years_at_entry, length_years, fixed_rate,
              years_at_t0, years_at_t1, notional=1.0, receive_fixed=True):
    """Split the change in mark from t0 to t1 into roll-down and market move:
        roll   = V(curve_t0, aged to t1) - V(curve_t0, aged to t0)   (time passes, curve fixed)
        market = V(curve_t1, aged to t1) - V(curve_t0, aged to t1)   (curve moves, time fixed)
    years_at_t0 / years_at_t1 are the years since entry at each date. roll + market = total."""
    args = (start_years_at_entry, length_years, fixed_rate)
    kw = {"notional": notional, "receive_fixed": receive_fixed}
    v0 = age_forward(curve_t0, *args, years_at_t0, **kw)
    v_roll = age_forward(curve_t0, *args, years_at_t1, **kw)
    v1 = age_forward(curve_t1, *args, years_at_t1, **kw)
    return {"roll": v_roll - v0, "market": v1 - v_roll, "total": v1 - v0}


# --------------------------------------------------------------- comparison runs (E1)
def run_configs(values, info, curve_name, window, runs=COMPARISON_RUNS, forwards=FORWARDS,
                horizon_years=1.0 / 12.0, age_sessions=21):
    """For each configuration in `runs`, on every complete date of `window`, compute:
      fresh_<f> : fresh forward par rate (bp)
      roll_<f>  : roll-down of the par rate over horizon_years on the same curve (bp)
      aged_<f>  : mark of a receiver struck at par on date d, valued on the session
                  age_sessions rows later (same window, must be complete), elapsed time
                  from calendar days, in bp of notional
    Returns {run name: DataFrame indexed by date}."""
    in_win = info.index[(info["window"] == window).values]
    complete = info.loc[in_win, "complete_raw_curve"].astype(bool)
    results = {}
    for run, cfg in runs.items():
        curves = {d: curve_from_row(values.loc[d], curve_name, **cfg)
                  for d in in_win[complete.values]}
        rows = []
        for i, d in enumerate(in_win):
            if d not in curves:
                continue
            c0 = curves[d]
            row = {"date": d}
            j = i + age_sessions
            d1 = in_win[j] if j < len(in_win) else None
            for name, (st, ln) in forwards.items():
                k = forward_swap_rate(c0, st, ln)
                row[f"fresh_{name}"] = k * 1e4
                row[f"roll_{name}"] = rolldown_bp(c0, st, ln, horizon_years)
                row[f"aged_{name}"] = (age_forward(curves[d1], st, ln, k, year_fraction(d, d1)) * 1e4
                                       if d1 is not None and d1 in curves else np.nan)
            rows.append(row)
        results[run] = pd.DataFrame(rows).set_index("date")
    return results


def diff_summary(results, reference, forwards=FORWARDS):
    """Median and maximum |difference| of every run against `reference`, per measure and
    forward (bp). Differences are roll-down sensitivity, not error: there is no Bloomberg
    benchmark yet (P5)."""
    ref = results[reference]
    out = {}
    for run, df in results.items():
        if run == reference:
            continue
        d = (df - ref).abs()
        row = {}
        for measure in ["fresh", "aged", "roll"]:
            for name in forwards:
                col = d[f"{measure}_{name}"]
                row[(measure, name, "median")] = col.median()
                row[(measure, name, "max")] = col.max()
        out[run] = row
    table = pd.DataFrame(out).T
    table.columns = pd.MultiIndex.from_tuples(table.columns, names=["measure", "forward", "stat"])
    return table
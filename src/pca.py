"""
pca.py - valid pairs, scheduled month-end signals and rolling 3-point PCA for the butterfly project.

Stage 3 of the project (after curve and pricing). See Methodology_Decision_Log.md, D3, D3b, D10, D12.
The notebook notebooks/03_pca.ipynb calls these functions. Inputs are the full-calendar forward
panels data/clean/step7_<curve>_forwards.csv (par rates and annuities in decimals) and the
bad-quote log data/clean/step4_flags.csv.

Rules (D12, agreed 8 Dec 2026):
  Pairs     A daily change ends on date t and is valid only if t and the previous row of the
            cleaned calendar are adjacent, sit in the same window, and all three forwards are
            priced at both ends (D10). Changes are built on the FULL calendar first, then filtered,
            so a gap is never bridged. The same-window rule excludes the single SOFR pair
            30 Jun 2021 -> 1 Jul 2021 (warm-up -> holdout); the warm-up still feeds the holdout
            PCA through the rolling lookback.
  Schedule  The signal date is the last weekday of each calendar month, generated independently
            of the quote data. If that date is absent from the cleaned calendar or its curve did
            not price, no signal is formed for either fly and the reason is logged. (A predeclared
            holiday calendar is a possible later sensitivity.)
  Lookback  Valid pairs with end date in (signal date - 2 calendar years, signal date]; at least
            450 are required (D3b). pca_eligible = scheduled date priced AND >= 450 pairs.
            Actual execution (next eligible close, five-session expiry, final month-end with no
            session left) is decided in Stage 4, not here.
  PCA       Covariance matrix of the window's daily changes in bp (demeaned, ddof = 1), eigen-
            decomposed, eigenvalues sorted descending. Sign conventions: PC1 loadings sum > 0;
            PC2 has 1y10y loading > 1y2y loading; PC3 has belly (1y5y) loading > 0.
  Weights   DV01 weights, order (1y2y, 1y5y, 1y10y). PCA fly: zero in-sample exposure to PC1 and
            PC2, i.e. PC3 rescaled so the belly weight is 1. Equal-DV01 fly: (-1/2, 1, -1/2).
            Gross-normalised weights divide by sum |w_i| so both flies carry the same gross DV01 (D7).
  Sign      A positive weight means RECEIVE FIXED on that leg (gains when its rate falls). A positive
            fly position = receive the belly, pay the wings.
  Sizing    (Stage 4) weights are frozen at the signal close; at the actual execution close the
            notional of leg i for a gross budget G ($ per bp) is |G * w_i| / (A_i * 1e-4), with A_i
            the execution-date annuity from step7; direction = sign(w_i * position).
  Audit     flag_known_on is AUDITED, not enforced point-in-time: for each signal date, count flags
            on this curve whose flagged pair falls in that signal's lookback and whose flag_known_on
            is after the signal close. Eligible dates must show 0.
"""
import numpy as np
import pandas as pd

FORWARD_NAMES = ["1y2y", "1y5y", "1y10y"]
CHANGE_COLS = [f"d_{n}" for n in FORWARD_NAMES]

# Per strategy: which windows supply PCA history, and which window holds the signals / trades.
STRATEGY_WINDOWS = {
    "libor": {"pca_windows": ["development"], "trade_window": "development"},
    "sofr": {"pca_windows": ["warm_up", "holdout"], "trade_window": "holdout"},
}

MIN_PAIRS = 450                 # D3b
LOOKBACK_YEARS = 2              # D3b
EQUAL_DV01_WEIGHTS = np.array([-0.5, 1.0, -0.5])
WEAK_BELLY = 0.2                # |PC3 belly loading| below this makes belly-normalised weights unstable


# --------------------------------------------------------------- inputs
def load_forwards(path):
    """Read a full-calendar step7 forward panel. Checks the columns Stage 3/4 need are present
    (par rates and the annuities used for execution-date sizing)."""
    fwd = pd.read_csv(path, index_col="date", parse_dates=["date"])
    need = ["window", "priced"] + FORWARD_NAMES + [f"A_{n}" for n in FORWARD_NAMES]
    missing = [c for c in need if c not in fwd.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing} - re-run notebook 02 to regenerate step7")
    fwd["priced"] = fwd["priced"].astype(bool)
    return fwd.sort_index()


def load_flags(path, curve_name):
    """Bad-quote flags for one curve, with dates parsed."""
    flags = pd.read_csv(path, parse_dates=["date", "prev_date", "flag_known_on"])
    return flags[flags["curve"].str.lower() == curve_name].reset_index(drop=True)


# --------------------------------------------------------------- Stage A: valid pairs
def build_pairs(fwd, pca_windows):
    """Daily changes (bp) of the three forwards on the FULL calendar, then the validity flag.

    One row per calendar date t (the pair's end date) with prev_date (previous calendar row),
    window, the three changes in bp and `valid`: both rows priced, same window, and the window
    is one of pca_windows. Changes on invalid rows are kept for transparency but never used."""
    prev_date = pd.Series(fwd.index, index=fwd.index).shift(1)
    out = pd.DataFrame(index=fwd.index)
    out["prev_date"] = prev_date
    out["window"] = fwd["window"]
    for n, c in zip(FORWARD_NAMES, CHANGE_COLS):
        out[c] = (fwd[n] - fwd[n].shift(1)) * 1e4
    both_priced = fwd["priced"] & fwd["priced"].shift(1, fill_value=False)
    same_window = fwd["window"] == fwd["window"].shift(1)
    out["valid"] = both_priced & same_window & fwd["window"].isin(pca_windows)
    return out


# --------------------------------------------------------------- Stage B: schedule
def last_weekdays(start, end):
    """Last weekday (Mon-Fri) of every calendar month from start to end, generated from the
    calendar alone - no quote data - so the schedule is known in advance."""
    out = []
    for p in pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M"):
        d = p.end_time.normalize()
        while d.weekday() >= 5:
            d -= pd.Timedelta(days=1)
        out.append(d)
    return pd.DatetimeIndex(out)


def flag_audit(flags, signal_date, lookback_start):
    """Number of flags that touch this signal's lookback and were still unknown at its close.

    A flagged quote on date d enters two daily changes: the pair ending on d and the pair
    starting on d. At least one of them ends inside the lookback (lookback_start, signal_date]
    exactly when lookback_start <= d <= signal_date. The flag counts if, in addition,
    flag_known_on > signal_date (the cleaned panel used information not yet available)."""
    if flags is None or flags.empty:
        return 0
    touches = (flags["date"] >= lookback_start) & (flags["date"] <= signal_date)
    unknown = flags["flag_known_on"] > signal_date
    return int((touches & unknown).sum())


# --------------------------------------------------------------- Stage C: PCA
def pca_3(changes_bp):
    """Covariance PCA of an (n x 3) array of daily changes in bp.
    Returns eigenvalues (descending) and loadings as columns [PC1, PC2, PC3], with the sign
    conventions of D12 applied."""
    cov = np.cov(changes_bp, rowvar=False)          # demeaned, ddof = 1
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order].copy()
    if vecs[:, 0].sum() < 0:
        vecs[:, 0] *= -1
    if vecs[2, 1] < vecs[0, 1]:
        vecs[:, 1] *= -1
    if vecs[1, 2] < 0:
        vecs[:, 2] *= -1
    return vals, vecs


# --------------------------------------------------------------- Stage D: weights
def fly_weights(vecs):
    """DV01 weights (1y2y, 1y5y, 1y10y). PCA fly = PC3 / belly loading (zero exposure to PC1
    and PC2); equal-DV01 fly = (-1/2, 1, -1/2)."""
    pc3 = vecs[:, 2]
    return pc3 / pc3[1], EQUAL_DV01_WEIGHTS.copy()


def gross_normalise(w):
    """Scale so sum |w_i| = 1 (same gross DV01, D7)."""
    return w / np.abs(w).sum()


# --------------------------------------------------------------- run
def run_pca(fwd, pairs, flags, curve_name, min_pairs=MIN_PAIRS, lookback_years=LOOKBACK_YEARS):
    """One row per scheduled signal date (last weekday of each month of the trade window).

    Columns: in_calendar, priced, n_pairs, pca_eligible, skip_reason, flags_unknown,
    is_final_signal; and, when eligible: eigenvalues, variance shares, loadings, both flies'
    raw and gross-normalised weights, and diagnostics (PC3 belly loading, lambda2/lambda3,
    wings_opposite, orthogonality residual, equal-DV01 exposure to PC1/PC2, in-sample daily
    volatility of each gross-normalised fly on the same observations)."""
    cfg = STRATEGY_WINDOWS[curve_name]
    trade_dates = fwd.index[fwd["window"] == cfg["trade_window"]]
    schedule = last_weekdays(trade_dates.min(), trade_dates.max())
    valid = pairs[pairs["valid"]]
    rows = []
    for i, s in enumerate(schedule):
        lb_start = s - pd.DateOffset(years=lookback_years)
        in_cal = s in fwd.index
        priced = bool(fwd.at[s, "priced"]) if in_cal else False
        win = valid[(valid.index > lb_start) & (valid.index <= s)]
        n = len(win)
        row = {"signal_date": s, "lookback_start": lb_start, "in_calendar": in_cal, "priced": priced,
               "n_pairs": n, "flags_unknown": flag_audit(flags, s, lb_start),
               "is_final_signal": i == len(schedule) - 1}
        if not in_cal:
            reason = "scheduled date not in calendar"
        elif not priced:
            reason = "scheduled close not priced"
        elif n < min_pairs:
            reason = f"fewer than {min_pairs} pairs"
        else:
            reason = ""
        row["pca_eligible"] = reason == ""
        row["skip_reason"] = reason
        if row["pca_eligible"]:
            X = win[CHANGE_COLS].to_numpy()
            vals, vecs = pca_3(X)
            w_pca, w_eq = fly_weights(vecs)
            g_pca, g_eq = gross_normalise(w_pca), gross_normalise(w_eq)
            row.update({f"eig{k+1}": vals[k] for k in range(3)})
            row.update({f"share{k+1}": vals[k] / vals.sum() for k in range(3)})
            for k in range(3):
                for j, nm in enumerate(FORWARD_NAMES):
                    row[f"pc{k+1}_{nm}"] = vecs[j, k]
            for j, nm in enumerate(FORWARD_NAMES):
                row[f"pca_w_{nm}"] = w_pca[j]
                row[f"pca_g_{nm}"] = g_pca[j]
                row[f"eq_g_{nm}"] = g_eq[j]
            row.update({
                "pc3_belly": vecs[1, 2],
                "weak_belly": abs(vecs[1, 2]) < WEAK_BELLY,
                "eig_gap_23": vals[1] / vals[2],
                "wings_opposite": bool(w_pca[0] < 0 and w_pca[2] < 0),
                "pca_orth_resid": max(abs(w_pca @ vecs[:, 0]), abs(w_pca @ vecs[:, 1])),
                "eq_expo_pc1": g_eq @ vecs[:, 0],
                "eq_expo_pc2": g_eq @ vecs[:, 1],
                "pca_vol_bp": (X @ g_pca).std(ddof=1),
                "eq_vol_bp": (X @ g_eq).std(ddof=1),
            })
        rows.append(row)
    return pd.DataFrame(rows).set_index("signal_date")


def summarise(pca_df, curve_name):
    """One-line summary per strategy: schedule, eligibility, skips and ranges of key outputs."""
    e = pca_df[pca_df["pca_eligible"]]
    return pd.Series({
        "curve": curve_name,
        "scheduled_signals": len(pca_df),
        "pca_eligible": int(pca_df["pca_eligible"].sum()),
        "first_eligible": e.index.min().date() if len(e) else None,
        "skipped_not_in_calendar": int((pca_df["skip_reason"] == "scheduled date not in calendar").sum()),
        "skipped_not_priced": int((pca_df["skip_reason"] == "scheduled close not priced").sum()),
        "skipped_too_few_pairs": int(pca_df["skip_reason"].str.startswith("fewer").sum()),
        "pairs_on_eligible": f"{e['n_pairs'].min()}-{e['n_pairs'].max()}" if len(e) else "",
        "flags_unknown_on_eligible": int(e["flags_unknown"].sum()) if len(e) else 0,
        "share_pc1_median": e["share1"].median(),
        "share_pc3_median": e["share3"].median(),
        "pca_w_1y2y_median": e["pca_w_1y2y"].median(),
        "pca_w_1y10y_median": e["pca_w_1y10y"].median(),
        "weak_belly_dates": int(e["weak_belly"].sum()),
        "wings_not_opposite_dates": int((~e["wings_opposite"].astype(bool)).sum()),
        "eig_gap_23_min": e["eig_gap_23"].min(),
        "max_orth_resid": e["pca_orth_resid"].max(),
    })


# --------------------------------------------------------------- Stage E: charts
def plot_stability(pca_df, curve_name, out_path=None):
    """Three panels over eligible signal dates: PCA wing weights (belly = 1), variance shares,
    and the equal-DV01 fly's in-sample exposure to PC1 / PC2 (gross-normalised)."""
    import matplotlib.pyplot as plt
    e = pca_df[pca_df["pca_eligible"]]
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    ax[0].plot(e.index, e["pca_w_1y2y"], label="1y2y wing")
    ax[0].plot(e.index, e["pca_w_1y10y"], label="1y10y wing")
    ax[0].axhline(-0.5, ls="--", lw=0.8, color="grey", label="equal-DV01 wing (-0.5)")
    ax[0].set_ylabel("DV01 weight (belly = 1)")
    ax[0].legend(loc="best", fontsize=8)
    for k in range(1, 4):
        ax[1].plot(e.index, e[f"share{k}"], label=f"PC{k}")
    ax[1].set_ylabel("variance share")
    ax[1].set_yscale("log")
    ax[1].legend(loc="best", fontsize=8)
    ax[2].plot(e.index, e["eq_expo_pc1"], label="exposure to PC1")
    ax[2].plot(e.index, e["eq_expo_pc2"], label="exposure to PC2")
    ax[2].axhline(0, lw=0.8, color="grey")
    ax[2].set_ylabel("equal-DV01 fly exposure")
    ax[2].legend(loc="best", fontsize=8)
    fig.suptitle(f"{curve_name.upper()}: rolling 2-year PCA at scheduled month-ends")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
    return fig
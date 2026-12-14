"""
rate_plots.py - descriptive time-series charts of the rates and the two butterflies.

Four charts the report asks for, each overlaying LIBOR (development, ~2009-2021) and SOFR
(warm-up + holdout, ~2018-2025) so the full 2009-2025 span is visible. The two indices are
NEVER bridged (the pipeline forbids a daily change crossing the LIBOR->SOFR switch), so each
curve is drawn as its own segment on the same axes.

  plot_5y_rate_history       the 5y swap rate through time
  plot_2s10s_slope           the 10y - 2y slope through time
  plot_fly_history           the standard (equal-DV01) fly and the PCA-weighted fly, per curve

Fly conventions (match src/backtest.fly_level_bp and src/pca):
  The strategy trades 1-year-FORWARD par rates 1y2y / 1y5y / 1y10y, so the faithful fly is built
  on those (default, use_forward=True). The standard / equal-DV01 fly is
      F_std = -0.5*r2 + 1*r5 - 0.5*r10      (pca.EQUAL_DV01_WEIGHTS = [-0.5, 1, -0.5])
  which equals backtest.fly_level_bp when applied to the forward rates. The PCA-weighted fly uses
  the belly-normalised PC3 weights (belly = 1) re-estimated each scheduled month-end over a rolling
  2y window (step8 columns pca_w_1y2y / pca_w_1y10y); between signal dates the weights are held
  constant (forward-filled). Set use_forward=False to build both flies on the SPOT 2Y/5Y/10Y
  columns of a step4 values panel instead.

All functions take an iterable of (curve_name, frame) pairs so one chart shows both indices.
Plotting conventions follow src/cleaning.py: single panel figsize=(11, 5), grid(alpha=0.3),
thin lines, title "...", save at dpi 150 guarded by `if path`, return the figure.
"""
import numpy as np
import pandas as pd


# colour per index so LIBOR and SOFR stay visually distinct across all charts
_CURVE_COLOR = {"libor": "tab:blue", "sofr": "tab:orange"}


def _col(curve):
    return _CURVE_COLOR.get(curve.lower(), None)


# --------------------------------------------------------------- rate accessors
def _spot(values, tenor):
    """Spot par rate (%) for a tenor column of a step4 wide values panel."""
    return values[tenor].astype(float)


def _forward(fwd, name):
    """1y-forward par rate as a percent series (fwd columns are in decimals)."""
    return fwd[name].astype(float) * 100.0


def rate_2_5_10(frame, use_forward=True):
    """Return (r2, r5, r10) as percent series from either a forward panel (use_forward=True;
    columns 1y2y/1y5y/1y10y) or a spot values panel (columns 2Y/5Y/10Y)."""
    if use_forward:
        return _forward(frame, "1y2y"), _forward(frame, "1y5y"), _forward(frame, "1y10y")
    return _spot(frame, "2Y"), _spot(frame, "5Y"), _spot(frame, "10Y")


# --------------------------------------------------------------- 1. 5y rate
def plot_5y_rate_history(curve_frames, use_forward=True, path=None):
    """The 5y swap rate through time, one line per index on shared axes.

    curve_frames: iterable of (curve_name, frame). frame is a forward panel (use_forward=True) or
    a step4 spot values panel (use_forward=False)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    which = "1y5y forward" if use_forward else "5Y spot"
    for curve, frame in curve_frames:
        r5 = _forward(frame, "1y5y") if use_forward else _spot(frame, "5Y")
        r5 = r5.dropna()
        ax.plot(r5.index, r5.values, lw=0.9, color=_col(curve), label=f"{curve.upper()} {which}")
    ax.set_title(f"5y swap rate through time ({which})")
    ax.set_ylabel("Rate (%)")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


# --------------------------------------------------------------- 2. 10y - 2y slope
def plot_2s10s_slope(curve_frames, use_forward=True, path=None):
    """The 10y - 2y slope through time (bp), one line per index on shared axes.

    Matches results.curve_factors slope_bp when use_forward=True: slope = (1y10y - 1y2y) * 1e4."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    which = "1y10y - 1y2y forward" if use_forward else "10Y - 2Y spot"
    for curve, frame in curve_frames:
        r2, _, r10 = rate_2_5_10(frame, use_forward=use_forward)
        slope = ((r10 - r2) * 100.0).dropna()          # percent-point diff -> bp
        ax.plot(slope.index, slope.values, lw=0.9, color=_col(curve),
                label=f"{curve.upper()} {which}")
    ax.axhline(0, lw=0.8, color="grey")
    ax.set_title(f"10y - 2y slope through time ({which})")
    ax.set_ylabel("Slope (bp)")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig


# --------------------------------------------------------------- fly builders
def standard_fly_bp(frame, use_forward=True):
    """Equal-DV01 (standard) 2s5s10s fly in bp: -0.5*r2 + 1*r5 - 0.5*r10."""
    r2, r5, r10 = rate_2_5_10(frame, use_forward=use_forward)
    return (r5 - 0.5 * (r2 + r10)) * 100.0             # percent-points -> bp


def pca_weights_daily(frame_index, pca_df):
    """Belly-normalised PCA wing weights (pca_w_1y2y, pca_w_1y10y) spread onto a daily index.

    Only PCA-eligible signal dates carry weights; they are held constant forward until the next
    signal date (step-wise), so each day uses the most recent month-end estimate. Belly weight is
    1 by construction."""
    e = pca_df[pca_df["pca_eligible"].astype(bool)]
    w = e[["pca_w_1y2y", "pca_w_1y10y"]].copy()
    w = w.reindex(w.index.union(frame_index)).sort_index().ffill()
    return w.reindex(frame_index)


def rolling_mean_std(series, years=2):
    """Trailing mean and std (ddof=1) of a series over a time-based window of `years`, matching
    the strategy's z-score construction (backtest.Z_LOOKBACK_YEARS = 2 over priced sessions):
    at each date, statistics use observations in (date - years, date]. Window length varies with
    the local observation density, exactly as the daily panel does. Returns (mean, std)."""
    s = series.dropna()
    off = pd.DateOffset(years=years)
    mean = pd.Series(index=s.index, dtype=float)
    std = pd.Series(index=s.index, dtype=float)
    for d in s.index:
        hist = s[(s.index > d - off) & (s.index <= d)]
        mean[d] = hist.mean()
        std[d] = hist.std(ddof=1) if len(hist) > 1 else np.nan
    return mean, std


def pca_fly_bp(frame, pca_df, use_forward=True):
    """PCA-weighted fly in bp using the per-date belly-normalised weights:
    w2*r2 + 1*r5 + w10*r10. Days before the first eligible signal are NaN (no weights yet)."""
    r2, r5, r10 = rate_2_5_10(frame, use_forward=use_forward)
    w = pca_weights_daily(frame.index, pca_df)
    fly = (w["pca_w_1y2y"] * r2 + r5 + w["pca_w_1y10y"] * r10) * 100.0
    return fly


# --------------------------------------------------------------- 3. the two flies
def plot_fly_history(curve_pca, use_forward=True, overlay_mean=False, mean_years=2,
                     mean_bands=False, path=None):
    """Standard (equal-DV01) and PCA-weighted fly through time, both indices.

    curve_pca: iterable of (curve_name, frame, pca_df). frame is a forward/spot panel, pca_df the
    step8 PCA table (index = signal_date) with pca_w_1y2y / pca_w_1y10y. The standard fly is drawn
    solid, the PCA fly dashed, coloured per index.

    overlay_mean: draw the trailing `mean_years` rolling mean of the STANDARD fly (dotted) - the
    z-score mean the signal uses (backtest.Z_LOOKBACK_YEARS = 2). The fly ABOVE this line => z>0 =>
    receive the belly; BELOW => z<0 => pay the belly; crossing it => z=0 => flat.
    mean_bands: additionally shade mean +/- 1 std (the +/-1 sigma used by the band signal)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    which = "1y-forward rates" if use_forward else "spot 2Y/5Y/10Y"
    for curve, frame, pca_df in curve_pca:
        c = _col(curve)
        std = standard_fly_bp(frame, use_forward=use_forward).dropna()
        pcaf = pca_fly_bp(frame, pca_df, use_forward=use_forward).dropna()
        ax.plot(std.index, std.values, lw=0.9, color=c, ls="-",
                label=f"{curve.upper()} standard fly (-0.5, 1, -0.5)")
        ax.plot(pcaf.index, pcaf.values, lw=0.9, color=c, ls="--",
                label=f"{curve.upper()} PCA-weighted fly")
        if overlay_mean:
            m, sd = rolling_mean_std(std, years=mean_years)
            ax.plot(m.index, m.values, lw=1.3, color=c, ls=":",
                    label=f"{curve.upper()} {mean_years}y rolling mean (signal threshold)")
            if mean_bands:
                ax.fill_between(m.index, (m - sd).values, (m + sd).values, color=c, alpha=0.08)
    ax.axhline(0, lw=0.8, color="grey")
    band_note = ", +/-1sigma band" if (overlay_mean and mean_bands) else ""
    mean_note = f"; {mean_years}y rolling mean = receive/pay threshold{band_note}" if overlay_mean else ""
    ax.set_title(f"2s5s10s butterfly through time, standard vs PCA-weighted ({which}{mean_note})")
    ax.set_ylabel("Butterfly value (bp)")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig

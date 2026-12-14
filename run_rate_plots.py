"""
Descriptive rate / butterfly charts. Loads the LIBOR (development) and SOFR (warm-up + holdout)
forward panels and the step8 PCA tables, then writes four PNGs to output/:

  step11_5y_rate_history.png   5y swap rate through time, LIBOR + SOFR
  step11_2s10s_slope.png       10y - 2y slope through time, LIBOR + SOFR
  step11_fly_history.png       standard vs PCA-weighted 2s5s10s fly, LIBOR + SOFR

The strategy trades 1-year-forward par rates, so the charts use the forward panels by default
(the same rates backtest.fly_level_bp and the PCA weights act on). Set USE_FORWARD = False to
build everything on the SPOT 2Y/5Y/10Y columns of the step4 cleaned value panels instead.

The two indices are drawn as separate segments on shared axes (they are never bridged), so the
pair spans ~2009-2025.
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))
import pca, rate_plots  # noqa: E402

CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

USE_FORWARD = True          # trade-faithful forward rates; set False for spot 2Y/5Y/10Y
CURVES = ["libor", "sofr"]


def load_curve(curve):
    """Return (forward_or_spot_frame, pca_df) for one index."""
    if USE_FORWARD:
        frame = pca.load_forwards(CLEAN / f"step7_{curve}_forwards.csv")
        # restrict to the strategy's own windows so plotted rates are the traded history only
        windows = pca.STRATEGY_WINDOWS[curve]["pca_windows"]
        frame = frame[frame["window"].isin(windows)]
    else:
        frame = pd.read_csv(CLEAN / f"step4_{curve}_values_clean.csv",
                            index_col="date", parse_dates=["date"]).sort_index()
    pca_df = pd.read_csv(CLEAN / f"step8_{curve}_pca.csv", index_col="signal_date",
                         parse_dates=["signal_date", "lookback_start"])
    return frame, pca_df


def main():
    loaded = {c: load_curve(c) for c in CURVES}
    frames = [(c, loaded[c][0]) for c in CURVES]
    with_pca = [(c, loaded[c][0], loaded[c][1]) for c in CURVES]

    rate_plots.plot_5y_rate_history(frames, use_forward=USE_FORWARD,
                                    path=OUT / "step11_5y_rate_history.png")
    rate_plots.plot_2s10s_slope(frames, use_forward=USE_FORWARD,
                                path=OUT / "step11_2s10s_slope.png")
    rate_plots.plot_fly_history(with_pca, use_forward=USE_FORWARD,
                                overlay_mean=True, mean_years=1, mean_bands=False,
                                path=OUT / "step11_fly_history.png")

    for c in CURVES:
        frame = loaded[c][0]
        print(f"{c.upper():5s}: {len(frame)} rows, {frame.index.min().date()} -> {frame.index.max().date()}")
    print(f"wrote 3 charts to {OUT}")


if __name__ == "__main__":
    main()

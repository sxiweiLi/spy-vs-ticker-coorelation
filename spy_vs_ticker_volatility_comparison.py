"""
Research: volatility co-movement between SPY and a user-chosen ticker.

Daily log returns, rolling 20-day volatility and correlation, plots + summary stats.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

SPY_SYMBOL = "SPY"
DEFAULT_PERIOD = "5y"
ROLL_WINDOW = 20


def get_data(ticker: str, period: str = DEFAULT_PERIOD) -> pd.DataFrame:
    """
    Download adjusted close prices for SPY and `ticker`, aligned on common dates.

    yfinance with auto_adjust=True uses split/dividend-adjusted prices in the
    'Close' column (equivalent to adjusted close for research use).
    """
    sym = ticker.strip().upper()
    if not sym:
        raise ValueError("ticker must be non-empty")
    if sym == SPY_SYMBOL:
        raise ValueError("Use a ticker other than SPY for the comparison leg.")

    spy = yf.download(SPY_SYMBOL, period=period, progress=False, auto_adjust=True)
    y = yf.download(sym, period=period, progress=False, auto_adjust=True)
    if spy.empty or y.empty:
        raise RuntimeError("Empty download for SPY and/or ticker.")

    s_spy = spy["Close"].squeeze()
    s_y = y["Close"].squeeze()
    if isinstance(s_spy, pd.DataFrame):
        s_spy = s_spy.iloc[:, 0]
    if isinstance(s_y, pd.DataFrame):
        s_y = s_y.iloc[:, 0]

    df = (
        pd.concat({SPY_SYMBOL: s_spy, sym: s_y}, axis=1)
        .sort_index()
        .dropna(how="any")
    )
    if df.empty:
        raise RuntimeError("No overlapping dates after alignment.")
    return df


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns: r_t = log(P_t / P_{t-1})."""
    return np.log(df / df.shift(1)).dropna(how="any")


def compute_rolling_volatility(returns: pd.DataFrame, window: int = ROLL_WINDOW) -> pd.DataFrame:
    """Rolling standard deviation of daily log returns (per column)."""
    return returns.rolling(window=window, min_periods=window).std()


def compute_rolling_correlation(returns: pd.DataFrame, window: int = ROLL_WINDOW) -> pd.Series:
    """Rolling Pearson correlation between the two return columns."""
    cols = list(returns.columns)
    if len(cols) != 2:
        raise ValueError("returns must have exactly two columns (SPY and ticker).")
    a, b = cols[0], cols[1]
    return returns[a].rolling(window=window, min_periods=window).corr(returns[b])


def summary_statistics(
    vol: pd.DataFrame,
    roll_corr: pd.Series,
    returns: pd.DataFrame,
    sym: str,
    window: int = ROLL_WINDOW,
) -> None:
    vol_clean = vol.dropna(how="any")
    rc_clean = roll_corr.dropna()
    spy_col, leg_col = returns.columns[0], returns.columns[1]

    print(f"\n--- Summary statistics (SPY vs {sym}) ---")
    print(f"Mean rolling {window}d vol (log-ret std) - {spy_col}: {vol_clean[spy_col].mean():.6f}")
    print(f"Mean rolling {window}d vol (log-ret std) - {leg_col}:  {vol_clean[leg_col].mean():.6f}")
    if len(vol_clean) >= 2:
        vcorr = vol_clean[spy_col].corr(vol_clean[leg_col])
        print(f"Correlation between vol_{spy_col} and vol_{leg_col}: {vcorr:.6f}")
    else:
        print("Correlation between vol series: n/a (insufficient overlap)")
    if len(rc_clean) > 0:
        print(f"Average rolling {window}d return correlation: {rc_clean.mean():.6f}")
    else:
        print("Average rolling return correlation: n/a")


def plot_results(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    vol: pd.DataFrame,
    roll_corr: pd.Series,
    save_path: str | None = None,
    window: int = ROLL_WINDOW,
) -> None:
    spy_col, leg_col = prices.columns[0], prices.columns[1]

    # Normalized prices (start at 100)
    norm = prices.div(prices.iloc[0]).mul(100.0)

    fig1, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

    axes[0].plot(norm.index, norm[spy_col], label=spy_col, lw=1.2)
    axes[0].plot(norm.index, norm[leg_col], label=leg_col, lw=1.2)
    axes[0].set_ylabel("Normalized price (=100 at start)")
    axes[0].set_title(f"{spy_col} vs {leg_col} — normalized adjusted close")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.25)

    vplot = vol.dropna(how="any")
    axes[1].plot(vplot.index, vplot[spy_col], label=f"vol {spy_col}", lw=1.2)
    axes[1].plot(vplot.index, vplot[leg_col], label=f"vol {leg_col}", lw=1.2)
    axes[1].set_ylabel(f"{window}d rolling std (log returns)")
    axes[1].set_title("Rolling volatility")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.25)

    rc = roll_corr.dropna()
    axes[2].plot(rc.index, rc.values, color="darkgreen", lw=1.2)
    axes[2].set_ylabel("Correlation")
    axes[2].set_xlabel("Date")
    axes[2].set_title(f"{window}d rolling return correlation ({spy_col} vs {leg_col})")
    axes[2].axhline(0, color="gray", lw=0.8)
    axes[2].grid(True, alpha=0.25)

    fig1.tight_layout()

    fig2, (ax_s, ax_r) = plt.subplots(1, 2, figsize=(12, 5))
    vc = vol.dropna(how="any")
    ax_s.scatter(vc[spy_col], vc[leg_col], s=14, alpha=0.45, edgecolors="none")
    ax_s.set_xlabel(f"vol {spy_col}")
    ax_s.set_ylabel(f"vol {leg_col}")
    ax_s.set_title("Rolling volatility scatter")
    ax_s.grid(True, alpha=0.25)

    ax_r.scatter(returns[spy_col], returns[leg_col], s=14, alpha=0.35, edgecolors="none")
    ax_r.set_xlabel(f"{spy_col} daily log return")
    ax_r.set_ylabel(f"{leg_col} daily log return")
    ax_r.set_title("Daily log returns scatter")
    ax_r.axhline(0, color="gray", lw=0.6)
    ax_r.axvline(0, color="gray", lw=0.6)
    ax_r.grid(True, alpha=0.25)

    fig2.tight_layout()

    if save_path:
        base = save_path.rsplit(".", 1)[0] if save_path.endswith((".png", ".pdf", ".svg")) else save_path
        p1 = f"{base}_timeseries.png"
        p2 = f"{base}_scatters.png"
        fig1.savefig(p1, dpi=150)
        fig2.savefig(p2, dpi=150)
        print(f"Saved: {p1}, {p2}")
        plt.close(fig1)
        plt.close(fig2)
    else:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SPY vs ticker: rolling vol and return correlation (yfinance, matplotlib)."
    )
    parser.add_argument("--ticker", default=None, help="Stock ticker (prompted if omitted)")
    parser.add_argument(
        "--period",
        default=DEFAULT_PERIOD,
        help=f"yfinance period (default: {DEFAULT_PERIOD}, e.g. 5y, 2y, max)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=ROLL_WINDOW,
        help=f"Rolling window in trading days (default: {ROLL_WINDOW})",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Base path for figures (writes *_timeseries.png and *_scatters.png)",
    )
    args = parser.parse_args()

    raw = (args.ticker or "").strip()
    if not raw:
        raw = input("Ticker to compare vs SPY: ").strip()
    if not raw:
        raise SystemExit("No ticker entered.")

    window = max(2, int(args.window))

    prices = get_data(raw, period=args.period)
    sym = prices.columns[1]
    returns = compute_returns(prices)
    vol = compute_rolling_volatility(returns, window=window)
    roll_corr = compute_rolling_correlation(returns, window=window)

    summary_statistics(vol, roll_corr, returns, sym, window=window)
    plot_results(prices, returns, vol, roll_corr, save_path=args.save, window=window)


if __name__ == "__main__":
    main()

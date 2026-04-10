"""
SPY vs any ticker: daily return correlation on aligned dates.

If the input ticker first appears on Yahoo after 2000-01-01, both SPY and that
ticker are downloaded from that first bar onward (not from 2000). Otherwise
the window starts at 2000-01-01. (Yahoo's first bar is a practical proxy for
listing/IPO availability, not a legal IPO timestamp.)
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

BENCHMARK = "SPY"


def fetch_daily_close(ticker: str, start: str | None, end: str | None) -> pd.Series:
    df = yf.download(
        ticker,
        start=start,
        end=end,
        progress=False,
        auto_adjust=True,
    )
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}. Check ticker and date range.")
    close = df["Close"].squeeze()
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.copy()
    close.name = ticker.upper()
    return close


def first_yahoo_trading_day(ticker: str) -> pd.Timestamp:
    """Earliest date with prices in Yahoo Finance for this symbol (period=max)."""
    df = yf.download(
        ticker,
        period="max",
        progress=False,
        auto_adjust=True,
    )
    if df.empty:
        raise RuntimeError(f"No history for {ticker}.")
    return pd.Timestamp(df.index.min()).normalize()


def analysis_start_date(first_bar: pd.Timestamp, floor: pd.Timestamp) -> pd.Timestamp:
    """Start = max(floor, first Yahoo bar for ticker)."""
    return max(floor.normalize(), pd.Timestamp(first_bar).normalize())


def daily_returns(close: pd.Series) -> pd.Series:
    return close.pct_change().dropna()


def pearson_r_t_stat(r: float, n: int) -> tuple[float, int]:
    df = n - 2
    if df < 1:
        raise ValueError("Need at least n=3 pairs for t-statistic on correlation.")
    r = float(np.clip(r, -1.0, 1.0))
    denom = 1.0 - r * r
    if denom <= 1e-15:
        t_stat = float(np.copysign(np.inf, r))
    else:
        t_stat = r * np.sqrt(df / denom)
    return t_stat, df


def pair_returns(series_x: pd.Series, series_y: pd.Series) -> pd.DataFrame:
    out = pd.concat([series_x, series_y], axis=1, join="inner")
    out.columns = [series_x.name or "X", series_y.name or "Y"]
    return out.dropna()


def plot_correlation_scatter(paired: pd.DataFrame, outfile: str | None) -> None:
    col_x, col_y = paired.columns[0], paired.columns[1]
    x = paired[col_x].to_numpy(dtype=float)
    y = paired[col_y].to_numpy(dtype=float)
    n = len(paired)

    r = paired[col_x].corr(paired[col_y])
    t_stat, df_t = pearson_r_t_stat(r, n)
    slope, intercept = np.polyfit(x, y, 1)

    print(f"Pearson r = {r:.6f}")
    print(f"t-statistic = {t_stat:.6f}  (df = {df_t})")

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(x * 100, y * 100, s=12, alpha=0.35, edgecolors="none")

    xx = np.linspace(x.min(), x.max(), 200)
    ax.plot(xx * 100, (slope * xx + intercept) * 100, color="darkred", lw=2, label="OLS fit")

    ax.set_xlabel(f"{col_x} daily return (%)")
    ax.set_ylabel(f"{col_y} daily return (%)")
    d0 = paired.index.min().strftime("%Y-%m-%d")
    d1 = paired.index.max().strftime("%Y-%m-%d")
    ax.set_title(
        f"Aligned daily returns — {col_x} vs {col_y}\n"
        f"{d0} – {d1}  |  n={n:,}  |  r = {r:.4f}  |  t = {t_stat:.2f} (df={df_t})"
    )
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.25)
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    fig.tight_layout()

    if outfile:
        fig.savefig(outfile, dpi=150)
        print(f"Saved figure to {outfile}")
        plt.close(fig)
    else:
        plt.show()


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            f"Scatter of daily returns: {BENCHMARK} (x) vs your ticker (y). "
            "Start date = max(2000-01-01, first Yahoo bar for your ticker)."
        )
    )
    p.add_argument(
        "--ticker",
        default=None,
        help="Yahoo symbol vs SPY (e.g. AAPL). If omitted, you are prompted in the terminal.",
    )
    p.add_argument(
        "--floor",
        default="2000-01-01",
        help="Earliest allowed start if ticker traded before this (default: 2000-01-01)",
    )
    p.add_argument(
        "--end",
        default=None,
        help="End date YYYY-MM-DD (optional; yfinance end is exclusive)",
    )
    p.add_argument(
        "--save",
        default=None,
        help="Save figure to this path (optional)",
    )
    args = p.parse_args()

    raw = (args.ticker or "").strip()
    if not raw:
        raw = input(f"Ticker to compare vs {BENCHMARK} (Yahoo symbol, e.g. AAPL): ").strip()
    if not raw:
        raise SystemExit("No ticker entered.")

    floor = pd.Timestamp(args.floor)
    sym = raw.upper()
    first_bar = first_yahoo_trading_day(sym)
    start = analysis_start_date(first_bar, floor)

    print(f"{sym}: first Yahoo bar = {first_bar.strftime('%Y-%m-%d')}")
    print(f"Start used for {BENCHMARK} and {sym} = {start.strftime('%Y-%m-%d')}  (max of floor and first bar)")

    start_str = start.strftime("%Y-%m-%d")
    spy_close = fetch_daily_close(BENCHMARK, start_str, args.end)
    y_close = fetch_daily_close(sym, start_str, args.end)
    paired = pair_returns(daily_returns(spy_close), daily_returns(y_close))
    if paired.empty:
        raise RuntimeError("No overlapping return dates after alignment.")

    plot_correlation_scatter(paired, args.save)


if __name__ == "__main__":
    main()

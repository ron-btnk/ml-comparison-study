"""Market datasets: next-day direction (short term) and 3-12 month direction
(long term), built from daily closing prices downloaded with yfinance.

THE ONE RULE that everything here obeys: a feature in row t may only use
prices up to and including day t. The label of row t is about what happens
AFTER day t. mlstudy/leakage.py tests this rule mechanically.

Paper study only: no orders are placed anywhere, and no real money is involved.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..dataset import Dataset
from ..errors import StudyError
from . import loader

TRADING_DAYS_PER_YEAR = 252


# --------------------------------------------------------------------- prices
def load_prices(ticker: str, settings: dict, data_dir: Path) -> pd.Series:
    """Daily adjusted closing prices of one ticker, cached as Parquet in data/markets/.

    The date range is fixed in config.yaml and the file is downloaded once, so
    re-running the study later uses exactly the same prices.
    """
    folder = data_dir / "markets"
    folder.mkdir(parents=True, exist_ok=True)
    safe = ticker.replace("=", "_").replace("^", "_").replace("/", "_")
    path = folder / f"{safe}_{settings['start']}_{settings['end']}.parquet"
    if not path.exists():
        print(f"    downloading {ticker} prices ...")
        try:
            import yfinance as yf
            raw = yf.download(ticker, start=settings["start"], end=settings["end"],
                              auto_adjust=True, progress=False, multi_level_index=False)
        except Exception as exc:  # yfinance raises many different error types
            raise StudyError(
                f"Could not download prices for '{ticker}' ({type(exc).__name__}: {exc}).",
                "Check your internet connection and try again in a minute (Yahoo sometimes rate-limits).",
            ) from exc
        if raw is None or raw.empty or "Close" not in raw:
            raise StudyError(
                f"Yahoo Finance returned no prices for '{ticker}'.",
                "Check the ticker spelling in config.yaml (stocks like AAPL, forex like EURUSD=X), "
                "or try again in a minute.",
            )
        raw[["Close"]].to_parquet(path)
    close = pd.read_parquet(path)["Close"].dropna()
    close = close[close > 0]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.sort_index()


# ------------------------------------------------------------------- features
def short_term_features(close: pd.Series) -> pd.DataFrame:
    """Features for next-day prediction. Every one looks backwards only:
    `shift(k)` with k >= 0 and `rolling(...)` both use today and earlier days."""
    r = close.pct_change()  # today's return: close[t] / close[t-1] - 1
    f = pd.DataFrame(index=close.index)
    for k in range(5):
        f[f"ret_lag{k}"] = r.shift(k)             # returns of today and the 4 days before
    f["mean_5"] = r.rolling(5).mean()
    f["mean_20"] = r.rolling(20).mean()
    f["vol_5"] = r.rolling(5).std()                # recent choppiness
    f["vol_20"] = r.rolling(20).std()
    f["vs_ma20"] = close / close.rolling(20).mean() - 1   # distance from the 20-day average
    f["vs_ma50"] = close / close.rolling(50).mean() - 1
    gains, losses = r.clip(lower=0).rolling(14).mean(), (-r.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = gains / (gains + losses)         # share of recent movement that was upward
    f["weekday"] = close.index.day_of_week
    return f


def long_term_features(close: pd.Series) -> pd.DataFrame:
    """Features for multi-month prediction: slower versions of the same ideas."""
    r = close.pct_change()
    f = pd.DataFrame(index=close.index)
    for days in (21, 63, 126, 252):                # about 1, 3, 6 and 12 months
        f[f"ret_{days}"] = close / close.shift(days) - 1
    f["vol_63"] = r.rolling(63).std()
    f["vs_ma200"] = close / close.rolling(200).mean() - 1
    f["drawdown_252"] = close / close.rolling(252).max() - 1   # how far below the 1-year high
    return f


def label_and_return(close: pd.Series, horizon: int) -> tuple[pd.Series, pd.Series]:
    """Label of row t: is the close `horizon` days later above today's close?
    `shift(-horizon)` reaches into the future. That is correct for a label
    and forbidden for a feature."""
    fwd = close.shift(-horizon) / close - 1
    return (fwd > 0).astype(float).where(fwd.notna()), fwd


def is_forex(ticker: str) -> bool:
    return ticker.endswith("=X")  # Yahoo's naming for currency pairs, e.g. EURUSD=X


def _cost(ticker: str, settings: dict) -> float:
    """Cost of one trade as a fraction of its value.
    config.yaml gives basis points (1 bp = 0.01%), separately for stocks and forex."""
    return settings["cost_bps"]["forex" if is_forex(ticker) else "stocks"] / 10_000


def _extra(fwd, dates, asset, cost, horizon: int, day_number) -> pd.DataFrame:
    """Per-row information for the after-cost metric and the leakage checks.
    Never shown to the models."""
    return pd.DataFrame({
        "fwd_return": np.asarray(fwd, dtype=float),
        "cost": np.asarray(cost, dtype=float),
        "asset": np.asarray(asset),
        "horizon_days": horizon,
        "day_number": np.asarray(day_number),   # position of the row's day in the price history
        "periods_per_year": TRADING_DAYS_PER_YEAR / horizon,
        "date": pd.DatetimeIndex(pd.to_datetime(np.asarray(dates))).strftime("%Y-%m-%d"),
    })


# -------------------------------------------------------------------- loaders
def build_short_term(close: pd.Series, settings: dict, name: str) -> Dataset:
    X = short_term_features(close)
    y, fwd = label_and_return(close, horizon=1)
    # "Same as yesterday": did the price go up today? Known at today's close.
    y_prev = (close.pct_change() > 0).astype(int)
    keep = X.notna().all(axis=1) & y.notna()   # drop warm-up rows and the last day (no tomorrow yet)
    if keep.sum() < 300:
        raise StudyError(
            f"'{name}': only {int(keep.sum())} usable days of prices.",
            "Use an earlier 'start' date for markets in config.yaml.",
        )
    return Dataset(name, X[keep], y[keep].astype(int), "classification", "walk_forward",
                   y_prev=y_prev[keep], always_class=1, gap=1,
                   extra=_extra(fwd[keep], X.index[keep], name, _cost(name, settings), 1,
                                np.flatnonzero(keep.to_numpy())))


@loader("market_short")
def market_short(settings: dict, data_dir: Path) -> Dataset:
    """One ticker, daily rows, label = next day's direction (1 = up)."""
    close = load_prices(settings["ticker"], settings, data_dir)
    return build_short_term(close, settings, settings["ticker"])


def build_long_term(closes: dict[str, pd.Series], settings: dict, name: str) -> Dataset:
    """All tickers pooled, one row per ticker per NON-OVERLAPPING window.

    With a 12-month horizon, 20 years of one ticker give only about 20
    independent examples, too few to train on. Pooling the tickers gives each
    model enough rows. Rows are sorted by date, and the walk-forward gap is one
    whole period for all tickers, so a training label never reaches into a
    test period.
    """
    horizon = settings["horizon_days"]
    # Use only days on which every ticker traded (stocks and forex have
    # different holidays), so all tickers are sampled on the same dates.
    common = None
    for c in closes.values():
        common = c.index if common is None else common.intersection(c.index)
    parts = []
    for i, (ticker, close) in enumerate(closes.items()):
        close = close.loc[common]
        X = long_term_features(close)
        y, fwd = label_and_return(close, horizon)
        # "Same as yesterday": direction of the period that has just ended.
        prev = (close / close.shift(horizon) - 1 > 0).astype(int)
        # Take every `horizon`-th day, counted back from the end. Consecutive
        # samples are exactly one horizon apart, so their label windows
        # [t, t+horizon] touch but never overlap.
        pos = np.arange(len(close) - 1 - horizon, -1, -horizon)[::-1]
        part = X.iloc[pos].copy()
        part["is_forex"] = float(is_forex(ticker))
        part["_y"], part["_fwd"], part["_prev"] = y.iloc[pos], fwd.iloc[pos], prev.iloc[pos]
        part["_asset"], part["_cost"] = ticker, _cost(ticker, settings)
        part["_order"], part["_day"] = i, pos
        parts.append(part)
    df = pd.concat(parts)
    df = df[df.drop(columns=["_y", "_fwd"]).notna().all(axis=1) & df["_y"].notna()]
    df = df.rename_axis("date").reset_index().sort_values(["date", "_order"], kind="stable")
    X = df.drop(columns=["date", "_y", "_fwd", "_prev", "_asset", "_cost", "_order", "_day"])
    if len(df) < 60:
        raise StudyError(
            f"'{name}': only {len(df)} non-overlapping {horizon}-day windows.",
            "Use an earlier 'start' date for markets in config.yaml, or a shorter horizon.",
        )
    return Dataset(name, X, df["_y"].astype(int), "classification", "walk_forward",
                   y_prev=df["_prev"], always_class=1, gap=len(closes),
                   extra=_extra(df["_fwd"], df["date"], df["_asset"], df["_cost"], horizon, df["_day"]))


@loader("market_long")
def market_long(settings: dict, data_dir: Path) -> Dataset:
    tickers = settings["stocks"] + settings["forex"]
    closes = {t: load_prices(t, settings, data_dir) for t in tickers}
    return build_long_term(closes, settings, f"long_{settings['horizon_days']}d")

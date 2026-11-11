"""Day-to-day datasets: house prices, bike-share demand, spam detection."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from ..dataset import Dataset
from ..errors import StudyError
from . import loader
from .download import fetch


@loader("house_prices")
def house_prices(settings: dict, data_dir: Path) -> Dataset:
    """California housing (1990 census): one row per neighbourhood block.
    Target: the block's median house value in dollars.

    Note: values above $500,000 were recorded as 500,001 in the original
    census file, so the most expensive areas are capped."""
    path = fetch(settings["url"], data_dir / "house_prices_california.csv")
    df = pd.read_csv(path)
    y = df["median_house_value"]
    X = pd.get_dummies(df.drop(columns="median_house_value"), columns=["ocean_proximity"], dtype=float)
    return Dataset("house_prices", X, y, "regression", "shuffle")


@loader("bike_share")
def bike_share(settings: dict, data_dir: Path) -> Dataset:
    """Capital Bikeshare, Washington D.C., daily rentals 2011-2012 (UCI).

    This is a forecasting problem: rows are days in order. So it uses the
    walk-forward split (train on the past, test on later days), and the
    "same as yesterday" baseline is meaningful here.
    """
    csv = data_dir / "bike_share_day.csv"
    if not csv.exists():
        archive = fetch(settings["url"], data_dir / "bike_share.zip")
        try:
            with zipfile.ZipFile(archive) as z:
                csv.write_bytes(z.read("day.csv"))
        except (zipfile.BadZipFile, KeyError) as exc:
            archive.unlink(missing_ok=True)
            raise StudyError(
                f"The bike-share download is not the expected zip file ({exc}).",
                "Run the command again to re-download. If it keeps failing, update the 'url' of bike_share in config.yaml.",
            ) from exc
    df = pd.read_csv(csv).sort_values("dteday").reset_index(drop=True)
    y = df["cnt"]
    # Dropped on purpose:
    #   casual + registered = cnt, so keeping them would hand the model the answer
    #   instant, dteday     = row counter and date, not information about the day
    X = df.drop(columns=["cnt", "casual", "registered", "instant", "dteday"])
    # Yesterday's and last week's demand are known when forecasting today, and
    # the "same as yesterday" baseline uses yesterday's count. Giving the models
    # the same information keeps the comparison fair.
    X["cnt_yesterday"] = y.shift(1)
    X["cnt_last_week"] = y.shift(7)
    keep = X["cnt_last_week"].notna()  # the first 7 days have no history yet
    return Dataset("bike_share", X[keep], y[keep], "regression", "walk_forward", y_prev=y.shift(1)[keep])


@loader("spam")
def spam(settings: dict, data_dir: Path) -> Dataset:
    """UCI Spambase: 4,601 emails described by 57 word/character frequencies.
    Class 1 = spam."""
    path = fetch(settings["url"], data_dir / "spam_spambase.csv")
    df = pd.read_csv(path, header=None)
    X = df.iloc[:, :-1]
    X.columns = [f"f{i:02d}" for i in range(X.shape[1])]
    return Dataset("spam", X, df.iloc[:, -1].astype(int), "classification", "shuffle")

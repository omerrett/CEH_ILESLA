"""Early-winter ERA5 hourly 10 m gust tests against weekly Niño 3.4."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import permutation_test

from spring_precip_enso import SOUTH_ENGLAND_BOX, box_mean, relationship


REGIONS = {
    "southern England vicinity": SOUTH_ENGLAND_BOX,
    "UK vicinity (exploratory)": (61.0, -8.5, 50.0, 2.5),
}
BASELINE_YEARS = (1981, 2010)


def nd_nino34(weekly):
    """Return concurrent November–December Niño 3.4, requiring four weeks/month."""
    monthly = weekly.resample("MS").agg(["mean", "count"])
    monthly.loc[monthly["count"] < 4, "mean"] = np.nan
    selected = monthly.loc[monthly.index.month.isin((11, 12)), "mean"]
    table = pd.DataFrame({
        "year": selected.index.year,
        "month": selected.index.month,
        "value": selected.to_numpy(),
    }).pivot(index="year", columns="month", values="value")
    return table.reindex(columns=[11, 12]).dropna().mean(axis=1).rename("Niño 3.4 (°C)")


def hourly_file_to_daily(path):
    """Reduce one hourly gust file to regional daily mean of grid-cell maxima."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Hourly gust file not found: {path}")
    with xr.open_dataset(path) as ds:
        candidates = [name for name in ("fg10", "10fg") if name in ds]
        if len(candidates) != 1:
            raise ValueError(f"Expected hourly 10fg/fg10 in {path}; found {list(ds.data_vars)}")
        gust = ds[candidates[0]]
        if "valid_time" in gust.dims:
            gust = gust.rename({"valid_time": "time"})
        if set(("time", "latitude", "longitude")) - set(gust.dims) or gust.ndim != 3:
            raise ValueError(f"Unexpected gust dimensions in {path}: {gust.dims}")
        if gust.attrs.get("units") not in ("m s**-1", "m s-1", "m/s"):
            raise ValueError(f"Unexpected gust units in {path}: {gust.attrs.get('units')}")
        dates = pd.DatetimeIndex(gust.time.values)
        if dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError(f"Duplicate or unsorted hourly times in {path}")
        if len(dates) == 0:
            raise ValueError(f"No hourly values in {path}")
        if (dates.minute != 0).any() or (dates.second != 0).any():
            raise ValueError(f"Expected whole-hour UTC validity times in {path}")
        north, west, south, east = REGIONS["UK vicinity (exploratory)"]
        lat_indices = np.flatnonzero((gust.latitude.values >= south)
                                     & (gust.latitude.values <= north))
        lon_indices = np.flatnonzero((gust.longitude.values >= west)
                                     & (gust.longitude.values <= east))
        if not len(lat_indices) or not len(lon_indices):
            raise ValueError(f"UK vicinity outside spatial grid in {path}")
        subset = gust.isel(
            latitude=slice(lat_indices.min(), lat_indices.max() + 1),
            longitude=slice(lon_indices.min(), lon_indices.max() + 1),
        )
        pieces = {region: [] for region in REGIONS}
        periods = dates.to_period("M")
        for period in periods.unique():
            positions = np.flatnonzero(periods == period)
            expected = pd.date_range(period.start_time, period.end_time, freq="h")
            if period.month not in (11, 12) or not dates[positions].equals(expected):
                raise ValueError(f"Incomplete/non-ND hourly month {period} in {path}")
            # Read only one month and the UK vicinity at a time, then reduce
            # the 24 hourly interval maxima to each UTC validity-date maximum.
            values = subset.isel(time=slice(int(positions[0]), int(positions[-1]) + 1)).values
            if not np.isfinite(values).all():
                raise ValueError(f"Missing hourly gust cells in {period}, {path}")
            daily_values = values.reshape(period.days_in_month, 24, *values.shape[1:]).max(axis=1)
            daily = xr.DataArray(
                daily_values,
                dims=("time", "latitude", "longitude"),
                coords={"time": pd.date_range(period.start_time, periods=period.days_in_month),
                        "latitude": subset.latitude, "longitude": subset.longitude},
            )
            for region, bounds in REGIONS.items():
                pieces[region].append(pd.Series(
                    box_mean(daily, bounds).values,
                    index=pd.DatetimeIndex(daily.time.values), name=region,
                ))
        return {region: pd.concat(parts).sort_index() for region, parts in pieces.items()}


def daily_regions(paths):
    """Combine the four hourly files; reject gaps and duplicate calendar days."""
    paths = [Path(path).expanduser() for path in paths]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files: " + ", ".join(missing))
    pieces = [hourly_file_to_daily(path) for path in paths]
    combined = {}
    for region in REGIONS:
        series = pd.concat([part[region] for part in pieces]).sort_index()
        if series.index.has_duplicates or series.isna().any():
            raise ValueError(f"Duplicate/missing daily gust values in {region}")
        for year in sorted(series.index.year.unique()):
            dates = series.loc[(series.index.year == year) & series.index.month.isin((11, 12))]
            if len(dates) != 61:
                raise ValueError(f"Expected 61 November–December days in {year}, {region}; got {len(dates)}")
        combined[region] = series
    return combined


def _paired(nino, values):
    paired = pd.concat([nino, values.rename("Gust metric")], axis=1, join="inner").dropna().sort_index()
    if len(paired) < 10:
        raise ValueError("Fewer than 10 paired November–December seasons")
    return paired


def _metrics(paired, unit):
    metrics = relationship(paired)
    metrics[f"slope_{unit}_per_c"] = metrics.pop("slope_mm_per_c")
    return metrics


def test_daily_gusts(daily_by_region, weekly_nino):
    """Primary high-gust-day count, sensitivity checks, and El Niño composites."""
    nino = nd_nino34(weekly_nino)
    rows, composites, paired_by_region, thresholds = [], [], {}, {}
    for region, daily in daily_by_region.items():
        baseline = daily.loc[(daily.index.year >= BASELINE_YEARS[0])
                             & (daily.index.year <= BASELINE_YEARS[1])]
        if baseline.index.year.nunique() != 30:
            raise ValueError(f"Incomplete 1981–2010 threshold baseline for {region}")
        threshold = float(baseline.quantile(0.9))
        thresholds[region] = threshold
        for period, month in (("ND", None), ("November", 11), ("December", 12)):
            subset = daily if month is None else daily.loc[daily.index.month == month]
            count = subset.gt(threshold).groupby(subset.index.year).sum().astype(float)
            mean_max = subset.groupby(subset.index.year).mean()
            for metric_name, values, unit in (("high-gust days", count, "days"),
                                               ("mean daily maximum", mean_max, "mps")):
                paired = _paired(nino, values)
                rows.append({"region": region, "period": period, "metric": metric_name,
                             "threshold_mps": threshold, **_metrics(paired, unit)})
                if period == "ND" and metric_name == "high-gust days":
                    paired_by_region[region] = paired
                    strong = paired.loc[paired.iloc[:, 0] >= 1.0].iloc[:, 1].to_numpy()
                    neutral = paired.loc[paired.iloc[:, 0].abs() < 0.5].iloc[:, 1].to_numpy()
                    if min(len(strong), len(neutral)) >= 2:
                        test = permutation_test(
                            (strong, neutral), lambda a, b: np.mean(a) - np.mean(b),
                            n_resamples=10000, alternative="greater",
                            rng=np.random.default_rng(0),
                        )
                        composites.append({
                            "region": region, "strong_n": len(strong), "neutral_n": len(neutral),
                            "strong_mean_days": strong.mean(), "neutral_mean_days": neutral.mean(),
                            "difference_days": strong.mean() - neutral.mean(),
                            "one_sided_permutation_p": test.pvalue,
                        })
    return pd.DataFrame(rows), pd.DataFrame(composites), paired_by_region, thresholds

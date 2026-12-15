"""Test winter Niño 3.4 against following-spring ERA5 precipitation.

ERA5 input must be the CDS *monthly averaged reanalysis* single-level product.
Its total precipitation values are mean daily accumulations in metres/day.
"""

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import linregress, pearsonr, spearmanr


# Bounds are (north, west, south, east), in degrees.
SOUTH_ENGLAND_BOX = (52.5, -5.5, 50.5, 1.5)
EUROPE_CORRIDOR_BOX = (54.0, -6.0, 46.0, 40.0)


def winter_nino34(weekly):
    """Mean Dec(year-1), Jan(year), Feb(year), indexed by spring year.

    Every constituent calendar month must have at least four weekly values.
    """
    if not isinstance(weekly.index, pd.DatetimeIndex):
        raise ValueError("Niño 3.4 must have a DatetimeIndex")
    monthly = weekly.resample("MS").agg(["mean", "count"])
    monthly.loc[monthly["count"] < 4, "mean"] = np.nan
    winter = monthly.loc[monthly.index.month.isin([12, 1, 2]), "mean"]
    table = pd.DataFrame({
        "spring_year": winter.index.year + (winter.index.month == 12),
        "month": winter.index.month,
        "nino34": winter.to_numpy(),
    }).pivot(index="spring_year", columns="month", values="nino34")
    result = table.reindex(columns=[12, 1, 2]).dropna().mean(axis=1)
    return result.rename("DJF Niño 3.4 (°C)")


def monthly_era5_precip_mm(dataset):
    """Convert ERA5 monthly mean daily `tp` to each month's total in mm."""
    if "tp" not in dataset:
        raise ValueError("ERA5 dataset has no 'tp' variable")
    precip = dataset["tp"]
    if "valid_time" in precip.dims:
        precip = precip.rename({"valid_time": "time"})
    if set(("time", "latitude", "longitude")) - set(precip.dims):
        raise ValueError("tp requires time, latitude and longitude dimensions")
    if precip.ndim != 3:
        raise ValueError("tp must have exactly three dimensions")
    dates = pd.DatetimeIndex(precip.time.values)
    periods = dates.to_period("M")
    if periods.has_duplicates:
        raise ValueError("ERA5 tp has duplicate calendar months")
    if not dates.is_monotonic_increasing:
        precip = precip.sortby("time")
    units = precip.attrs.get("units", "")
    if units not in ("m", "m/day", "m d**-1"):
        raise ValueError(f"Unexpected tp units {units!r}; verify the CDS product")
    step_type = precip.attrs.get("GRIB_stepType")
    if step_type is not None and step_type != "avgad":
        raise ValueError("tp must come from ERA5 monthly mean daily accumulations")
    return (precip * (1000 * precip.time.dt.days_in_month)).assign_attrs(
        units="mm/month", source="ERA5 monthly averaged reanalysis tp",
    )


def spring_precip_mm(monthly_mm):
    """Sum complete March–May monthly totals by spring year."""
    spring = monthly_mm.where(monthly_mm.time.dt.month.isin([3, 4, 5]), drop=True)
    result = spring.groupby("time.year").sum("time", min_count=3)
    return result.assign_attrs(units="mm/MAM")


def box_mean(field, bounds, land_mask=None):
    """Cos(latitude)-weighted box mean; optionally exclude non-land cells."""
    north, west, south, east = bounds
    if not (south < north and west < east):
        raise ValueError("Invalid north, west, south, east bounds")
    subset = field.where(
        (field.latitude >= south) & (field.latitude <= north)
        & (field.longitude >= west) & (field.longitude <= east), drop=True,
    )
    if subset.sizes["latitude"] == 0 or subset.sizes["longitude"] == 0:
        raise ValueError("No ERA5 cells in the requested box")
    if land_mask is not None:
        subset = subset.where(land_mask >= 0.5)
    weights = np.cos(np.deg2rad(subset.latitude))
    return subset.weighted(weights).mean(("latitude", "longitude"))


def paired_years(winter_nino, precipitation):
    """Align a spring-year-indexed Niño series and precipitation series."""
    rain = pd.Series(precipitation.values, index=precipitation.year.values,
                     name="Precipitation (mm)")
    paired = pd.concat([winter_nino, rain], axis=1, join="inner").dropna()
    if len(paired) < 10:
        raise ValueError("Fewer than 10 complete paired years")
    return paired.sort_index()


def relationship(paired):
    """Pearson primary test plus rank and linear-trend sensitivity checks."""
    x = paired.iloc[:, 0].to_numpy(dtype=float)
    y = paired.iloc[:, 1].to_numpy(dtype=float)
    years = paired.index.to_numpy(dtype=float)
    if np.std(x) == 0 or np.std(y) == 0:
        raise ValueError("A paired series has no variation")
    pearson = pearsonr(x, y)
    spearman = spearmanr(x, y)
    slope = linregress(x, y)
    x_trend = linregress(years, x)
    y_trend = linregress(years, y)
    x_detrended = x - (x_trend.intercept + x_trend.slope * years)
    y_detrended = y - (y_trend.intercept + y_trend.slope * years)
    detrended = pearsonr(x_detrended, y_detrended)
    interval = pearson.confidence_interval(confidence_level=0.95)
    return {
        "n": len(paired), "first_year": int(paired.index.min()),
        "last_year": int(paired.index.max()),
        "pearson_r": pearson.statistic, "pearson_p": pearson.pvalue,
        "pearson_ci_low": interval.low, "pearson_ci_high": interval.high,
        "slope_mm_per_c": slope.slope,
        "spearman_rho": spearman.statistic, "spearman_p": spearman.pvalue,
        "detrended_r": detrended.statistic,
        "detrended_p": detrended.pvalue,
    }


def test_boxes(dataset, weekly_nino, land_mask=None):
    """Return primary box tests, monthly follow-ups, and paired values."""
    monthly_mm = monthly_era5_precip_mm(dataset)
    winter = winter_nino34(weekly_nino)
    rows = []
    pairs = {}
    for name, bounds in (
        ("southern England box", SOUTH_ENGLAND_BOX),
        ("England–Ukraine corridor box (exploratory)", EUROPE_CORRIDOR_BOX),
    ):
        region_monthly = box_mean(monthly_mm, bounds, land_mask)
        for label, months in (("MAM", None), ("March", 3),
                              ("April", 4), ("May", 5)):
            if months is None:
                rain = spring_precip_mm(region_monthly)
            else:
                rain = region_monthly.where(
                    region_monthly.time.dt.month == months, drop=True,
                )
                rain = rain.assign_coords(
                    year=("time", rain.time.dt.year.values),
                ).swap_dims({"time": "year"})
            paired = paired_years(winter, rain)
            pairs[(name, label)] = paired
            rows.append({"region": name, "period": label, **relationship(paired)})
    return pd.DataFrame(rows), pairs

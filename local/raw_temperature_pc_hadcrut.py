"""Compare PC1 of annual raw England temperatures with annual HadCRUT."""

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr


def annual_temperature_grids(temperatures, times):
    """Return complete calendar-year grids from monthly mean temperatures.

    Duplicate timestamps within a month are averaged. Annual means weight
    each of the twelve monthly means by its number of days.
    """
    data = np.ma.asarray(temperatures, dtype=float).filled(np.nan)
    dates = pd.to_datetime(np.asarray(times))
    if data.ndim != 3 or data.shape[0] != len(dates):
        raise ValueError("temperatures must have shape (time, lat, lon)")
    if dates.hasnans:
        raise ValueError("times contains missing dates")

    period_for_row = dates.to_period("M")
    months = period_for_row.unique().sort_values()
    monthly_grids = []
    for month in months:
        subset = data[np.asarray(period_for_row == month)]
        finite = np.isfinite(subset)
        count = finite.sum(axis=0)
        monthly_grids.append(np.divide(
            np.where(finite, subset, 0.0).sum(axis=0), count,
            out=np.full(data.shape[1:], np.nan), where=count > 0,
        ))
    monthly_grids = np.stack(monthly_grids)

    annual_grids = []
    years = []
    month_years = np.array([month.year for month in months])
    for year in np.unique(month_years):
        positions = np.flatnonzero(month_years == year)
        if len(positions) != 12:
            continue
        year_months = months[positions]
        if {month.month for month in year_months} != set(range(1, 13)):
            continue
        grids = monthly_grids[positions]
        days = np.array([month.days_in_month for month in year_months])
        complete_cell = np.isfinite(grids).all(axis=0)
        mean = (np.where(np.isfinite(grids), grids, 0.0)
                * days[:, None, None]).sum(axis=0) / days.sum()
        annual_grids.append(np.where(complete_cell, mean, np.nan))
        years.append(year)

    if len(years) < 3:
        raise ValueError("At least three complete calendar years are required")
    return np.stack(annual_grids), np.array(years)


def first_raw_temperature_pc(temperatures, latitudes, times):
    """Return annual PC1, its variance share, and its retained grid cells.

    Each cell is centered across years but the seasonal cycle is not removed
    before annual aggregation. PC1 is signed so warmer regional years are
    positive, then standardized to unit variance.
    """
    annual, years = annual_temperature_grids(temperatures, times)
    latitudes = np.asarray(latitudes, dtype=float)
    if latitudes.shape != (annual.shape[1],):
        raise ValueError("latitudes must match the grid's latitude dimension")

    area_weights = np.repeat(
        np.clip(np.cos(np.deg2rad(latitudes)), 0, None), annual.shape[2]
    )
    flat = annual.reshape(len(years), -1)
    cells = np.isfinite(flat).all(axis=0) & (area_weights > 1e-12)
    if cells.sum() < 2:
        raise ValueError("Fewer than two grid cells have complete annual data")

    centered = flat[:, cells] - flat[:, cells].mean(axis=0)
    weighted = centered * np.sqrt(area_weights[cells])
    u, singular_values, _ = np.linalg.svd(weighted, full_matrices=False)
    if singular_values[0] == 0:
        raise ValueError("Temperature has no variation between years")
    pc1 = u[:, 0] * singular_values[0]
    regional_mean = np.average(flat[:, cells], weights=area_weights[cells],
                               axis=1)
    if np.corrcoef(pc1, regional_mean)[0, 1] < 0:
        pc1 = -pc1

    variance_share = singular_values[0] ** 2 / np.sum(singular_values ** 2)
    pc1 = (pc1 - pc1.mean()) / pc1.std()
    valid_cells = cells.reshape(annual.shape[1:])
    return pd.Series(pc1, index=years, name="England PC1"), variance_share, valid_cells


def correlate_pc1_with_hadcrut(pc1, hadcrut_dataset):
    """Pair annual PC1 and HadCRUT tas_mean by year and calculate Pearson r."""
    time_var = hadcrut_dataset.variables["time"]
    dates = nc.num2date(
        time_var[:], units=time_var.units,
        calendar=getattr(time_var, "calendar", "standard"),
    )
    hadcrut_years = np.array([date.year for date in dates])
    hadcrut_values = np.ma.asarray(
        hadcrut_dataset.variables["tas_mean"][:], dtype=float
    ).filled(np.nan)
    if hadcrut_values.ndim != 1 or len(hadcrut_values) != len(hadcrut_years):
        raise ValueError("HadCRUT tas_mean must have one value per time")
    if len(np.unique(hadcrut_years)) != len(hadcrut_years):
        raise ValueError("HadCRUT has duplicate years")

    paired = pd.concat([
        pc1,
        pd.Series(hadcrut_values, index=hadcrut_years, name="HadCRUT"),
    ], axis=1, join="inner").dropna().sort_index()
    if len(paired) < 3:
        raise ValueError("Fewer than three matched years")
    test = pearsonr(paired["England PC1"], paired["HadCRUT"])
    return paired, test


def plot_pc1_hadcrut(paired, test, variance_share):
    """Plot paired annual series and the PC1–HadCRUT scatter relationship."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    global_standardized = (
        paired["HadCRUT"] - paired["HadCRUT"].mean()
    ) / paired["HadCRUT"].std(ddof=0)
    axes[0].plot(paired.index, paired["England PC1"], label="England PC1")
    axes[0].plot(paired.index, global_standardized,
                 label="HadCRUT (standardized)")
    axes[0].set(title=f"Annual series; PC1 explains {variance_share:.1%} of variance",
                xlabel="Year", ylabel="Standardized value")
    axes[0].legend()

    x = paired["HadCRUT"].to_numpy()
    y = paired["England PC1"].to_numpy()
    axes[1].scatter(x, y, alpha=0.75)
    fit = linregress(x, y)
    x_line = np.array([x.min(), x.max()])
    axes[1].plot(x_line, fit.intercept + fit.slope * x_line,
                 color="tab:red")
    axes[1].set(title=f"Pearson r = {test.statistic:.3f}, p = {test.pvalue:.3g}",
                xlabel="HadCRUT annual anomaly (°C)",
                ylabel="England annual PC1 (standardized)")
    axes[1].grid(alpha=0.2)
    plt.show()
    return fig, axes

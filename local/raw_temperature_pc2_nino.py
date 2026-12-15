"""Compare annual raw-temperature principal components with Niño 3.4."""

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr

from raw_temperature_pc_hadcrut import annual_temperature_grids


def raw_temperature_pc(temperatures, latitudes, times, component=2):
    """Return a standardized annual PC and its share of spatial variance.

    Use the same annual raw-temperature fields and sqrt(cos(latitude))
    weighting as the existing PC1 calculation. Orient the PC so the grid cell
    with the largest absolute loading has a positive loading.
    """
    if not isinstance(component, (int, np.integer)) or component < 1:
        raise ValueError("component must be a positive integer")
    annual_grids, years = annual_temperature_grids(temperatures, times)
    latitudes = np.asarray(latitudes, dtype=float)
    if latitudes.shape != (annual_grids.shape[1],):
        raise ValueError("latitudes must match the temperature grid")

    area_weights = np.repeat(
        np.clip(np.cos(np.deg2rad(latitudes)), 0, None),
        annual_grids.shape[2],
    )
    flat = annual_grids.reshape(len(years), -1)
    cells = np.isfinite(flat).all(axis=0) & (area_weights > 1e-12)
    if cells.sum() < component:
        raise ValueError("Too few complete grid cells for this component")

    centered = flat[:, cells] - flat[:, cells].mean(axis=0)
    weights = np.sqrt(area_weights[cells])
    u, singular_values, vt = np.linalg.svd(
        centered * weights, full_matrices=False
    )
    position = component - 1
    if len(singular_values) <= position or singular_values[position] == 0:
        raise ValueError(f"Temperature field has no nonzero PC{component}")

    pc = u[:, position] * singular_values[position]
    pattern = vt[position] / weights
    if pattern[np.argmax(np.abs(pattern))] < 0:
        pc = -pc
    pc = (pc - pc.mean()) / pc.std()
    variance_share = singular_values[position] ** 2 / np.sum(singular_values ** 2)
    return pd.Series(pc, index=years, name=f"England PC{component}"), variance_share


def second_raw_temperature_pc(temperatures, latitudes, times):
    """Backward-compatible wrapper for annual PC2."""
    return raw_temperature_pc(temperatures, latitudes, times, component=2)


def weekly_nino34(nino_dataset):
    """Read the dated weekly Niño 3.4 anomalies used by the PC notebooks."""
    time_var = nino_dataset.variables["TIME"]
    decoded = nc.num2date(
        time_var[:], units=time_var.units,
        calendar=getattr(time_var, "calendar", "standard"),
    )
    dates = pd.DatetimeIndex([
        pd.Timestamp(date.year, date.month, date.day) for date in decoded
    ])
    values = np.ma.asarray(
        nino_dataset.variables["NINO34"][:], dtype=float
    ).filled(np.nan)
    if values.ndim != 1 or len(values) != len(dates):
        raise ValueError("NINO34 must have one value per weekly date")

    weekly = pd.Series(values, index=dates, name="Niño 3.4").sort_index()
    if weekly.index.has_duplicates:
        raise ValueError("Niño 3.4 has duplicate weekly dates")
    return weekly


def annual_nino34(nino_dataset):
    """Average weekly Niño 3.4 anomalies into complete calendar years."""
    weekly = weekly_nino34(nino_dataset)
    annual = weekly.resample("YS").agg(["mean", "count"])
    # A complete weekly year contains 52 or 53 observations. This removes
    # the partial first and last years of the index.
    annual = annual[annual["count"] >= 52]
    return pd.Series(
        annual["mean"].to_numpy(),
        index=annual.index.year,
        name="Niño 3.4",
    )


def correlate_pc_with_nino(pc, annual_nino):
    """Align an annual PC and Niño 3.4 by year and calculate Pearson r."""
    if pc.name is None:
        raise ValueError("The PC series must have a name")
    paired = pd.concat([pc, annual_nino], axis=1, join="inner")
    paired = paired.dropna().sort_index()
    if len(paired) < 3:
        raise ValueError("Fewer than three matched complete years")
    test = pearsonr(paired[pc.name], paired["Niño 3.4"])
    return paired, test


def correlate_pc2_with_nino(pc2, annual_nino):
    """Backward-compatible wrapper for annual PC2 correlation."""
    return correlate_pc_with_nino(pc2, annual_nino)


def plot_pc_nino(paired, test, variance_share, component=2):
    """Plot matched annual series and their Pearson scatter relationship."""
    pc_name = f"England PC{component}"
    if pc_name not in paired:
        raise ValueError(f"Expected a {pc_name} column")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    nino_standardized = (
        paired["Niño 3.4"] - paired["Niño 3.4"].mean()
    ) / paired["Niño 3.4"].std(ddof=0)
    axes[0].plot(paired.index, paired[pc_name], label=pc_name)
    axes[0].plot(paired.index, nino_standardized,
                 label="Niño 3.4 (standardized)")
    axes[0].set(
        title=f"Annual series; PC{component} explains {variance_share:.2%} of variance",
        xlabel="Year", ylabel="Standardized value",
    )
    axes[0].legend()

    x = paired["Niño 3.4"].to_numpy()
    y = paired[pc_name].to_numpy()
    axes[1].scatter(x, y, alpha=0.75)
    fit = linregress(x, y)
    x_line = np.array([x.min(), x.max()])
    axes[1].plot(x_line, fit.intercept + fit.slope * x_line,
                 color="tab:red")
    axes[1].set(
        title=f"Pearson r = {test.statistic:.3f}, p = {test.pvalue:.3g}",
        xlabel="Annual Niño 3.4 anomaly (°C)",
        ylabel=f"England annual PC{component} (standardized)",
    )
    axes[1].grid(alpha=0.2)
    plt.show()
    return fig, axes


def plot_pc2_nino(paired, test, variance_share):
    """Backward-compatible wrapper for annual PC2 plot."""
    return plot_pc_nino(paired, test, variance_share, component=2)

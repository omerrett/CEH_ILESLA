"""Relate southeast England summer temperature to convective precipitation."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr


def _complete_jja(monthly, numerator, denominator=None):
    """Day-weight complete June–August months into one value per year."""
    frame = pd.DataFrame({"numerator": numerator}, index=monthly)
    if denominator is not None:
        frame["denominator"] = denominator
    frame = frame[frame.index.month.isin([6, 7, 8])].dropna()
    frame["days"] = frame.index.days_in_month
    frame["weighted_numerator"] = frame["numerator"] * frame["days"]
    if denominator is not None:
        frame["weighted_denominator"] = frame["denominator"] * frame["days"]
    grouped = frame.groupby(frame.index.year).sum()
    counts = frame.groupby(frame.index.year).size()
    grouped = grouped[counts == 3]
    if denominator is None:
        return grouped["weighted_numerator"] / grouped["days"]
    return grouped["weighted_numerator"] / grouped["weighted_denominator"]


def summer_temperature_anomalies(temperatures, latitudes, times,
                                 baseline=(1961, 1990)):
    """Return complete JJA regional temperature anomalies in °C."""
    data = np.ma.asarray(temperatures, dtype=float).filled(np.nan)
    latitudes = np.asarray(latitudes, dtype=float)
    dates = pd.to_datetime(np.asarray(times))
    if data.ndim != 3 or data.shape[:2] != (len(dates), len(latitudes)):
        raise ValueError("Expected temperatures with shape (time, lat, lon)")

    weights = np.cos(np.deg2rad(latitudes))[None, :, None]
    valid = np.isfinite(data)
    weighted = (np.where(valid, data, 0.0) * weights).sum(axis=(1, 2))
    available_area = (valid * weights).sum(axis=(1, 2))
    regional_c = np.divide(
        weighted, available_area,
        out=np.full(len(dates), np.nan), where=available_area > 0,
    ) - 273.15
    monthly = pd.Series(regional_c, index=dates).resample("MS").mean()
    jja = _complete_jja(monthly.index, monthly.to_numpy())
    reference = jja.loc[baseline[0]:baseline[1]]
    if len(reference) != baseline[1] - baseline[0] + 1:
        raise ValueError("Temperature baseline lacks one or more JJA years")
    return (jja - reference.mean()).rename("temperature_anomaly_c")


def summer_convective_fraction(cp_fraction, total_precip, latitudes, times):
    """Return complete JJA regional convective fraction for each year.

    The regional fraction is precipitation-weighted, equivalent to the ratio
    of area- and time-weighted convective and total precipitation.
    """
    fraction = np.ma.asarray(cp_fraction, dtype=float).filled(np.nan)
    total = np.ma.asarray(total_precip, dtype=float).filled(np.nan)
    latitudes = np.asarray(latitudes, dtype=float)
    dates = pd.to_datetime(np.asarray(times))
    if (fraction.ndim != 3 or fraction.shape != total.shape or
            fraction.shape[:2] != (len(dates), len(latitudes))):
        raise ValueError("Expected matching (time, lat, lon) precipitation arrays")

    weights = np.cos(np.deg2rad(latitudes))[None, :, None]
    valid = np.isfinite(fraction) & np.isfinite(total) & (total > 0)
    convective = (
        np.where(valid, fraction * total, 0.0) * weights
    ).sum(axis=(1, 2))
    all_precip = (
        np.where(valid, total, 0.0) * weights
    ).sum(axis=(1, 2))
    convective = np.where(all_precip > 0, convective, np.nan)
    all_precip = np.where(all_precip > 0, all_precip, np.nan)

    # The source monthly precipitation fields are mean daily amounts.
    # Average duplicate timestamps within a month, then multiply by days.
    monthly = pd.DataFrame(
        {"convective": convective, "total": all_precip}, index=dates
    ).resample("MS").mean()
    jja = _complete_jja(
        monthly.index, monthly["convective"], monthly["total"]
    )
    return jja.rename("convective_fraction")


def summer_fraction_correlation(temperature_anomalies, convective_fractions):
    """Align JJA years and compare raw and separately detrended series."""
    raw = pd.concat(
        [temperature_anomalies, convective_fractions], axis=1, join="inner"
    ).dropna().sort_index()
    if len(raw) < 3:
        raise ValueError("Need at least three paired JJA years")

    years = raw.index.to_numpy(dtype=float)
    centered_years = years - years.mean()
    detrended = raw.copy()
    for column in raw.columns:
        fit = linregress(centered_years, raw[column].to_numpy())
        detrended[column] = raw[column] - (
            fit.intercept + fit.slope * centered_years
        )

    results = {}
    for label, values in (("Raw", raw), ("Detrended", detrended)):
        x = values["temperature_anomaly_c"]
        y = values["convective_fraction"]
        correlation = pearsonr(x, y)
        fit = linregress(x, y)
        results[label] = {
            "r": float(correlation.statistic),
            "p": float(correlation.pvalue),
            "slope_percentage_points_per_C": 100 * fit.slope,
            "n_years": len(values),
        }
    return raw, detrended, pd.DataFrame.from_dict(results, orient="index")


def plot_summer_fraction_correlation(raw, detrended, results):
    """Plot convective fraction against JJA temperature, before/after detrending."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, (label, values) in zip(
        axes, (("Raw", raw), ("Detrended", detrended))
    ):
        x = values["temperature_anomaly_c"].to_numpy()
        y = 100 * values["convective_fraction"].to_numpy()
        ax.scatter(x, y, alpha=0.75)
        fit = linregress(x, y)
        x_line = np.array([x.min(), x.max()])
        ax.plot(x_line, fit.intercept + fit.slope * x_line, color="tab:red")
        ax.set(
            title=f"{label}: r = {results.loc[label, 'r']:.3f}, "
                  f"p = {results.loc[label, 'p']:.3g}",
            xlabel="JJA temperature anomaly (°C)" if label == "Raw"
                   else "Detrended JJA temperature anomaly (°C)",
            ylabel="Convective share (%)" if label == "Raw"
                   else "Detrended convective share (percentage points)",
        )
        ax.grid(alpha=0.2)
    plt.show()
    return fig, axes

"""Compare annual England temperature with annual HadCRUT anomalies."""

import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def annual_anomaly_correlations(england_celsius, hadcrut_dataset,
                                baseline=(1961, 1990)):
    """Align annual series and correlate raw and detrended anomalies.

    ``england_celsius`` is a Series of complete annual means indexed by year.
    HadCRUT ``tas_mean`` is already an anomaly; its K differences equal °C.
    """
    time_var = hadcrut_dataset.variables["time"]
    decoded = nc.num2date(
        time_var[:],
        units=time_var.units,
        calendar=getattr(time_var, "calendar", "standard"),
    )
    global_years = np.array([date.year for date in decoded])
    global_anomaly = np.ma.asarray(
        hadcrut_dataset.variables["tas_mean"][:], dtype=float
    ).filled(np.nan)

    if global_anomaly.ndim != 1 or len(global_anomaly) != len(global_years):
        raise ValueError("HadCRUT tas_mean must have one value per time")
    if len(np.unique(global_years)) != len(global_years):
        raise ValueError("HadCRUT time has duplicate years")

    paired = pd.concat(
        [
            england_celsius.rename("England"),
            pd.Series(global_anomaly, index=global_years, name="HadCRUT"),
        ],
        axis=1,
        join="inner",
    ).dropna().sort_index()

    reference = paired.loc[baseline[0]:baseline[1]]
    if len(reference) != baseline[1] - baseline[0] + 1:
        raise ValueError("Both series need every year in the chosen baseline")

    # Subtracting each series' baseline mean does not affect Pearson r.
    raw = paired - reference.mean()

    # Fit each trend over exactly the same paired years, then correlate residuals.
    years = raw.index.to_numpy(dtype=float)
    centered_years = years - years.mean()
    detrended = raw.copy()
    for column in raw.columns:
        slope, intercept = np.polyfit(
            centered_years, raw[column].to_numpy(), 1
        )
        detrended[column] = raw[column] - (
            slope * centered_years + intercept
        )

    results = {}
    for label, values in (("Raw", raw), ("Detrended", detrended)):
        test = pearsonr(values["England"], values["HadCRUT"])
        results[label] = {
            "r": float(test.statistic),
            "p": float(test.pvalue),
            "n_years": len(values),
        }
    return raw, detrended, pd.DataFrame.from_dict(results, orient="index")


def plot_annual_anomaly_correlations(raw, detrended, results):
    """Plot paired annual series and scatterplots for both comparisons."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for row, (label, values) in enumerate(
        (("Raw", raw), ("Detrended", detrended))
    ):
        axes[row, 0].plot(values.index, values["England"], label="England")
        axes[row, 0].plot(values.index, values["HadCRUT"],
                          label="HadCRUT global")
        axes[row, 0].set(
            title=f"{label} annual anomalies",
            xlabel="Year",
            ylabel="Temperature anomaly (°C)",
        )
        axes[row, 0].legend()

        axes[row, 1].scatter(values["HadCRUT"], values["England"], alpha=0.75)
        axes[row, 1].set(
            title=f"{label}: r = {results.loc[label, 'r']:.3f}, "
                  f"p = {results.loc[label, 'p']:.3g}",
            xlabel="HadCRUT global anomaly (°C)",
            ylabel="England anomaly (°C)",
        )
        axes[row, 1].grid(alpha=0.2)
    plt.show()
    return fig, axes

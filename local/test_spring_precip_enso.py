"""Focused checks for seasonal alignment and ERA5 precipitation totals."""

import unittest

import numpy as np
import pandas as pd
import xarray as xr

from spring_precip_enso import (monthly_era5_precip_mm, spring_precip_mm,
                                winter_nino34)


class SeasonalInputTests(unittest.TestCase):
    def test_djf_is_labelled_by_following_spring_year(self):
        dates = pd.date_range("2000-12-01", "2001-02-28", freq="7D")
        weekly = pd.Series(1.5, index=dates)
        result = winter_nino34(weekly)
        self.assertEqual(result.index.tolist(), [2001])
        self.assertAlmostEqual(result.loc[2001], 1.5)

    def test_incomplete_djf_is_excluded(self):
        dates = pd.date_range("2000-12-01", "2001-02-28", freq="7D")
        weekly = pd.Series(1.5, index=dates[dates.month != 1])
        self.assertTrue(winter_nino34(weekly).empty)

    def test_monthly_mean_daily_precip_becomes_calendar_month_total(self):
        times = pd.date_range("2000-02-01", "2000-05-01", freq="MS")
        dataset = xr.Dataset({"tp": (
            ("valid_time", "latitude", "longitude"),
            np.full((4, 1, 1), 0.001), {"units": "m"},
        )}, coords={"valid_time": times, "latitude": [51.0],
                   "longitude": [0.0]})
        monthly = monthly_era5_precip_mm(dataset)
        self.assertAlmostEqual(float(monthly.sel(time="2000-02-01").item()), 29.0)
        spring = spring_precip_mm(monthly)
        self.assertAlmostEqual(float(spring.sel(year=2000).item()), 92.0)

    def test_missing_spring_month_is_not_a_complete_season(self):
        times = pd.to_datetime(["2001-03-01", "2001-05-01"])
        dataset = xr.Dataset({"tp": (
            ("valid_time", "latitude", "longitude"),
            np.full((2, 1, 1), 0.001), {"units": "m"},
        )}, coords={"valid_time": times, "latitude": [51.0],
                   "longitude": [0.0]})
        spring = spring_precip_mm(monthly_era5_precip_mm(dataset))
        self.assertTrue(np.isnan(spring.sel(year=2001).item()))

    def test_non_monthly_accumulation_product_is_rejected(self):
        dataset = xr.Dataset({"tp": (
            ("valid_time", "latitude", "longitude"),
            np.ones((1, 1, 1)), {"units": "m", "GRIB_stepType": "accum"},
        )}, coords={"valid_time": pd.to_datetime(["2001-03-01"]),
                   "latitude": [51.0], "longitude": [0.0]})
        with self.assertRaisesRegex(ValueError, "monthly mean daily"):
            monthly_era5_precip_mm(dataset)


if __name__ == "__main__":
    unittest.main()

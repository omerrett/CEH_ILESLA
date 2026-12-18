import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1" 

import time, gc
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import xarray as xr
from xmhw.xmhw import threshold, detect

import dask
dask.config.set(scheduler="synchronous")


import numpy as np, pandas as pd

TABLES = Path("events_table"); TABLES.mkdir(exist_ok=True)
KEEP = ["time_start", "time_end", "time_peak", "duration",
        "intensity_max", "intensity_mean", "intensity_cumulative", "category"]

def mhw_to_table(ds):
    parts = []
    for j in range(ds.sizes["lat"]):
        sub = ds[KEEP].isel(lat=j).load()
        ie, il = np.nonzero(sub["time_start"].notnull().values)
        parts.append(pd.DataFrame({
            "lat": float(ds["lat"].values[j]),
            "lon": ds["lon"].values[il],
            **{k: sub[k].values[ie, il] for k in KEEP},
        }))
    return pd.concat(parts, ignore_index=True)

sst_detrend_file = "oisst_pacific/sst_detrended.nc"
OUT = Path("mhw_bands"); OUT.mkdir(exist_ok=True)
LAT, LON = (-20, 20), (180, 280)
COARSEN, BAND_ROWS, N_WORKERS = 2, 8, 4

def open_sst():
    ds = xr.open_dataset(sst_detrend_file, chunks={"time": -1, "lat": 16, "lon": 50})
    sst = ds["sst"].sel(lat=slice(*LAT), lon=slice(*LON))
    if COARSEN > 1:
        sst = sst.coarsen(lat=COARSEN, lon=COARSEN, boundary="trim").mean()
    return sst

SMOKE = False

def do_band(i0):
    tbl = TABLES / f"band_{i0:04d}.csv.gz"
    if tbl.exists():
        return i0, 0, "skipped"
    clim_f = OUT / f"clim_{i0:04d}.nc"
    t0 = time.time()
    band = open_sst().isel(lat=slice(i0, i0 + BAND_ROWS)).load()
    if clim_f.exists():
        clim = xr.open_dataset(clim_f).load()
    else:
        clim = threshold(band, climatologyPeriod=[1982, 2011], pctile=90,
                         windowHalfWidth=5, smoothPercentile=True,
                         smoothPercentileWidth=31).compute()
        clim.to_netcdf(clim_f)
    mhw = detect(band, clim["thresh"], clim["seas"],
                 minDuration=5, joinGaps=True, maxGap=2).compute()
    table = mhw_to_table(mhw)
    tmp = tbl.with_name(tbl.name + ".tmp")
    table.to_csv(tmp, index=False, compression="gzip"); tmp.replace(tbl)
    del band, clim, mhw, table; gc.collect()
    return i0, round(time.time() - t0), "done"

if __name__ == "__main__":
    nlat = open_sst().sizes["lat"]
    starts = list(range(0, nlat, BAND_ROWS))
    print(f"{len(starts)} bands, {N_WORKERS} workers", flush=True)
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = [ex.submit(do_band, i) for i in starts]
        for f in as_completed(futures):
            print(f.result(), flush=True)
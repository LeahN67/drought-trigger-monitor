"""Offline test of audit/trigger_audit.py on a small synthetic cube and synthetic county squares."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "audit"))
import trigger_audit as ta  # noqa: E402


def make_inputs(tmp):
    """23 county squares side by side; NDVI follows rainfall, with a greening trend and one fake drought."""
    rng = np.random.default_rng(0)
    lons = np.arange(34.025, 34.025 + 0.05 * 46, 0.05)          # two cells per county
    lats = np.array([1.025, 1.075])
    times = pd.date_range("2000-02-01", "2025-12-01", freq="MS")
    nt = len(times)
    month = times.month.values
    season = 1 + 0.8 * np.sin(2 * np.pi * (month - 3) / 12)
    rain = np.clip(60 * season[:, None, None] * rng.gamma(4, 0.25, (nt, 2, 46)), 0, None)
    drought = (times >= "2016-06-01") & (times <= "2017-03-01")
    rain[drought] *= 0.2
    trend = 0.004 * (times.year.values - 2000)[:, None, None]       # greening: normal drifts upward
    lagged = np.concatenate([rain[:1], rain[:-1]])
    ndvi = 0.25 + 0.0015 * lagged + trend + rng.normal(0, 0.01, rain.shape)
    quality = np.clip(rng.normal(0.8, 0.15, rain.shape), 0, 1)
    cube = xr.Dataset(
        {
            "ndvi": (("time", "latitude", "longitude"), ndvi),
            "ndvi_good_fraction": (("time", "latitude", "longitude"), quality),
            "precipitation": (("time", "latitude", "longitude"), rain),
            "asal_mask": (("latitude", "longitude"), np.ones((2, 46))),
        },
        coords={"time": times, "latitude": lats, "longitude": lons},
    )
    cube_path = tmp / "cube.nc"
    cube.to_netcdf(cube_path)
    feats = []
    for i, name in enumerate(ta.ASAL_COUNTIES):
        x0 = 34.0 + 0.1 * i
        ring = [[x0, 1.0], [x0 + 0.1, 1.0], [x0 + 0.1, 1.1], [x0, 1.1], [x0, 1.0]]
        feats.append({"type": "Feature", "properties": {"shapeName": name},
                      "geometry": {"type": "Polygon", "coordinates": [ring]}})
    geo = tmp / "counties.geojson"
    geo.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return cube_path, geo


def test_trigger_audit_runs(tmp_path):
    cube, geo = make_inputs(tmp_path)
    out = tmp_path / "audit"
    r = subprocess.run([sys.executable, str(REPO / "audit" / "trigger_audit.py"), "--cube", str(cube),
                        "--counties", str(geo), "--out", str(out)],
                       cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for f in ("county_month_flags.csv", "county_summary.csv", "summary.txt", "fig_trigger_audit.png"):
        assert (out / f).exists()
    per = pd.read_csv(out / "county_summary.csv")
    assert len(per) == 23
    assert (per["alert_months"] > 0).all()                       # the fake 2016-17 drought is detected
    assert (per["robust"] + per["fragile"] == per["alert_months"]).all()
    flags = pd.read_csv(out / "county_month_flags.csv")
    assert flags["time"].min() == "2014-01" and flags["time"].max() == "2025-12"
    # With a greening trend, the fixed 2001-2013 baseline is too low for later years, so the full and
    # rolling baselines must flag months the fixed baseline does not (possible misses)
    assert per["missed_by_fixed"].sum() > 0


def test_vci_bounds():
    ndvi = np.array([0.2, 0.4, 0.3, 0.5, 0.1, 0.35])
    years = np.array([2001, 2002, 2003, 2004, 2005, 2006])
    months = np.ones(6, int)
    v = ta.vci(ndvi, years, months, lambda y: np.ones(6, bool))
    assert np.nanmin(v) == 0 and np.nanmax(v) == 100

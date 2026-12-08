"""
Trigger audit. Recompute Kenya's county drought alerts from the vegetation condition index (VCI) and
test each alert month for three weaknesses: baseline dependence, poor data quality and a mismatch
between vegetation and rainfall.

    python audit/trigger_audit.py --cube path/to/cube.nc
    python audit/trigger_audit.py --cube path/to/cube.nc --start 2014-01 --end 2025-12

Inputs
  the ASAL causal data cube (NetCDF): ndvi, ndvi_good_fraction, precipitation and asal_mask on a
  monthly 0.05 degree grid. Build it with https://github.com/LeahN67/asal-causality-dataset or
  download it from Zenodo (https://doi.org/10.5281/zenodo.23481003). Without --cube, the script
  looks in data/ for asal_causal_cube.nc or greenscope_final_causal_cube.nc.
  Kenya county polygons (ADM1 GeoJSON). Without --counties, the script downloads them once from
  geoBoundaries (GADM 4.1 as fallback) to data/kenya_adm1.geojson.

What it computes, for each of the 23 ASAL counties and each month
  1. County NDVI: mean of the cube's 0.05 degree cells whose centres lie inside the county.
  2. VCI = 100 x (NDVI - min) / (max - min), where min and max are taken for the same calendar month
     over a baseline period. VCI3M is the mean of the current and two previous months of VCI.
  3. An alert month is a month with VCI3M below 35, the moderate drought threshold in NDMA's
     early warning bulletins.
  VCI is computed under three baselines:
     fixed    2001-2013, the record available before the contingency fund opened in 2014
     full     2001-2025, the whole record, as a reprocessed product would use
     rolling  the 12 calendar years before the alert year, as an operational system updated yearly would use

Tests applied to every alert month under the fixed baseline
  baseline   the month is not an alert under at least one of the other two baselines
  quality    in at least one of the three months behind VCI3M, fewer than half of the county's valid
             MODIS pixels were good quality (county mean ndvi_good_fraction below --min-quality)
  rainfall   rainfall was not in deficit over either the three or the six months before the alert month:
             both standardised anomalies (by calendar month, over the fixed baseline) were above -0.5.
             Using six months as well as three avoids calling a dry-season alert unexplained when the
             rainy season before it failed.

The script also counts months that become alerts only under the full or rolling baseline: places where
the fixed baseline may have missed a drought.

Outputs in results/ (small enough to commit, so readers can see them without running anything)
  county_month_flags.csv   one row per county and month with every series, alert and test flag
  county_summary.csv       counts per county
  summary.txt              the headline numbers, in sentences
  fig_trigger_audit.png    alert months per county, split by how fragile the alert is

Scope. These are alerts recomputed from MODIS MOD13A3 (1 km, monthly) NDVI on the cube grid. They are
not NDMA's official bulletins, which use a 250 m VCI product together with other indicators. The audit
shows how sensitive a VCI trigger of this kind is to its baseline and inputs; it does not reproduce any
official alert.
"""
import proj_guard  # noqa: F401  (must come before any geospatial import)

import argparse
import json
import urllib.request
from difflib import get_close_matches

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from pathlib import Path

ASAL_COUNTIES = [
    "Turkana", "Marsabit", "Mandera", "Wajir", "Garissa", "Tana River",
    "Isiolo", "Samburu", "Baringo", "West Pokot", "Laikipia", "Narok",
    "Kajiado", "Makueni", "Kitui", "Tharaka-Nithi", "Meru", "Embu",
    "Nyeri", "Taita Taveta", "Kwale", "Kilifi", "Lamu",
]
NAME_COLUMNS = ["shapeName", "NAME_1", "ADM1_EN", "name", "NAME"]
REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
OUT = REPO / "results"
COUNTIES_FILE = DATA / "kenya_adm1.geojson"
CUBE_NAMES = ("asal_causal_cube.nc", "greenscope_final_causal_cube.nc")
GEOBOUNDARIES_API = "https://www.geoboundaries.org/api/current/gbOpen/KEN/ADM1/"
GADM_URL = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_KEN_1.json"

ALERT_THRESHOLD = 35.0
FIXED_BASELINE = (2001, 2013)
ROLLING_YEARS = 12
RAIN_DEFICIT_Z = -0.5


def find_cube():
    for name in CUBE_NAMES:
        if (DATA / name).exists():
            return DATA / name
    raise SystemExit("No cube found. Pass --cube path/to/cube.nc, or put the cube in data/ as "
                     "asal_causal_cube.nc. It is on Zenodo: https://doi.org/10.5281/zenodo.23481003")


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "drought-trigger-monitor"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def get_counties_file():
    """Download Kenya's county polygons once: geoBoundaries first, GADM 4.1 as fallback."""
    if COUNTIES_FILE.exists():
        return COUNTIES_FILE
    DATA.mkdir(parents=True, exist_ok=True)
    try:
        url = json.loads(fetch_json(GEOBOUNDARIES_API))["gjDownloadURL"]
        source = "geoBoundaries gbOpen KEN ADM1"
    except Exception as e:
        print(f"   geoBoundaries failed ({e}); using GADM 4.1")
        url, source = GADM_URL, "GADM 4.1 KEN level 1"
    print(f"   downloading county boundaries from {source}")
    raw = fetch_json(url)
    json.loads(raw)                                        # fails loudly if not valid GeoJSON
    COUNTIES_FILE.write_bytes(raw)
    return COUNTIES_FILE


# Spellings used by geoBoundaries, GADM and others for counties whose names vary
ALIASES = {
    "Tharaka Nithi": ["Tharaka", "Tharaka Nithi", "Tharaka-Nithi"],
    "Taita Taveta": ["Taita Taveta", "Taita"],
    "Tana River": ["Tana River", "Tana"],
    "West Pokot": ["West Pokot", "Pokot West"],
}


def norm(s):
    s = " ".join(str(s).replace("-", " ").replace("_", " ").split()).title()
    return s[:-7].strip() if s.endswith(" County") else s


def match_county(county, available):
    """The name in the boundary file that stands for this county, or None."""
    w = norm(county)
    candidates = [norm(a) for a in ALIASES.get(w, [])] + [w]
    for c in candidates:
        if c in available:
            return c
    for c in candidates:
        hit = get_close_matches(c, available, n=1, cutoff=0.8)
        if hit:
            return hit[0]
    first = w.split()[0]                                   # e.g. "Tharaka" for "Tharaka Nithi"
    starts = [a for a in available if a.split()[0] == first]
    return starts[0] if len(starts) == 1 else None


def load_counties(path):
    """The 23 ASAL counties as separate polygons, in EPSG:4326."""
    gdf = gpd.read_file(path)
    name_col = next((c for c in NAME_COLUMNS if c in gdf.columns), None)
    if name_col is None:
        raise SystemExit(f"No county name column in {path}; columns are {list(gdf.columns)}")
    gdf = gdf.to_crs("EPSG:4326")
    gdf["match_name"] = gdf[name_col].map(norm)
    available = gdf["match_name"].tolist()
    rows = []
    for county in ASAL_COUNTIES:
        hit = match_county(county, available)
        if hit is None:
            raise SystemExit(f"County '{county}' not found in {path}.\nNames in that file: "
                             + ", ".join(sorted(available)))
        if hit != norm(county):
            print(f"   matched {county} to '{hit}'")
        rows.append((county, gdf.loc[gdf["match_name"] == hit, "geometry"].union_all()))
    return rows


SKIPPED = []


def county_series(cube, counties):
    """County-mean monthly NDVI, NDVI good-quality share and precipitation (cos-latitude weighted)."""
    lon2d, lat2d = np.meshgrid(cube["longitude"].values, cube["latitude"].values)
    weights = np.cos(np.deg2rad(lat2d))
    in_asal = cube["asal_mask"].values == 1 if "asal_mask" in cube else np.ones_like(lat2d, bool)
    variables = [v for v in ("ndvi", "ndvi_good_fraction", "precipitation") if v in cube]
    times = pd.DatetimeIndex(cube["time"].values).to_period("M").to_timestamp()
    frames = []
    for name, geom in counties:
        cells = shapely.contains_xy(geom, lon2d, lat2d) & in_asal
        if not cells.any():
            print(f"   warning: the cube has no data inside {name} (outside its ASAL mask); county skipped")
            SKIPPED.append(name)
            continue
        df = pd.DataFrame({"county": name, "time": times})
        for v in variables:
            arr = cube[v].values[:, cells]                      # (time, cells)
            w = np.where(np.isfinite(arr), weights[cells], 0.0)
            total = w.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                df[v] = np.where(total > 0, np.nansum(arr * w, axis=1) / total, np.nan)
        df["n_cells"] = int(cells.sum())
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def vci(ndvi, years, months, ref_mask_fn):
    """VCI for one county. ref_mask_fn(year) returns a boolean mask of the reference years for that year."""
    out = np.full(len(ndvi), np.nan)
    for i in range(len(ndvi)):
        if not np.isfinite(ndvi[i]):
            continue
        ref = ref_mask_fn(years[i]) & (months == months[i]) & np.isfinite(ndvi)
        if ref.sum() < 5:                      # too few years to define min and max
            continue
        lo, hi = ndvi[ref].min(), ndvi[ref].max()
        if hi > lo:
            out[i] = 100.0 * (ndvi[i] - lo) / (hi - lo)
    return out


def add_indices(df, last_year):
    """Add VCI3M under the three baselines, rainfall anomaly and quality flags to each county's rows."""
    pieces = []
    for county, g in df.groupby("county", sort=False):
        g = g.sort_values("time").reset_index(drop=True)
        years, months = g["time"].dt.year.values, g["time"].dt.month.values
        nd = g["ndvi"].values
        y_all = years
        baselines = {
            "fixed": lambda y: (y_all >= FIXED_BASELINE[0]) & (y_all <= FIXED_BASELINE[1]),
            "full": lambda y: (y_all >= FIXED_BASELINE[0]) & (y_all <= last_year),
            "rolling": lambda y: (y_all >= y - ROLLING_YEARS) & (y_all <= y - 1),
        }
        for name, fn in baselines.items():
            v = pd.Series(vci(nd, years, months, fn))
            g[f"vci3m_{name}"] = v.rolling(3, min_periods=3).mean().values
            g[f"alert_{name}"] = g[f"vci3m_{name}"] < ALERT_THRESHOLD
        # Rainfall over the 3 and 6 months before each month, standardised by calendar month on the fixed baseline
        base = (years >= FIXED_BASELINE[0]) & (years <= FIXED_BASELINE[1])
        for k in (3, 6):
            z = pd.Series(np.nan, index=g.index)
            if "precipitation" in g:
                rain = g["precipitation"].shift(1).rolling(k, min_periods=k).sum()
                for m in range(1, 13):
                    sel = months == m
                    ref = rain[sel & base]
                    if ref.notna().sum() >= 5 and ref.std() > 0:
                        z[sel] = (rain[sel] - ref.mean()) / ref.std()
            g[f"rain{k}_z"] = z.values
        if "ndvi_good_fraction" in g:
            g["quality_min3"] = g["ndvi_good_fraction"].rolling(3, min_periods=1).min().values
        else:
            g["quality_min3"] = np.nan
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True)


def apply_tests(df, min_quality):
    a = df["alert_fixed"]
    df["test_baseline"] = a & ~(df["alert_full"] & df["alert_rolling"])
    df["test_quality"] = a & (df["quality_min3"] < min_quality)
    df["test_rainfall"] = a & (df["rain3_z"] > RAIN_DEFICIT_Z) & (df["rain6_z"] > RAIN_DEFICIT_Z)
    df["fragile"] = df["test_baseline"] | df["test_quality"] | df["test_rainfall"]
    df["robust"] = a & ~df["fragile"]
    df["missed_by_fixed"] = ~a & df["vci3m_fixed"].notna() & (df["alert_full"] | df["alert_rolling"])
    return df


def episodes(flags):
    """Number of runs of consecutive True values."""
    f = flags.astype(int).values
    return int(((f[1:] == 1) & (f[:-1] == 0)).sum() + (f[0] == 1)) if len(f) else 0


def summarise(df, start, end):
    w = df[(df["time"] >= start) & (df["time"] <= end)]
    per = []
    for county, g in w.groupby("county", sort=False):
        g = g.sort_values("time")
        per.append({
            "county": county,
            "months": int(g["vci3m_fixed"].notna().sum()),
            "alert_months": int(g["alert_fixed"].sum()),
            "alert_episodes": episodes(g["alert_fixed"]),
            "baseline_dependent": int(g["test_baseline"].sum()),
            "low_quality": int(g["test_quality"].sum()),
            "no_rain_deficit": int(g["test_rainfall"].sum()),
            "fragile": int(g["fragile"].sum()),
            "robust": int(g["robust"].sum()),
            "missed_by_fixed": int(g["missed_by_fixed"].sum()),
        })
    return w, pd.DataFrame(per)


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "n/a"


def write_summary(per, start, end, min_quality, path):
    t = per.sum(numeric_only=True)
    n_alert = int(t["alert_months"])
    most = per.sort_values("fragile", ascending=False).head(3)
    lines = [
        f"Trigger audit, {start:%B %Y} to {end:%B %Y}, {len(per)} ASAL counties",
        *([f"Not audited, because the cube has no data for them: {', '.join(SKIPPED)}."] if SKIPPED else []),
        "",
        f"Recomputed VCI3M alert months (VCI3M < {ALERT_THRESHOLD:.0f}, {FIXED_BASELINE[0]}-{FIXED_BASELINE[1]} "
        f"baseline): {n_alert} county-months in {int(t['alert_episodes'])} episodes.",
        f"Baseline-dependent: {int(t['baseline_dependent'])} of {n_alert} alert months ({pct(t['baseline_dependent'], n_alert)}) "
        "are not alerts under the full-record or the rolling 12-year baseline.",
        f"Low data quality: {int(t['low_quality'])} of {n_alert} ({pct(t['low_quality'], n_alert)}) rest on at least one "
        f"month in which fewer than {min_quality:.0%} of valid MODIS pixels were good quality.",
        f"No rainfall deficit: {int(t['no_rain_deficit'])} of {n_alert} ({pct(t['no_rain_deficit'], n_alert)}) followed no "
        f"rainfall deficit over either the previous three or six months (standardised anomalies above {RAIN_DEFICIT_Z}).",
        f"Fragile on at least one test: {int(t['fragile'])} of {n_alert} ({pct(t['fragile'], n_alert)}). "
        f"Robust on all three: {int(t['robust'])}.",
        f"Possible misses: {int(t['missed_by_fixed'])} county-months are alerts under the full or rolling baseline "
        "but not under the fixed one.",
        "",
        "Counties with the most fragile alert months: "
        + ", ".join(f"{r.county} ({r.fragile} of {r.alert_months})" for r in most.itertuples()) + ".",
        "",
        "Scope: alerts recomputed from MODIS MOD13A3 1 km monthly NDVI on the cube grid. These are not NDMA's",
        "official bulletins, which use a 250 m VCI product together with other indicators.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def make_figure(per, path):
    p = per.sort_values("alert_months")
    fig, ax = plt.subplots(figsize=(8, 7))
    y = np.arange(len(p))
    ax.barh(y, p["robust"], color="#1f4e79", label="Robust on all three tests")
    ax.barh(y, p["fragile"], left=p["robust"], color="#e0a030", label="Fragile on at least one test")
    ax.scatter(p["missed_by_fixed"], y, marker="|", s=120, color="#0b0b0b", label="Possible misses (count)")
    ax.set_yticks(y, p["county"])
    ax.set_xlabel("County-months")
    ax.set_title("Recomputed VCI drought alerts and how fragile they are")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cube", help="the ASAL causal data cube (NetCDF); default: looks in data/")
    ap.add_argument("--counties", help="Kenya ADM1 GeoJSON with county names; default: downloaded once")
    ap.add_argument("--start", default="2014-01")
    ap.add_argument("--end", default="2025-12")
    ap.add_argument("--min-quality", type=float, default=0.5)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)

    print("Trigger audit")
    cube_path = Path(args.cube) if args.cube else find_cube()
    print(f"   cube: {cube_path}")
    cube = xr.open_dataset(cube_path)
    if "ndvi" not in cube:
        raise SystemExit("The cube has no ndvi variable")
    counties = load_counties(args.counties or get_counties_file())
    print(f"   {len(counties)} counties")
    df = county_series(cube, counties)
    last_year = int(df["time"].dt.year.max())
    df = apply_tests(add_indices(df, last_year), args.min_quality)
    window, per = summarise(df, start, end)
    window.to_csv(out / "county_month_flags.csv", index=False, date_format="%Y-%m")
    per.to_csv(out / "county_summary.csv", index=False)
    text = write_summary(per, start, end, args.min_quality, out / "summary.txt")
    make_figure(per, out / "fig_trigger_audit.png")
    print("\n" + text)
    print(f"Outputs in {out}")


if __name__ == "__main__":
    main()
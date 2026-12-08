# Drought Trigger Monitor

An open, public-interest tool for checking the satellite drought triggers that release emergency funds in Kenya's arid and semi-arid lands (ASALs).

Kenya's National Drought Management Authority (NDMA) moves contingency money to the 23 ASAL counties when drought phases, driven largely by a satellite vegetation condition index (VCI), cross a threshold. That index comes from NASA's MODIS sensors, which are being retired: Terra stopped observing on 1 December 2026 and Aqua is expected to follow around September 2027. The trigger has to move to a new sensor while a warming climate shifts what "normal" looks like.

This project asks two questions:

1. **How fragile have past alerts been?** The trigger audit (available now) recomputes county drought alerts since 2014 and tests each one.
2. **Can a trigger tell drought apart from a new sensor or a shifted normal?** The monitor (in development) will label every county and month as drought, a familiar climate shift, something unfamiliar, or not enough evidence, and will run through the MODIS to VIIRS handover.

All code, data and results are open under the Apache-2.0 licence.

## Trigger audit

For each of the 23 ASAL counties and each month, `audit/trigger_audit.py`:

1. averages MODIS NDVI over the county;
2. computes the three-month vegetation condition index (VCI3M) under three baselines:
   - **fixed:** 2001 to 2013, the record available before the contingency fund opened in 2014
   - **full:** the whole record, as a reprocessed product would use
   - **rolling:** the 12 years before each alert year, as a yearly-updated system would use
3. marks an alert month when VCI3M is below 35, the moderate drought threshold in NDMA's early warning bulletins.

Every alert month under the fixed baseline is then tested for three weaknesses:

| Test | An alert month fails when |
|---|---|
| Baseline | it is not an alert under the full or the rolling baseline |
| Data quality | fewer than half of the county's valid MODIS pixels were good quality in one of its three months |
| Rainfall | there was no rainfall deficit over either the three or the six months before it (both standardised anomalies above -0.5) |

The audit also counts possible misses: months that are alerts under the full or rolling baseline but not under the fixed one.

### Results

The latest results are in [`results/`](results/):

- `summary.txt`: headline numbers in plain sentences
- `fig_trigger_audit.png`: alert months per county, split into robust and fragile
- `county_summary.csv`: counts per county
- `county_month_flags.csv`: every county and month, with every series and flag

### Scope

These are alerts **recomputed** from MODIS MOD13A3 (1 km, monthly) NDVI on a 0.05 degree grid. They are not NDMA's official bulletins, which use a 250 m VCI product together with other indicators. The audit measures how sensitive a VCI trigger of this kind is to its baseline and inputs. It does not reproduce or judge any official alert.

## Running it

### 1. Get the data cube

The audit reads the **ASAL causal data cube**, a monthly 0.05 degree NetCDF of climate and vegetation variables for the 23 counties, 2000 to 2025. Either:

- download it from Zenodo: https://doi.org/10.5281/zenodo.23481003, or
- build it with the pipeline at https://github.com/LeahN67/asal-causality-dataset

Put it in a `data/` folder in this repository, or pass its path with `--cube`.

### 2. Install and test

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
pytest -q tests
```

The tests use a small synthetic cube and need no downloads.

### 3. Run the audit

```bash
python audit/trigger_audit.py --cube path/to/cube.nc
```

The first run downloads Kenya's county boundaries from geoBoundaries (GADM 4.1 as a fallback) into `data/`. Results go to `results/`. Options:

```bash
python audit/trigger_audit.py --cube path/to/cube.nc --start 2014-01 --end 2025-12 --min-quality 0.5
```

## Roadmap

| When | What |
|---|---|
| Now | Trigger audit of county alerts since 2014 |
| Jun to Aug 2027 | Published audit with open notebooks; monitor v0.1 on the MODIS archive |
| Sep to Nov 2027 | MODIS to VIIRS bridge on the 2012 to 2027 overlap, with uncertainty; feedback from NDMA and county drought coordinators |
| Dec 2027 to Feb 2028 | Monitor running monthly on VIIRS beside official bulletins; validation against documented drought events |
| Mar to May 2028 | Documentation, a transfer guide for other countries, and handover to a Kenyan institution |

## Related work

- **ASAL causal data cube** (input data): https://github.com/LeahN67/asal-causality-dataset; data https://doi.org/10.5281/zenodo.23481003; code https://doi.org/10.5281/zenodo.23479783
- The monitor builds on the author's PhD research at the University of Nairobi on causal anomaly detection for data-scarce African climate systems.

## Author

Leah Hannah Munjiru Njuguna, University of Nairobi. ORCID: https://orcid.org/0009-0005-6185-1786

## Licence

Apache-2.0. See [LICENSE](LICENSE).
# Chapter 5: Uncalibrated SHETRAN applied to the Cauca basin

Code for Chapter 5 of the thesis. The SHETRAN set-up tested on the UK
catchments in Chapter 4 was applied, without calibration, to the
hydrographic subzones of the Cauca (IDEAM Zona Hidrografica 26), forced
with ERA5-Land corrected against CHIRPS. 33 of the 36 subzones were
modelled (Upper Cauca 6 of 6, Middle Cauca 24 of 25, Lower Cauca 3 of 5).
These scripts read the SHETRAN output and produce the water balance, ENSO,
spatial and trend results, the plausibility assessment and the chapter
synthesis.

`cauca_io.py` and `uncertainty_bounds.py` are also imported by Chapter 6.
[`../RESULTS_MAP.md`](../RESULTS_MAP.md) lists every Chapter 5 table and
figure with the script and output file it comes from.

## Scripts

| Script | What it does | Thesis |
|---|---|---|
| `build_table_5_1_5_2.py` | Zone definitions, model configuration as run, per-subzone characteristics | Tables 5.1, 5.2 |
| `water_balance.py` | Annual and monthly water balance by subzone and zone; dry-season months | Table 5.3, Figs 5.1, 5.2, Appendix C |
| `enso_analysis.py` | Discharge anomalies for the four ENSO reference events | Fig 5.3 |
| `spatial_patterns.py` | Specific discharge ranking and its stability; channel flow and Q95 on the routed network | Table 5.4, Figs 5.4 to 5.6, Appendices D, E |
| `trend_analysis.py` | Mann-Kendall trends with Sen's slope, detection floor, drought years | Fig 5.7 |
| `precip_correction_audit.py` | Measures the CHIRPS-anchored precipitation correction actually applied | Table 5.2, Section 3.5 |
| `verify_soil_clustering.py` | Tests whether soil-type clustering was applied to any subzone | Appendix F |
| `gauge_inventory.py` | IDEAM discharge gauges in the Cauca with usable records | Section 5.3 |
| `mainstem_check.py` | Whether each gauge sits on the modelled main stem | Section 5.3 |
| `precip_station_inventory.py` | IDEAM stations whose category includes a rain gauge | Section 5.3 |
| `plausibility.py` | The four evidence lines of the plausibility assessment; forcing check | Section 5.3 |
| `build_chapter5_synthesis.py` | The chapter's findings with their uncertainty and citability; inputs passed to Chapter 6 | Section 5.6 |
| `uncertainty_bounds.py` | Zone uncertainty interval from Chapter 4's PBIAS spread (imported, not run) | Sections 5.2 to 5.6 |
| `cauca_io.py` | Shared loaders for SHETRAN output, grids and LibraryFile.xml (imported, not run) | |
| `plot_style.py` | Colours and figure styling (imported, not run) | |

## Environment

Python 3.13 and [uv](https://docs.astral.sh/uv/). `pyproject.toml` and
`uv.lock` are the environment the thesis results were produced with.

```bash
uv sync
```

Figures are exported with Bokeh, which needs Firefox and geckodriver
(on macOS: `brew install geckodriver` and `brew install --cask firefox`).

## Inputs

None of the input data is included here; see
[`../DATA_AVAILABILITY.md`](../DATA_AVAILABILITY.md). By default the
scripts look for them in `../data/external/`:

| Input | Default location | Used by |
|---|---|---|
| SHETRAN runs, one `SZH_<code>` folder per subzone, including the `.premanz.bak` pre-correction precipitation files | `shetran_cauca_runs/` | most scripts |
| IDEAM hydrographic subzone boundaries | `col_phys_py_ideam_pp_zonashydrograficasCauca2025_wgs84.shp` | most scripts |
| IDEAM national station catalogue | `catalogoNacional_estaciones.csv` | `gauge_inventory.py` |
| IDEAM station catalogue (full export) | `catalogo_de_estaciones.csv` | `precip_station_inventory.py` |
| Main-stem discharge station list (89 stations) | `zona26_cauca_mainstem_discharge_stations.csv` | `mainstem_check.py` |
| Daily discharge archive (HydroShare) | `Discharge_Data/` | `gauge_inventory.py`, `plausibility.py` |
| Chapter 4 zone PBIAS spread and FDC regime errors | `../chapter4_uk_benchmark/results/` | via `uncertainty_bounds.py` |
| NOAA ONI series (optional) | `--oni_path` | `enso_analysis.py` |

Each location can be changed with the corresponding command-line option
(`--data_path`, `--subzone_boundaries`, `--catalogue`, `--discharge_archive`,
`--stations`, `--uncertainty_bounds_path`).

## Running

From this folder, in this order. Every script writes its CSVs to
`results/` and its figures to `results/plots/`.

```bash
uv run python water_balance.py
uv run python precip_correction_audit.py      # uses water_balance.py's monthly climatology
uv run python build_table_5_1_5_2.py          # uses the measured correction factors
uv run python enso_analysis.py
uv run python spatial_patterns.py
uv run python trend_analysis.py
uv run python verify_soil_clustering.py
uv run python gauge_inventory.py
uv run python mainstem_check.py
uv run python precip_station_inventory.py
uv run python plausibility.py                 # reads the outputs above
uv run python build_chapter5_synthesis.py     # last
```

`plausibility.py` and `build_chapter5_synthesis.py` read the CSVs the other
scripts wrote, so running them early reports the previous run.

The analysis period is 1990-2020; the runs start in 1980 and 1980-1989 is
model warm-up.

## Checking the results without the model runs

`results/` holds the CSVs behind the thesis (33 subzones). The synthesis
step reads only these CSVs and Chapter 4's results, so it can be re-run
directly:

```bash
uv run python build_chapter5_synthesis.py --output_path=results
```

`results_pre_correction/` holds the two outputs from the run before the
CHIRPS correction that are quoted in Section 3.5: the gauge comparison
(`evidence_line_1_gauge_comparison.csv`, the factor-of-two over-prediction)
and the forcing check (`forcing_sanity_check.csv`, the 1.6-1.8x implied
rainfall overestimate).

## Notes

- Output file names follow the analysis plan, not the compiled thesis
  numbering (e.g. `table_5_5_subzone_specific_discharge.csv` is thesis
  Table 5.4); see `../RESULTS_MAP.md`.
- The LaTeX tables in the thesis were generated from the CSVs in
  `results/` by a formatting script that is not part of this repository.
- `results/` holds only the CSVs the thesis needs: those behind the tables
  and quoted numbers, and those other scripts read as inputs. Diagnostic
  and intermediate files are regenerated by the scripts and not stored.

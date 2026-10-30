# Chapter 4: Uncalibrated SHETRAN benchmarked on 20 UK catchments

Code for Chapter 4 of the thesis. SHETRAN was set up for 20 NRFA catchments
from Earth-observation inputs only, with no calibration, and the simulated
daily discharge was compared against the NRFA gauged record. The scripts here
compute the performance statistics, hydrological signatures and the
parameter sensitivity test, and draw the Chapter 4 figures.

Catchment selection (Section 4.1, Table 4.1, Figures 4.1 to 4.3) is in
[`../catchment_selection`](../catchment_selection). Setting up and running
the SHETRAN models is in [`../shetran`](../shetran).
[`../RESULTS_MAP.md`](../RESULTS_MAP.md) lists every Chapter 4 table and
figure with the script and output file it comes from.

## Scripts

| Script | What it does | Writes |
|---|---|---|
| `download_nrfa_api.py` | Downloads gauged daily flow (`gdf`) for each catchment from the NRFA API | `data_download/ID_STRING_<id>/ID_STRING_<id>_gdf.csv` |
| `shetran_performance_analysis_new.py` | Loads and aligns simulated and observed discharge; NSE, KGE (2012), PBIAS, log-NSE, RMSE, Pearson r, volume error; one hydrograph per catchment. Also holds the shared loading functions the other scripts import | `all_catchments_performance_stats.csv`, `plots/<id>_obs_vs_sim.png` |
| `calculate_bfi.py` | Baseflow index, observed and simulated (Lyne-Hollick filter, alpha 0.925, 3 passes) | `all_catchments_bfi.csv`, `figure_4_25_bfi_scatter.png` |
| `calculate_fdc.py` | Flow duration curves and errors by flow regime (Q5-10, Q40-60, Q90-95); Q95 low-flow trigger check | `all_catchments_fdc_regime_errors.csv`, `all_catchments_q95_trigger_diagnostics.csv`, `figure_4_24_composite_fdc.png` |
| `calculate_seasonal.py` | Monthly mean regime, pooled R², timing of the seasonal low-flow month | `all_catchments_seasonal_timing.csv`, `figure_4_26_seasonal_ensemble.png` |
| `calculate_iua.py` | Supply term of IDEAM's water-use index for an average (medio) and a dry (seco) year; Spearman rank correlation and tercile agreement, observed vs simulated | `all_catchments_iua_ranking.csv`, `iua_scenario_summary.csv`, `figure_4_28_iua_ranking.png` |
| `catchment_characteristics.py` | Reads the catchment-selection outputs into per-catchment tables used by `build_table_4_3.py` | `all_catchments_characteristics.csv`, `all_catchments_signatures.csv` |
| `build_table_4_3.py` | Merges the outputs above into the per-catchment table and the group summary; box plots, NSE histogram, performance vs characteristics; zone PBIAS spread used in Chapter 5 | `table_4_3_per_catchment.csv`, `table_4_2_group_summary.csv`, `characteristics_correlation_stats.csv`, `zone_pbias_uncertainty_bounds.csv`, `nse_threshold_sensitivity.csv`, three figures |
| `build_sensitivity_runs.py` | Copies the baseline run into one folder per parameter perturbation (Ksat, LAI, canopy storage, Manning) | one SHETRAN run folder per perturbation, `sensitivity_run_manifest.csv` |
| `sensitivity_analysis.py` | Reads the finished perturbation runs and computes the change in NSE against the baseline | `all_catchments_sensitivity.csv`, `figure_4_27_tornado_<id>.png` |
| `plot_style.py` | Colours and figure styling shared by all the plotting scripts | |

## Environment

Python 3.13 and [uv](https://docs.astral.sh/uv/). `pyproject.toml` and
`uv.lock` are the environment the thesis results were produced with.

```bash
uv sync
```

Figures are written with Bokeh's `export_png`, which drives a headless
browser through Selenium, so Firefox and geckodriver need to be installed
(on macOS: `brew install geckodriver` and `brew install --cask firefox`).

`download_nrfa_api.py` predates this environment and also needs
`geopandas` and `requests`.

## Inputs

None of the input data is included in this repository; see
[`../DATA_AVAILABILITY.md`](../DATA_AVAILABILITY.md).

1. **SHETRAN runs.** A folder with one subfolder per catchment, named
   `ID_STRING_<NRFA id>`, each holding a completed SHETRAN run
   (simulation period 1980-01-01 to 2020-12-31). The scripts read the
   simulated discharge file `output_*_discharge_sim_regulartimestep.csv`.
2. **NRFA gauged daily flow** for the 20 stations, downloaded with
   `download_nrfa_api.py`.
3. **Catchment selection outputs** in `../catchment_selection/data/`.

## Running

Set the two input locations, then run the scripts in this order. Each
script writes its CSV to the catchments folder and its figures to
`plots/` inside it.

```bash
CTCH=/path/to/shetran_uk_runs
NRFA=/path/to/nrfa/data_download
DATES="--start_date=1980-01-01 --end_date=2020-12-31 --analysis_start_date=1990-01-01"

uv run python shetran_performance_analysis_new.py --ctchmnt_path=$CTCH --nrfa_path=$NRFA $DATES
uv run python calculate_bfi.py       --ctchmnt_path=$CTCH --nrfa_path=$NRFA $DATES
uv run python calculate_fdc.py       --ctchmnt_path=$CTCH --nrfa_path=$NRFA $DATES
uv run python calculate_seasonal.py  --ctchmnt_path=$CTCH --nrfa_path=$NRFA $DATES
uv run python calculate_iua.py       --ctchmnt_path=$CTCH --nrfa_path=$NRFA $DATES
uv run python catchment_characteristics.py \
    --selection_data_path=../catchment_selection/data --output_path=$CTCH
uv run python build_table_4_3.py     --ctchmnt_path=$CTCH
```

The first ten years (1980-1989) are model warm-up and are excluded from
every statistic by `--analysis_start_date=1990-01-01`.

### Sensitivity test (Section 4.5)

Twelve perturbed runs: Ksat, LAI, canopy storage and Manning's n each
raised and lowered by 30% for the Teith at Bridge of Teith (18003), plus
Ksat ±30% for the Derwent at Buttercrambe (27041) and the Dee at Woodend
(12001).

```bash
uv run python build_sensitivity_runs.py --source_path=$CTCH \
    --output_path=/path/to/sensitivity_runs --catchments=18003 \
    --parameters=ksat,lai,canopy,manning
uv run python build_sensitivity_runs.py --source_path=$CTCH \
    --output_path=/path/to/sensitivity_runs --catchments=27041,12001 \
    --parameters=ksat
# run SHETRAN-Prepare and SHETRAN in each new folder, then:
uv run python sensitivity_analysis.py --runs_path=/path/to/sensitivity_runs \
    --baseline_path=$CTCH --nrfa_path=$NRFA
```

Each SHETRAN run took between one and five and a half days, which is why
the design is tiered rather than full factorial.

## Checking the results without re-running SHETRAN

`results/` holds the CSV files the scripts wrote for the thesis (one row per
catchment or per group). The merging and summary step can be re-run from
these alone:

```bash
cp -r results /tmp/ch4_check
uv run python build_table_4_3.py --ctchmnt_path=/tmp/ch4_check
```

This regenerates `table_4_2_group_summary.csv` and
`table_4_3_per_catchment.csv` (identical to the copies in `results/`), the
zone PBIAS bounds, the NSE threshold check and Figs 4.4 to 4.6.
`zone_pbias_uncertainty_bounds.csv` is also read by Chapter 5.

The CSVs contain statistics derived from NRFA gauged flow. Data from the UK
National River Flow Archive.

## Notes

- PBIAS, log-NSE and volume error are computed in
  `shetran_performance_analysis_new.py`; the other metrics use HydroErr.
- The figure file names written by the scripts are not the names used in
  the thesis source, and the thesis numbers figures sequentially; the
  correspondence is in `../RESULTS_MAP.md`.

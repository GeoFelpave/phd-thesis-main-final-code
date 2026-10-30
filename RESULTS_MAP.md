# Results map

Where each table and figure in the thesis comes from. Numbers are those of
the compiled thesis (20 October 2026); the LaTeX label is given as well,
since numbers can shift if figures are added. "Output" is the file the
script writes; "Thesis file" is the copy used in the LaTeX source when the
name differs.

## Chapter 4

Scripts are in `chapter4_uk_benchmark/` unless stated. "Notebook" is
`catchment_selection/UK_Catchment_Selection.ipynb`.

### Tables

| Thesis | Label | Source | Output | Notes |
|---|---|---|---|---|
| Table 4.1 | `tab:uk_catchment_characteristics` | Notebook, step 9 | `catchment_selection/data/Table_4_1_UK_Catchment_Characteristics.csv` | LaTeX table produced from this CSV |
| Table 4.2 | `tab:performance_summary` | `build_table_4_3.py` | `table_4_2_group_summary.csv` | Values checked against the CSV |
| Table 4.3 | `tab:remaining_catchments` | `build_table_4_3.py` | `table_4_3_per_catchment.csv` | 17 of the 20 rows; the Note column is written text |
| Table 4.4 | `tab:ksat_by_performance` | `sensitivity_analysis.py` | `all_catchments_sensitivity.csv` (Ksat rows) | |
| Table 4.5 | `tab:good_enough_thresholds` | Not generated | | Written table. The figures it is judged against come from `iua_scenario_summary.csv`, `all_catchments_seasonal_timing.csv` and `nse_threshold_sensitivity.csv` |

### Figures

| Thesis | Label | Source | Output | Thesis file |
|---|---|---|---|---|
| Fig. 4.1 | `fig:uk_catchments_characteristics` | Notebook, step 10 | `figures/Figure_4_1_spider_plot.png` | same name |
| Fig. 4.2 | `fig:selection_diagnostics` | Notebook, step 11 | `figures/selection_diagnostics.png` | `Figure_4_1_selection_diagnostics.png` |
| Fig. 4.3 | `fig:fdc_seasonal_regime` | Notebook, step 13 | `figures/Figure_4_1cd_fdc_seasonal.png` | same name |
| Fig. 4.4 | `fig:performance_boxplots` | `build_table_4_3.py` | `plots/figure_4_2_group_boxplots.png` | `Figure_4_2_performance_boxplots.png` |
| Fig. 4.5 | `fig:nse_histogram` | `build_table_4_3.py` | `plots/figure_4_2b_nse_histogram.png` | `Figure_4_2b_nse_histogram.png` |
| Fig. 4.6 | `fig:characteristics_correlation` | `build_table_4_3.py` | `plots/figure_4_3_characteristics_correlation.png` | `Figure_4_3_characteristics_correlation.png` |
| Fig. 4.7 | `fig:composite_fdc` | `calculate_fdc.py` | `plots/figure_4_24_composite_fdc.png` | `Figure_4_24_composite_fdc.png` |
| Fig. 4.8 | `fig:bfi_scatter` | `calculate_bfi.py` | `plots/figure_4_25_bfi_scatter.png` | `Figure_4_25_bfi_scatter.png` |
| Fig. 4.9 | `fig:seasonal_ensemble` | `calculate_seasonal.py` | `plots/figure_4_26_seasonal_ensemble.png` | `Figure_4_26_seasonal_ensemble.png` |
| Fig. 4.10 | `fig:tornado` | `sensitivity_analysis.py` | `figure_4_27_tornado_18003.png` | `Figure_4_27_tornado_18003.png` |
| Fig. 4.11 | `fig:iua_ranking` | `calculate_iua.py` | `plots/figure_4_28_iua_ranking.png` | `Figure_4_28_iua_ranking.png` |

`catchment_characteristics.py` also draws a spider plot
(`figure_4_1_spider_plot.png`); it is not used in the thesis, where
Fig. 4.1 is the notebook version.

## Appendix B (UK catchment composites)

Figs. B.1 to B.20 combine, for each catchment, the hydrograph, flow duration
curve and monthly regime drawn with the functions in
`chapter4_uk_benchmark/shetran_performance_analysis_new.py`,
`calculate_fdc.py` and `calculate_seasonal.py`. The script that tiled them
into one image per catchment is a layout step and is not included.

## Chapter 5

Scripts are in `chapter5_cauca/`; outputs are in `chapter5_cauca/results/`
(figures in `results/plots/`, which is not included in the repository).
State: 33 of 36 subzones modelled.

### Tables

| Thesis | Label | Source | Output |
|---|---|---|---|
| Table 5.1 | `tab:cauca_zone_definitions` | `build_table_5_1_5_2.py` | `table_5_1_zone_definitions.csv` |
| Table 5.2 | `tab:cauca_model_config` | `build_table_5_1_5_2.py` (correction row from `precip_correction_audit.py`) | `table_5_2_model_configuration.csv` |
| Table 5.3 | `tab:cauca_water_balance` | `water_balance.py` | `table_5_3_water_balance_by_zone.csv` |
| Table 5.4 | `tab:cauca_subzone_ranking` | `spatial_patterns.py` | `table_5_5_subzone_specific_discharge.csv` |

The LaTeX for these four tables was generated from the CSVs by a formatting
script that is not part of this repository; the tables in the thesis were
checked against the CSVs on 29 October 2026.

### Figures

| Thesis | Label | Source | Output (`results/plots/`) |
|---|---|---|---|
| Fig. 5.1 | `fig:cauca_wb_partition` | `water_balance.py` | `figure_5_1_water_balance_partition.png` |
| Fig. 5.2 | `fig:cauca_monthly_balance` | `water_balance.py` | `figure_5_2_monthly_water_balance.png` |
| Fig. 5.3 | `fig:cauca_enso` | `enso_analysis.py` | `figure_5_3_annual_discharge_enso.png` |
| Fig. 5.4 | `fig:cauca_q95_map` | `spatial_patterns.py` | `figure_5_6_q95_channel_network.png` |
| Fig. 5.5 | `fig:cauca_rankings` | `spatial_patterns.py` | `figure_5_5_subzone_rankings.png` |
| Fig. 5.6 | `fig:cauca_qspec_channel` | `spatial_patterns.py` | `figure_5_4b_channel_flow.png` |
| Fig. 5.7 | `fig:cauca_trends` | `trend_analysis.py` | `figure_5_7_trends_and_droughts.png` |

The thesis copies have the same file names and were byte-identical to the
script outputs on 29 October 2026. A specific-discharge map of all
subzones (`fig:cauca_qspec_map`) is commented out of the thesis; its values
are in `results/figure_5_4_arcpro_subzone_values.csv`.

### Values quoted in the text

| Where | Value | Source |
|---|---|---|
| Section 3.5 | Annual flow over-predicted by a factor of about two at the main-stem gauges before the correction | `chapter5_cauca/results_pre_correction/evidence_line_1_gauge_comparison.csv` |
| Section 3.5 | Implied rainfall overestimate of 1.6-1.8x | `chapter5_cauca/results_pre_correction/forcing_sanity_check.csv` |
| Section 5.3 | Gauge comparison, evidence lines 1 to 4 | `plausibility.py`, `evidence_line_*.csv` |
| Section 5.6 | Findings and their citability | `build_chapter5_synthesis.py`, `chapter5_synthesis_findings.csv` |

## Appendices C, D and E (Cauca, all modelled subzones)

| Thesis | Source | Output (`results/plots/`) |
|---|---|---|
| Figs. C.1, C.2 | `chapter5_cauca/water_balance.py` | `figure_A3_monthly_water_balance_all_p1.png`, `_p2.png` |
| Figs. D.1, D.2 | `chapter5_cauca/spatial_patterns.py` | `figure_A4_channel_flow_all_p1.png`, `_p2.png` |
| Figs. E.1, E.2 | `chapter5_cauca/spatial_patterns.py` | `figure_A5_q95_channel_all_p1.png`, `_p2.png` |

## Appendix F (Cauca input-preparation fixes)

| Where | Source | Output |
|---|---|---|
| Soil-type clustering check | `chapter5_cauca/verify_soil_clustering.py` | `results/soil_types_verified.csv` |

## Chapter 6

Scripts are in `chapter6_water_security_vulnerability/`; outputs are in its
`results/` folder (figures in `results/plots/`, not included in the
repository). State: 33 of 36 subzones modelled. The LaTeX tables and the numbers quoted in the text were generated from
these CSVs by a formatting script that is not part of this repository.

### Tables

| Thesis | Source | Output |
|---|---|---|
| Table 6.1 Aridity index | `calculate_ia.py` | `all_subzones_ia.csv`, `ia_by_zone.csv` |
| Table 6.2 Water use index | `calculate_iua.py` | `all_subzones_iua.csv`, `iua_seco_bias_bounds.csv` |
| Table 6.3 Retention and regulation index | `calculate_irh.py` (bias from `uk_irh_bias.py`) | `all_subzones_irh.csv`, `uk_irh_bias_by_zone.csv` |
| Table 6.4 Water vulnerability index | `calculate_ivh.py` | `all_subzones_ivh.csv` |
| Table 6.5 Agreement with IDEAM | `compare_ideam.py` (reference from `ideam_reference.py`) | `ideam_agreement_summary.csv` |
| Table 6.6 Social vulnerability indicators | `social_vulnerability.py`, `prepare_dane_ipm.py` | `municipal_indicators.csv`, `municipal_svs.csv` |
| Table 6.7 CVI priority classes | `cvi.py` | `municipal_cvi.csv` |
| Table 6.8 Ten highest-priority municipalities | `cvi.py` | `cvi_top10.csv` |

### Figures

The thesis copies (`Chapter6/Figs/Figure_6_N_*.png`) were byte-identical
to the script outputs (`results/plots/figure_6_N_*.png`) on 29 October 2026.

| Thesis | Source | Output (`results/plots/`) |
|---|---|---|
| Fig. 6.1 | `calculate_ia.py` | `figure_6_1_ia_map.png` |
| Fig. 6.2 | `calculate_ia.py` | `figure_6_2_ia_annual.png` |
| Fig. 6.3 | `calculate_iua.py` | `figure_6_3_iua_map.png` |
| Fig. 6.4 | `calculate_iua.py` | `figure_6_4_monthly_flow_scenarios.png` |
| Fig. 6.5 | `calculate_iua.py` | `figure_6_5_iua_annual.png` |
| Fig. 6.6 | `calculate_irh.py` | `figure_6_6_irh_map.png` |
| Fig. 6.7 | `calculate_ivh.py` | `figure_6_7_ivh_map.png` |
| Fig. 6.8 | `compare_ideam.py` | `figure_6_8_ideam_comparison_iua_seco.png` |
| Fig. 6.9 | `cvi.py` | `figure_6_9_cvi_space.png` |
| Fig. 6.10 | `cvi.py` | `figure_6_10_cvi_map.png` |
| Fig. 6.11 | `cvi.py` | `figure_6_11_population_by_class.png` |

### Values quoted in the text

| Where | Source | Output |
|---|---|---|
| Section 6.4, early warning | `early_warning.py` | `early_warning_subzones.csv`, `early_warning_summary.csv` |
| Section 6.3, CVI robustness | `cvi.py` | `cvi_sensitivity.csv`, `cvi_lower_cauca_tests.csv` |

## Chapter 3

| Where | Value | Source |
|---|---|---|
| Study area | Population of Zona 26 and its three zones; WorldPop over-count ratios | `chapter6_water_security_vulnerability/chapter3_population.py`, `results/chapter3_population.csv` |
| Section 3.5 | Pre-correction gauge over-prediction and implied rainfall overestimate | see Chapter 5, "Values quoted in the text" |
| Section 3.5, `tab:chirps_factors` | CHIRPS / ERA5-Land correction factors by elevation band | `shetran/preparation/cauca/summarise_factors_for_table.py`, from the per-subzone factor files |
| Appendix A, `tab:chirps_factors_full` | Correction factors per subzone, elevation band and month | `shetran/preparation/cauca/factors_SZH_<code>.csv` (from `compute_chirps_factors_persubzone.py`); the LaTeX table was generated from these files by a formatting script that is not part of this repository |

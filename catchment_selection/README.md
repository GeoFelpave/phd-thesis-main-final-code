# UK catchment selection (Chapter 4, Section 4.1)

`UK_Catchment_Selection.ipynb` selects the 20 NRFA catchments used as UK
analogues for the Upper, Middle and Lower Cauca zones. It produces Table 4.1
and Figures 4.1 to 4.3 of the thesis, and the CSV files that
`../chapter4_uk_benchmark/catchment_characteristics.py` reads.

The notebook is kept with its cell outputs, so the selection can be read
without re-running it.

## What it does

1. Downloads NRFA station metadata and FEH catchment descriptors (including
   DPSBAR) from the NRFA API.
2. Filters stations by record quality and downloads gauged daily flow.
3. Calculates hydrological signatures (BFI, runoff coefficient, flow
   percentiles, seasonality, flashiness).
4. Scores each station against target characteristics for each Cauca zone
   (Chapter 3, Section 3.2) and selects the closest catchments.
5. Extracts land cover from ESA WorldCover 2020 (v100), aggregated to the
   six classes used for the Cauca.
6. Builds Table 4.1 and draws the figures.

## Outputs

| File | Used for |
|---|---|
| `data/uk_descriptors.csv` | All NRFA stations with FEH descriptors |
| `data/uk_filtered_catchments.csv` | Stations passing the record filters |
| `data/uk_signatures.csv` | Hydrological signatures |
| `data/FINAL_UK_Catchments.csv` | The 20 selected catchments and their zone analogue |
| `data/uk_landcover.csv` | WorldCover land-cover percentages |
| `data/Table_4_1_UK_Catchment_Characteristics.csv` | Table 4.1 |
| `data/uk_fdc_shape.csv`, `data/uk_monthly_climatology.csv` | FDC shape and monthly regime |
| `figures/Figure_4_1_spider_plot.png` | Figure 4.1 |
| `figures/selection_diagnostics.png` | Figure 4.2 |
| `figures/Figure_4_1cd_fdc_seasonal.png` | Figure 4.3 |

Included here: the five files for the 20 selected catchments
(`FINAL_UK_Catchments.csv`, `Table_4_1_UK_Catchment_Characteristics.csv`,
`uk_landcover.csv`, `uk_fdc_shape.csv`, `uk_monthly_climatology.csv`) and
the three figures. Not included: the station-wide files
(`uk_descriptors.csv`, `uk_filtered_catchments.csv`, `uk_signatures.csv`),
which largely reproduce NRFA station metadata, the catchment boundary
shapefile (NRFA terms do not allow redistribution), and two large cached
files, `discharge_data.pkl` (46 MB) and `esa_worldcover_uk_mosaic_2020.tif`
(382 MB). All of these are recreated when the notebook runs.

Data from the UK National River Flow Archive. Land cover: ESA WorldCover
2020 v100 (CC BY 4.0), contains modified Copernicus Sentinel data (2020)
processed by the ESA WorldCover consortium.

## Inputs

- Catchment boundaries for the 20 stations,
  `data/uk_phys_py_nrfa_catchments_20_wgs84.shp`. The NRFA API provides
  station points, not catchment polygons.
- Internet access to the NRFA API and ESA WorldCover's AWS mirror.

See [`../DATA_AVAILABILITY.md`](../DATA_AVAILABILITY.md) for sources and terms.

## Environment

The notebook was run in a separate Python 3.8 environment from the
Chapter 4 scripts. Main packages: pandas, numpy, geopandas, rasterio,
rasterstats, scikit-learn, matplotlib, seaborn, requests.

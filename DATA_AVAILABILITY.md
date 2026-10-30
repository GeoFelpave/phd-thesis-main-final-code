# Data availability

No raw input data are included in this repository. Each dataset below is
openly available from its provider, or on request where stated, and was
used under the provider's terms of use. Where a script expects a dataset,
the default location under `data/external/` (a folder at the top of the
repository, not tracked by git) is given.

What the repository does include is derived output: per-catchment and
per-subzone statistics computed in this research (`*/results/`), the
catchment-selection tables (`catchment_selection/data/`), and the CHIRPS
correction factors with the Earth Engine export they were computed from
(`shetran/preparation/cauca/`).

## Model forcing and catchment properties (Open Data Cube)

Loaded into the Open Data Cube with the code in `odc/` and read from it by
`shetran/preparation/`.

| Dataset | Used for | Source and access | Accessed |
|---|---|---|---|
| ERA5-Land, daily precipitation and 2 m temperature | SHETRAN forcing, UK and Cauca | Copernicus Climate Data Store, https://cds.climate.copernicus.eu (CDS account; retrieved with climetlab) | May–June 2023 |
| hPET, hourly potential evapotranspiration (Singer et al. 2021) | SHETRAN forcing, UK and Cauca | University of Bristol data repository, https://data.bris.ac.uk/data/dataset/qb8ujazzda0s2aykkv0oq0ctp | May–June 2023 |
| CHIRPS 2.0, global daily, 0.05 deg | Correction of ERA5-Land precipitation in the Cauca | Climate Hazards Center, https://data.chc.ucsb.edu/products/CHIRPS-2.0/ ; per-subzone monthly values extracted in Google Earth Engine | May–June 2023 |
| Copernicus GLO-30 DEM | Elevation, both regions | Public mirror on AWS, indexed with `cop-dem-to-dc` | May–June 2023 |
| ESA WorldCover 2021 | SHETRAN land cover | Public mirror on AWS, indexed with `esa-wc-to-dc` | May–June 2023 |
| HiHydroSoil v2.0 | Soil hydraulic parameters | FutureWater, https://www.futurewater.eu/projects/hihydrosoil-v2-0-global-maps-of-soil-hydraulic-properties-at-250m-resolution/ | May–June 2023 |
| GLHYMPS 2.0 | Deep-layer permeability | Gleeson et al.; JRC AquaKnow, https://aquaknow.jrc.ec.europa.eu/es/content/global-hydrogeology-maps-glhymps-permeability-and-porosity | May–June 2023 |

## UK catchments (Chapter 4)

| Dataset | Used for | Source and access | Default location | Accessed |
|---|---|---|---|---|
| NRFA gauged daily flow | Observed discharge for all Chapter 4 statistics | UK National River Flow Archive API, https://nrfa.ceh.ac.uk (`chapter4_uk_benchmark/download_nrfa_api.py`) | `nrfa/data_download/` | October 2025 – February 2026 |
| NRFA station metadata and FEH catchment descriptors | Catchment selection | NRFA API (`catchment_selection/UK_Catchment_Selection.ipynb`) | downloaded by the notebook | October 2025 – February 2026 |
| NRFA catchment boundaries | Model domains, land-cover extraction | NRFA, under its terms for catchment boundary data (not redistributable) | `catchment_selection/data/` | October 2025 – February 2026 |
| ESA WorldCover 2020 (v100) | Land cover of the candidate catchments (Table 4.1) | ESA WorldCover public mirror on AWS, `s3://esa-worldcover/v100/2020/map/` | downloaded by the notebook | October 2025 – February 2026 |

Data from the UK National River Flow Archive.

## Cauca, Colombia (Chapters 5 and 6)

| Dataset | Used for | Source and access | Default location | Accessed |
|---|---|---|---|---|
| IDEAM hydrographic subzones (Zona Hidrográfica 26) | Subzone areas, maps, zonal statistics | IDEAM, zonificación hidrográfica | `col_phys_py_ideam_pp_zonashydrograficasCauca2025_wgs84.shp` | January 2025 |
| IDEAM Estudio Nacional del Agua 2022: Anexo 1 (supply and demand), Anexo 2 (indices), IA raster | Reference values for the comparison with IDEAM (Chapter 6) | IDEAM | `ena_ideam/` | October 2025 – February 2026 |
| IDEAM national station catalogue | Gauge and rain-gauge inventories (Section 5.3) | IDEAM, through datos.gov.co | `catalogoNacional_estaciones.csv`, `catalogo_de_estaciones.csv` | October 2025 – February 2026 |
| Main-stem discharge station list (89 stations) | Gauge placement test (Section 5.3) | Compiled from the IDEAM catalogue | `zona26_cauca_mainstem_discharge_stations.csv` | October 2025 – February 2026 |
| Daily discharge records | Gauge comparison (Section 5.3) | Archive of IDEAM daily discharge records published on HydroShare | `Discharge_Data/` | October 2025 – February 2026 |
| DANE municipal multidimensional poverty, census source 2018 | Social Vulnerability Score | DANE, https://www.dane.gov.co (annex published 2020-01-31) | `dane_ipm/` | January 2026 |
| DANE municipal population projections, 2023 (COD-PS) | Population counts (Chapters 3 and 6) | DANE, as published by UNFPA/OCHA | `col-2026-RLF169/.../223_popu/` | October 2025 – February 2026 |
| Municipal boundaries | Municipal analysis (Chapter 6) | DANE administrative boundaries | `col-2026-RLF169/.../202_admn/` | October 2025 – February 2026 |
| WorldPop 2020, constrained | Spatial weighting of population within municipalities | WorldPop, https://www.worldpop.org | `population/` | October 2025 – February 2026 |
| OpenStreetMap health facilities | Distance to health services | healthsites.io / OpenStreetMap (layer of 2026-02-05) | `salud/` | May 2026 |
| REPS health facility register | Cross-check of health facilities (Cauca) | Ministerio de Salud y Protección Social | `salud/` | October 2025 – February 2026 |
| Indigenous reserves (resguardos) | Indigenous territory indicator | Agencia Nacional de Tierras | `resguardos_indigenas/` | October 2025 – February 2026 |
| Victims by municipality (UARIV), cut-off 2026-08-31 | Internal displacement indicator | datos.gov.co, dataset 9qih-4vkc | `uariv/` | September 2026 |

## Model software

SHETRAN (Newcastle University) was used as Windows executables
(`SHETRAN.exe`, `SHETRAN-Prepare.exe`), which are not redistributed here;
see [`shetran/README.md`](shetran/README.md).

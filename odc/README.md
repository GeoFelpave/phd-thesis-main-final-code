# Open Data Cube: Earth-observation inputs

Code used to build the Open Data Cube (ODC) that held the Earth-observation
and reanalysis inputs for the SHETRAN models (Chapter 3). Each dataset was
converted to Cloud Optimised GeoTIFFs (COGs), described with STAC metadata,
uploaded to an S3 bucket and indexed into the ODC, from which the model
inputs were then extracted.

The upload scripts are adapted from Digital Earth Africa's
[deafrica-scripts](https://github.com/digitalearthafrica/deafrica-scripts)
(Apache License 2.0); each script's header says so.

## Contents

| File | What it does |
|---|---|
| `chirps_to_stac_s3.py` | CHIRPS 2.0 global daily precipitation to COG + STAC on S3 |
| `era5_to_stac_s3.py` | One ERA5-Land variable (as saved: potential evaporation, global) from the CDS to daily COG + STAC on S3 |
| `era5_temp_to_stac_s3.py` | ERA5-Land 2 m temperature aggregated to daily values (as saved: daily minimum, UK) to COG + STAC on S3 |
| `hihydrosoil_tiling.ipynb` | Splits global HiHydroSoil v2.0 rasters into 3 degree tiles |
| `hihydrosoil_tiling_colombia.ipynb` | Selects the HiHydroSoil tiles covering Colombia |
| `hihydrosoils_to_stac_s3.py` | HiHydroSoil tiles to COG + STAC on S3 |
| `rasterize_glymphs.ipynb` | GLHYMPS 2.0 permeability to saturated hydraulic conductivity, intersected with the model grid |
| `glhymps_to_stac_s3.py` | GLHYMPS rasters to COG + STAC on S3 |
| `product-definition/` | ODC product definitions (YAML), one per indexed product |

The ERA5 scripts handle one variable at a time: the variable, product name,
aggregation and bounding box are set in constants at the top of each
script and were changed between runs.

## Requirements

- An Open Data Cube installation (`datacube`) with its PostgreSQL database,
  and the ODC indexing tools from `odc-apps-dc-tools` (`s3-to-dc`,
  `esa-wc-to-dc`, `cop-dem-to-dc`).
- Python packages used by the scripts: `click`, `pystac`, `rio-stac`,
  `rio-cogeo`, `rasterio`, `odc-aws`, `requests`, `xarray`, `pandas`,
  `numpy`, `climetlab` (ERA5), and `gdal`, `geopandas`, `dask-geopandas`,
  `geocube` (notebooks).
- An S3 bucket, with write credentials available to `odc.aws`.
- For ERA5-Land, a Copernicus Climate Data Store account (`~/.cdsapirc`).

## Setting up the cube

1. Configure the ODC database
   ([database setup](https://datacube-core.readthedocs.io/en/latest/installation/database/setup.html)).
2. Make sure the metadata types are present. A new installation includes
   `eo`, `telemetry` and `eo3`; all products here use `eo3`
   ([metadata types](https://datacube-core.readthedocs.io/en/latest/installation/metadata-types.html)).
3. Add each product definition. A product definition describes what a
   dataset looks like and gives Datacube its load hints
   ([product definitions](https://datacube-core.readthedocs.io/en/latest/installation/product-definitions.html)):

   ```bash
   datacube product add product-definition/<file>.yaml
   datacube product update product-definition/<file>.yaml   # after a change
   ```

## Preparing and indexing each dataset

Each dataset is first written to S3 as COGs with STAC items, then indexed
with `s3-to-dc`. Replace `<bucket>` with your bucket.

**CHIRPS precipitation** (`rainfall_chirps_daily`)

```bash
python chirps_to_stac_s3.py          # dates set at the bottom of the script
s3-to-dc --stac 's3://<bucket>/chirps-global/**/*.json' 'rainfall_chirps_daily'
```

**ERA5-Land** (precipitation `era5_reanalysis_tp_daily`, potential
evaporation `era5_reanalysis_pev_daily`, temperature
`era5_reanalysis_tmean_daily` / `_tmin_daily` / `_tmax_daily`). Set the
variable at the top of the script, then for example:

```bash
python era5_to_stac_s3.py --start_date='2022-01-01' --end_date='2022-07-01' \
    --end_hour='00:00:00' --s3_dst='s3://<bucket>/era-five-daily-potential-evaporation'
s3-to-dc --stac 's3://<bucket>/era-five-daily-potential-evaporation/**/**/*.json' 'era5_reanalysis_pev_daily'
s3-to-dc --stac 's3://<bucket>/era-five-daily-precipitation/**/**/*.json' 'era5_reanalysis_tp_daily'
s3-to-dc --stac 's3://<bucket>/era-five-daily-tmean/**/**/*.json' 'era5_reanalysis_tmean_daily'
```

ERA5 data are retrieved with climetlab, which caches downloads in
`/tmp/climetlab-$USER`. Delete the cached `.nc` file before re-running a
period ([climetlab caching](https://climetlab.readthedocs.io/en/latest/guide/caching.html)).
The `--end_date` is one day after the last day wanted, because of the way
ERA5-Land accumulated values are retrieved.

**hPET potential evapotranspiration** (`era5_reanalysis_pet_daily`): the
hourly potential evapotranspiration dataset of Singer et al. (2021), derived
from ERA5-Land with the FAO Penman-Monteith formulation, downloaded from the
University of Bristol data repository
(https://data.bris.ac.uk/data/dataset/qb8ujazzda0s2aykkv0oq0ctp). It was
converted to daily COGs with STAC items and uploaded to S3 by a script that
follows the same pattern as `era5_to_stac_s3.py` but reads the downloaded
files instead of the CDS; that script is not included here. It was then
indexed with `s3-to-dc` as for the other ERA5 products.

**HiHydroSoil v2.0** (`hihydrosoil_<variable>_<depth>`): tile the global
rasters with `hihydrosoil_tiling.ipynb`, select the Colombian tiles with
`hihydrosoil_tiling_colombia.ipynb`, then upload and index each variable
and depth:

```bash
python hihydrosoils_to_stac_s3.py --files_path=<tiles folder> --s3_dst='s3://<bucket>/hihydrosoils'
for var in ALFA Ksat N WCres WCsat; do
  for depth in 0-5cm 5-15cm 15-30cm 30-60cm 60-100cm 100-200cm; do
    s3-to-dc --stac "s3://<bucket>/hihydrosoils/$var/$depth/*.json" "hihydrosoil_${var}_${depth//-/_}"
  done
done
```

**GLHYMPS 2.0** (`ghlymps_logKferr_200_2000cm`): prepare the rasters with
`rasterize_glymphs.ipynb`, then:

```bash
python glhymps_to_stac_s3.py --files_path=<raster folder> --s3_dst='s3://<bucket>/glhymps'
s3-to-dc --stac 's3://<bucket>/glhymps/logKferr/200-2000cm/*.json' 'ghlymps_logKferr_200_2000cm'
```

**Copernicus GLO-30 DEM** (`dem_cop_30`) and **ESA WorldCover**
(`esa_worldcover_2021`) are indexed directly from their public sources with
the ODC tools; no preparation script is needed:

```bash
cop-dem-to-dc --product cop_30 --workers 40       # add --bbox <minx,miny,maxx,maxy> to limit the area
esa-wc-to-dc --version=2021                       # --version is required
```

Indexing WorldCover without a bounding box adds 2,651 datasets.

## Deleting a product

To remove a product and its datasets, use the SQL scripts in
[odc-product-delete](https://github.com/opendatacube/datacube-dataset-config/tree/main/odc-product-delete),
then add the product definition again before re-indexing:

```bash
psql -v product_name=<product> -f <script>.sql -h <database-host> <database>
```

## Notes

- Paths inside the notebooks are those of the original workstation and
  must be changed before running.
- The notebooks ran in a Python 3.8 environment with GDAL; no environment
  file was kept for it.

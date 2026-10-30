# SHETRAN: model input preparation and runs

Code used to build the SHETRAN models for the 20 UK validation catchments
(Chapter 4) and the Cauca hydrographic subzones (Chapter 5) from the
Earth-observation inputs held in the Open Data Cube (see [`../odc`](../odc)),
to correct the Cauca precipitation forcing against CHIRPS (Section 3.5,
Appendix A), and to run the models. The model outputs are analysed by the
scripts in `../chapter4_uk_benchmark` and `../chapter5_cauca`.

## Contents

```
preparation/
  uk/      input preparation for the UK catchments
  cauca/   input preparation for the Cauca subzones, plus the CHIRPS
           precipitation correction and its factor files
run/       runs SHETRAN-Prepare and SHETRAN for every catchment
```

`uk/` and `cauca/` hold the same pipeline. The climate, land-cover and soil
scripts differ slightly between the two (regional settings, and the
precipitation correction in the Cauca); the other scripts are identical.
Each folder has its own `config.ini`.

| Script | What it does | Writes (per catchment, in `<field>_<id>/model_input/`) |
|---|---|---|
| `setting_model_inputs.py` | Runs the six scripts below for every catchment in a shapefile, in parallel | |
| `setting_mask_odc.py` | Catchment mask on the 500 m model grid | `_mask.txt` |
| `setting_dem_odc.py` | Mean and minimum elevation per cell (Copernicus GLO-30) | `_dem_mean.txt`, `_dem_min.txt` |
| `setting_land_cover_odc.py` | Most common land-cover class per cell (ESA WorldCover) | `_lc.txt` |
| `setting_lakes_odc.py` | Cells intersecting a lakes layer | `_lakes.txt` |
| `setting_climate_variables_odc.py` | Daily ERA5-Land precipitation, potential evapotranspiration (hPET) and mean temperature, 1980-2020 | `_<variable>_198001_202012.csv`, `_<variable>_map.txt` |
| `setting_soil_properties_odc.py` | Soil profiles from HiHydroSoil v2.0 and GLHYMPS 2.0; the SHETRAN library file | `_subsurface.txt`, `_LibraryFile.xml` |
| `fix_soil_types_xml.py` | Clusters soil types in a LibraryFile.xml that exceeds SHETRAN's soil-type array limit | `_LibraryFile_fixed.xml` |
| `utils.py` | Shared helpers | |

Cauca precipitation correction (`preparation/cauca/`):

| File | What it does |
|---|---|
| `chirps_bysubzone_gee.js` | Google Earth Engine script: monthly CHIRPS per subzone and elevation band, 1990-2020 |
| `compute_chirps_factors_persubzone.py` | CHIRPS / ERA5-Land factor per subzone, elevation band and calendar month |
| `apply_gauge_factors.py` | Applies a subzone's factors to its precipitation input, replacing the earlier Manz et al. (2017) correction |
| `summarise_factors_for_table.py` | Summary by elevation band for the Section 3.5 table |
| `cauca_chirps_by_subzone_band_monthly.csv` | The Earth Engine export used to compute the factors |
| `factors_SZH_<code>.csv` | The factors applied to each of the 36 subzones (the values in Appendix A) |
| `cauca_catchments.csv`, `catchments_crs_info.csv` | Subzone attributes, and the projected CRS used for each catchment |

## Python packages

The preparation and run scripts import `click`, `datacube`, `dicttoxml`,
`geopandas`, `numpy`, `pandas`, `pyproj`, `rasterstats`, `rioxarray`,
`scikit-learn`, `shapely` and `xarray`.

## SHETRAN

The models were run with the SHETRAN executables for Windows
(`SHETRAN.exe`, `SHETRAN-Prepare.exe` and their DLLs); the executable
reports module version 4.2.7. SHETRAN is developed at Newcastle University
and is not redistributed here. On Linux the run script calls the Windows
executables through Wine.

## Running

All preparation scripts are run from the `uk/` or `cauca/` folder, which
must also hold the catchments shapefile and `catchments_crs_info.csv`. They
need access to the Open Data Cube described in `../odc`.

**1. Prepare the model inputs**

```bash
cd preparation/uk          # or preparation/cauca
python setting_model_inputs.py --ctchmnt_path=<catchments shapefile> --unique_field=<ID field>
```

This creates one `<field>_<id>/` folder per catchment. For a catchment where
SHETRAN-Prepare stops with "1001 E OCCHK0 - array-size parameter too small",
reduce the number of soil types:

```bash
python fix_soil_types_xml.py --xml_path=<field>_<id>/model_input/<field>_<id>_LibraryFile.xml --max_soil_types=15000
```

**2. Correct the Cauca precipitation (Cauca only)**

`setting_climate_variables_odc.py` first applies the elevation-band factors
of Manz et al. (2017) from `config.ini`. These were replaced by a
CHIRPS-anchored correction (Section 3.5):

1. Run `chirps_bysubzone_gee.js` in the Earth Engine Code Editor and
   download the CSV it exports (`cauca_chirps_by_subzone_band_monthly.csv`).
2. Compute the factors for every subzone:
   ```bash
   python compute_chirps_factors_persubzone.py --field SZH --gee cauca_chirps_by_subzone_band_monthly.csv
   ```
3. Apply each subzone's factors to its precipitation input (the original
   file is kept as `*.premanz.bak`):
   ```bash
   for f in factors_SZH_*.csv; do
     code=${f#factors_SZH_}; code=${code%.csv}
     python apply_gauge_factors.py --unique_field SZH --unique_value $code --factors $f
   done
   ```
4. Summarise the factors for the Section 3.5 table:
   ```bash
   python summarise_factors_for_table.py
   ```

**3. Run SHETRAN**

From the `shetran/` folder:

```bash
python run/shetran_run_model_inputs_final.py --ctchmnt_path=<folder with the catchment folders> \
    --shetran_path=<folder with the SHETRAN executables, DLLs and helpmessages/> \
    --unique_field=SZH --workers=8
```

Runs start on 1980-01-01 and end on 2020-12-31; 1980-1989 is warm-up and
the analysis period is 1990-2020.

## Not included

- The catchment boundary shapefiles (NRFA catchment boundaries cannot be
  redistributed; the IDEAM subzone boundaries are available from IDEAM).
  See [`../DATA_AVAILABILITY.md`](../DATA_AVAILABILITY.md).
- The SHETRAN executables.
- The model inputs and outputs (several GB per catchment); they are
  regenerated by the steps above.

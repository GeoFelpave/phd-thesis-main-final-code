# -*- coding: utf-8 -*-
"""==============================================================================
Title          :setting_dem_odc.py
Description    :Loads the Copernicus GLO-30 DEM from the Open Data Cube and
               writes the mean and minimum elevation of each 500 m model
               cell.
Author         :Luis FP Velasquez
Date           :2023-07
Version        :1.0
Outputs        :<unique_field>_<id>_dem_mean.txt, <unique_field>_<id>_dem_min.txt
Usage          :normally run by setting_model_inputs.py; on its own:
                python setting_dem_odc.py --unique_field=NRFA --unique_value=<id> --crs_projected=27700
=============================================================================="""
# =============================================================================
# Packages - Libraries
# =============================================================================
from pathlib import Path
import geopandas as gpd
import pandas as pd
import numpy as np
import rasterstats
import rioxarray
import logging
import time
import click

# ODC modules
import datacube

# Custom modules
import utils

# Modules for config.ini
from configparser import ConfigParser
config = ConfigParser()

#############################################################
# FUNCTIONS
#############################################################
def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Set up a simple logger -
    https://engineeringfordatascience.com/posts/python_logging/"""
    log = logging.getLogger(__name__)
    console = logging.StreamHandler()
    log.addHandler(console)
    log.setLevel(level)
    return log

def _odc_load_with_retry(dc, product, lat, lon, max_retries=5, retry_base=10, **kwargs):
    """Call dc.load() with exponential backoff retry for transient S3 errors.

    S3 connection drops appear as RasterioIOError('not recognized as a supported
    file format') because rasterio receives a truncated/empty response and can't
    distinguish it from a genuinely corrupt file. Retrying after a short wait
    resolves the issue in most cases.

    Args:
        dc: datacube.Datacube instance.
        product (str): ODC product name.
        lat (tuple): (min_lat, max_lat) bounding box.
        lon (tuple): (min_lon, max_lon) bounding box.
        max_retries (int): Maximum number of attempts (default 5).
        retry_base (int): Base wait in seconds; doubles each attempt (default 10).
        **kwargs: Any additional arguments passed to dc.load().

    Returns:
        xarray.Dataset loaded from ODC.

    Raises:
        Exception: Re-raises the last exception if all retries are exhausted.
    """
    for attempt in range(1, max_retries + 1):
        try:
            return dc.load(product=product, lat=lat, lon=lon, **kwargs)
        except Exception as exc:
            if attempt < max_retries:
                wait = retry_base * (2 ** (attempt - 1))
                log.warning(
                    f" ODC load attempt {attempt}/{max_retries} failed "
                    f"({type(exc).__name__}: {exc}). Retrying in {wait}s..."
                )
                time.sleep(wait)
            else:
                log.error(
                    f" ODC load failed after {max_retries} attempts. "
                    f"Last error: {exc}"
                )
                raise


def read_odc(dc_product:str, xmn:int, ymn:int, 
             xmx:int, ymx:int):
    
    log.info(f'\n --- \n Reading DEM from ODC\n --- \n')
    
    dc = datacube.Datacube(app="dem_cop")
    buffer = 0.125

    ds = _odc_load_with_retry(dc, dc_product,
                              lat=(ymn - buffer, ymx + buffer),
                              lon=(xmn - buffer, xmx + buffer))

    # Rename longitude/latitude → x/y so rioxarray can find spatial dims.
    # Without this, rasterio emits NotGeoreferencedWarning during warp/to_raster.
    rename_map = {}
    if 'longitude' in ds.dims:
        rename_map['longitude'] = 'x'
    if 'latitude' in ds.dims:
        rename_map['latitude'] = 'y'
    if rename_map:
        ds = ds.rename(rename_map)

    for var in ds.data_vars:
        ds[var].attrs.pop('grid_mapping', None)
        ds[var].encoding.pop('grid_mapping', None)
    ds = ds.rio.write_crs("EPSG:4326")
    ds = ds.rio.set_spatial_dims(x_dim='x', y_dim='y', inplace=True)

    return ds

def dem_catchm_values(wrk_path:str, dc_array, 
                    path_mask:str, df_geo,
                    nd_value):
    
    log.info(f'\n --- \n Assigning DEM values to each grid\n --- \n')
    
    da = dc_array['elevation'].squeeze(drop=False)
    da.attrs.pop('grid_mapping', None)
    da.encoding.pop('grid_mapping', None)

    x_dim = 'x' if 'x' in da.dims else 'longitude'
    y_dim = 'y' if 'y' in da.dims else 'latitude'
    da = da.rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim, inplace=False)
    if da.rio.crs is None:
        da = da.rio.write_crs("EPSG:4326")

    # Pass numpy array + affine directly — no tif write/read cycle.
    affine_transform = da.rio.transform()
    data_array = da.values

    mask_geoms = gpd.read_file(path_mask).geometry.tolist()

    catchm_stats_mean = rasterstats.zonal_stats(mask_geoms,
                                                data_array,
                                                affine=affine_transform,
                                                stats="mean",
                                                all_touched=True,
                                                nodata=nd_value)
    catchm_stats_min  = rasterstats.zonal_stats(mask_geoms,
                                                data_array,
                                                affine=affine_transform,
                                                stats="min",
                                                all_touched=True,
                                                nodata=nd_value)

    elevation_mean = [x['mean'] for x in catchm_stats_mean]
    elevation_min  = [x['min']  for x in catchm_stats_min]

    df_geo['elevation_mean'] = elevation_mean
    df_geo['elevation_min']  = elevation_min

    return df_geo

def _fill_dem_pivot(df_pivot):
    """Fill NaN/inf values in a pivoted DEM DataFrame robustly.

    interpolate(axis=1) + interpolate(axis=0) fills interior gaps along rows
    then columns.  ffill/bfill on both axes handles edge cells that linear
    interpolation cannot reach (no valid neighbour in that direction).
    Any remaining NaN (completely empty catchment — should never happen) is
    filled with 0 as a last resort so astype(int) never raises.

    Args:
        df_pivot (pd.DataFrame): Pivoted elevation table (lat x lon).

    Returns:
        pd.DataFrame: Same shape, no NaN, dtype int.
    """
    # Replace any inf values introduced by bad reprojection with NaN first.
    df = df_pivot.replace([float('inf'), float('-inf')], np.nan)

    # 2-D interpolation: along columns (axis=1) then rows (axis=0).
    df = df.interpolate(method='linear', axis=1, limit_direction='both')
    df = df.interpolate(method='linear', axis=0, limit_direction='both')

    # Forward/back fill sweeps for edge cells that linear interp can't reach.
    df = df.ffill(axis=1).bfill(axis=1)
    df = df.ffill(axis=0).bfill(axis=0)

    # Absolute last resort — should never be hit in practice.
    remaining = df.isna().sum().sum()
    if remaining > 0:
        log.warning(f' {remaining} NaN cell(s) still remain after all fill '
                    f'strategies — setting to 0. Check DEM coverage.')
        df = df.fillna(0)

    return df.round(0).astype(int)


def shetran_dem(df_geo, crs_lcl, wrk_path,
                uid_field, uid_value, grid_step):
    
    log.info(f'\n --- \n Creating SHETRAN DEM map\n --- \n')

    # Cast to int — Click passes crs_projected as a string via subprocess.
    crs_lcl = int(crs_lcl)
    grid_step = int(grid_step)
    
    # Get the centroid for each grid
    grid_bg = df_geo.to_crs(crs_lcl)
    grid_bg['centroid'] = grid_bg['geometry'].centroid

    # Round centroids to the nearest grid step BEFORE converting to int.
    # .astype(int) truncates — e.g. 745724.6 → 745724 and 745725.3 → 745725
    # for two cells that should both be at 746000 in a 1000m grid.
    # This produces duplicate/near-duplicate lat values that make pivot()
    # create a mostly-NaN matrix.  Rounding to grid_step collapses them
    # correctly (e.g. both → 746000) giving a clean rectangular grid.
    grid_bg['lat'] = (grid_bg['centroid'].y / grid_step).round(0).astype(int) * grid_step
    grid_bg['lon'] = (grid_bg['centroid'].x / grid_step).round(0).astype(int) * grid_step

    # Change geopandas to pandas ready to create csv file for the mean and min elevation
    df_grid_mean = pd.DataFrame(grid_bg[['elevation_mean', 'lat', 'lon']].copy())
    df_grid_min  = pd.DataFrame(grid_bg[['elevation_min',  'lat', 'lon']].copy())

    # Aggregate: multiple grid cells can map to the same rounded lat/lon —
    # take the mean so no duplicate index errors reach pivot().
    df_grid_mean = df_grid_mean.groupby(['lat', 'lon'], as_index=False)['elevation_mean'].mean()
    df_grid_min  = df_grid_min.groupby(['lat', 'lon'],  as_index=False)['elevation_min'].mean()

    # Pivot into 2-D grid (lat rows × lon columns) THEN fill NaN.
    df_pivot_mean = df_grid_mean.pivot(index='lat', columns='lon', values='elevation_mean')
    df_pivot_mean = df_pivot_mean.sort_index(ascending=False)
    df_pivot_mean = _fill_dem_pivot(df_pivot_mean)

    df_pivot_min = df_grid_min.pivot(index='lat', columns='lon', values='elevation_min')
    df_pivot_min = df_pivot_min.sort_index(ascending=False)
    df_pivot_min = _fill_dem_pivot(df_pivot_min)
    
    # Creating the text file for min elevation
    utils.shetran_csv_file(wrk_path, f'{uid_field}_{uid_value}_dem_min', df_pivot_min, 'd')
    log.info(f'\n --- \n {uid_field}_{uid_value} min elevation file created\n --- \n')

    utils.shetran_csv_file(wrk_path, f'{uid_field}_{uid_value}_dem_mean', df_pivot_mean, 'd')
    log.info(f'\n --- \n {uid_field}_{uid_value} mean elevation file created\n --- \n')
    
    
    

#############################################################
# Logging to console
#############################################################
# Set log level to info
log = setup_logging()

log.info("\n --- \n Creating SHETRAN DEM file\n --- \n")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("creating catchment mask")
# @click.option("--ctchmnt_path", 
#               default=None, help="Enter the complete path to the catchment shapefile")
@click.option("--unique_field", 
            default='HYBAS_ID', 
            help="Enter the field to be used as unique ids - if using "
                "HydroSHEDS then HYBAS_ID will be used as default")
@click.option("--unique_value", 
            default=None, 
            help="Enter the unique identifier for the catchment")
@click.option("--crs_projected", 
            default=3395, 
            help='''The default value is the EPSG for the Mercator projection''')

def dem_map(unique_field, 
            unique_value,
            crs_projected):
    
    
    # Setting the path to the work environment
    dir_abs = Path(Path().resolve() / f'{unique_field}_{unique_value}')

    # Read config file values
    config.read('config.ini')

    # Setting CRS
    crs_global = config.getint('crs_setting', 'GLB')
    crs_local = crs_projected

    # Grid resolution — needed to round centroids to the correct grid step
    WIDTH = config.getint('res_setting', 'WIDTH')

    # Open Data Cube Product
    dc_data = config.get('dc_product', 'DEM')

    # No data value
    ND = config.getint('res_setting', 'NO_DATA')
    
    # Read shp file to geopandas dataframe
    grid_path = Path(dir_abs / 
                    f'active_data/{unique_field}_{unique_value}_grid_WGS84.shp')
    grid = gpd.read_file(grid_path)

    xmin, ymin, xmax, ymax = grid.total_bounds
    
    # Getting data from ODC
    array_odc = read_odc(dc_data, xmin, ymin, xmax, ymax )
    
    # DEM values for SHETRAN mask
    grid_DEM = dem_catchm_values(dir_abs, array_odc, grid_path, grid, ND)
    
    # Creating final map
    shetran_dem(grid_DEM, crs_local, dir_abs, unique_field, unique_value, WIDTH)
    
    
#############################################################
# PROCESS
#############################################################
if __name__ == "__main__":
    dem_map()
    
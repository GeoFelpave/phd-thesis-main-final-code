# -*- coding: utf-8 -*-
"""==============================================================================
Title          :setting_land_cover_odc.py
Description    :Loads ESA WorldCover from the Open Data Cube and assigns
               each 500 m model cell its most common land-cover class.
Author         :Luis FP Velasquez
Date           :2023-07
Version        :1.0
Outputs        :<unique_field>_<id>_lc.txt
Usage          :normally run by setting_model_inputs.py; on its own:
                python setting_land_cover_odc.py --unique_field=SZH --unique_value=<id> --crs_projected=3116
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
    
    log.info(f'\n --- \n Reading Land Cover from ODC\n --- \n')
    
    dc = datacube.Datacube(app="worldcover")
    buffer = 0.125

    ds = _odc_load_with_retry(dc, dc_product,
                              lat=(ymn - buffer, ymx + buffer),
                              lon=(xmn - buffer, xmx + buffer),
                              time=('2021'))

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

def lc_catchm_values(wrk_path:str, dc_array, 
                    path_mask:str, df_geo, 
                    nd_value):
    
    log.info(f'\n --- \n Assigning Land Cover values to each grid\n --- \n')
    
    da = dc_array['classification'].squeeze(drop=False)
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

    catchm_stats_lc = rasterstats.zonal_stats(mask_geoms, data_array,
                                              affine=affine_transform,
                                              categorical=True, nodata=nd_value)

    # Create a list containing the dictionary key (land cover type) with the Max value for each grid in the catchment
    lc_largest = [max(lc_grid, key=lc_grid.get) for lc_grid in catchm_stats_lc]

    # Add the largest lc to grid geodataframe
    df_geo['lc_largest'] = lc_largest
    
    # Replacing 0 with -9999
    df_geo.loc[df_geo['lc_largest'] == 0, 'lc_largest'] = nd_value
    
    # Replacing with values for xml
    # ESA WorldCover (11 classes) remapped to SHETRAN 6-type Cauca vegetation scheme.
    # Type numbering matches lst_vegdetails in setting_soil_properties_odc.py:
    #   1 = Arable (Crops)       — dominant in Middle Cauca (sugarcane)
    #   2 = Bare Ground
    #   3 = Grass / Paramo       — dominant in Upper Cauca (>3,200m)
    #   4 = Forest               — montane and tropical forest across all zones
    #   5 = Flooded Vegetation   — wetlands and riparian areas, Lower Cauca
    #   6 = Urban
    #
    # ESA 10  = Tree cover (Forest)         → 4 (Forest)
    # ESA 20  = Shrubland                   → 3 (Grass/Paramo — Andean shrubland
    #                                           treated as transitional grassland)
    # ESA 30  = Grassland                   → 3 (Grass/Paramo)
    # ESA 40  = Cropland                    → 1 (Arable)
    # ESA 50  = Built-up                    → 6 (Urban)
    # ESA 60  = Bare / sparse vegetation    → 2 (Bare Ground)
    # ESA 70  = Snow and ice                → 2 (Bare Ground — glacier/snow dynamics
    #                                           handled by SHETRAN degree-day module)
    # ESA 80  = Permanent water bodies      → -9999 (no data / lake mask)
    # ESA 90  = Herbaceous wetland          → 5 (Flooded Vegetation)
    # ESA 95  = Mangroves                   → 5 (Flooded Vegetation — riparian proxy
    #                                           for Lower Cauca)
    # ESA 100 = Moss and lichen             → 3 (Grass/Paramo — paramo proxy
    #                                           for high-altitude moss/lichen cover)
    df_geo = df_geo.replace(
        to_replace = [10, 20, 30, 40, 50, 60, 70,    80, 90, 95, 100],
        value =      [ 4,  3,  3,  1,  6,  2,  2, -9999,  5,  5,   3]
    )
    
    # Delete temp .tif file — no longer needed since we pass array directly
    return df_geo

def shetran_lc(df_geo, crs_lcl, wrk_path,
            uid_field, uid_value, grid_step):
    
    log.info(f'\n --- \n Creating SHETRAN Land Cover map\n --- \n')

    crs_lcl = int(crs_lcl)
    grid_step = int(grid_step)
    
    # Get the centroid for each grid
    grid_bg = df_geo.to_crs(crs_lcl)
    grid_bg['centroid'] = grid_bg['geometry'].centroid

    # Round to nearest grid step — avoids duplicate/split lat/lon values
    # caused by sub-metre float residuals in projected centroid coordinates.
    grid_bg['lat'] = (grid_bg['centroid'].y / grid_step).round(0).astype(int) * grid_step
    grid_bg['lon'] = (grid_bg['centroid'].x / grid_step).round(0).astype(int) * grid_step

    # Change geopandas to pandas ready to create csv file
    df_grid_lc = pd.DataFrame(grid_bg[['lc_largest', 'lat', 'lon']].copy())

    # Aggregate duplicates (take mode — most common LC class per rounded cell).
    df_grid_lc = df_grid_lc.groupby(['lat', 'lon'], as_index=False)['lc_largest'].agg(
        lambda x: x.mode()[0]
    )

    # Pivot then fill NaN at edges.
    df_pivot_lc = df_grid_lc.pivot(index='lat', columns='lon', values='lc_largest')
    df_pivot_lc = df_pivot_lc.replace([float('inf'), float('-inf')], np.nan)
    df_pivot_lc = df_pivot_lc.interpolate(method='linear', axis=1, limit_direction='both')
    df_pivot_lc = df_pivot_lc.interpolate(method='linear', axis=0, limit_direction='both')
    df_pivot_lc = df_pivot_lc.ffill(axis=1).bfill(axis=1)
    df_pivot_lc = df_pivot_lc.ffill(axis=0).bfill(axis=0)
    df_pivot_lc = df_pivot_lc.fillna(0).astype(int)

    # Creating the text file for land cover
    utils.shetran_csv_file(wrk_path, f'{uid_field}_{uid_value}_lc', df_pivot_lc, 'd')
    log.info(f'\n --- \n {uid_field}_{uid_value} Land Cover file created\n --- \n')

    

#############################################################
# Logging to console
#############################################################
# Set log level to info
log = setup_logging()

log.info("\n --- \n Creating SHETRAN Land Cover file\n --- \n")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("creating land cover map")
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

def lc_map(unique_field, 
        unique_value,
        crs_projected):
    
    # Setting the path to the work environment
    dir_abs = Path(Path().resolve() / f'{unique_field}_{unique_value}')

    # Read config file values
    config.read('config.ini')

    # Setting CRS
    crs_global = config.getint('crs_setting', 'GLB')
    crs_local = crs_projected

    # Grid resolution — needed to round centroids to correct grid step
    WIDTH = config.getint('res_setting', 'WIDTH')

    # Open Data Cube Product
    dc_data = config.get('dc_product', 'LC')

    # No data value
    ND = config.getint('res_setting', 'NO_DATA')
    
    # Read shp file to geopandas dataframe
    grid_path = Path(dir_abs / 
                    f'active_data/{unique_field}_{unique_value}_grid_WGS84.shp')
    grid = gpd.read_file(grid_path)

    xmin, ymin, xmax, ymax = grid.total_bounds
    
    # Getting data from ODC
    array_odc = read_odc(dc_data, xmin, ymin, xmax, ymax )
    
    # LC values for SHETRAN mask
    grid_LC = lc_catchm_values(dir_abs, array_odc, grid_path, grid, ND)
    
    # Creating final map
    shetran_lc(grid_LC, crs_local, dir_abs, unique_field, unique_value, WIDTH)
    
    
#############################################################
# PROCESS
#############################################################
if __name__ == "__main__":
    lc_map()
    
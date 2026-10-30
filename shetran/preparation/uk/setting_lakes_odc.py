# -*- coding: utf-8 -*-
"""==============================================================================
Title          :setting_lakes_odc.py
Description    :Writes the SHETRAN lakes map: the 500 m model cells that
               intersect a lakes layer.
Author         :Luis FP Velasquez
Date           :2023-07
Version        :1.0
Outputs        :<unique_field>_<id>_lakes.txt
Usage          :normally run by setting_model_inputs.py; on its own:
                python setting_lakes_odc.py --unique_field=NRFA --unique_value=<id> --crs_projected=27700
=============================================================================="""
# =============================================================================
# Packages - Libraries
# =============================================================================
from pathlib import Path
import geopandas as gpd
import pandas as pd
import numpy as np
import logging
import click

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

def grid_latlon(grid_df, crs_lcl, grid_step):
    crs_lcl = int(crs_lcl)
    grid_step = int(grid_step)

    temp_df = pd.DataFrame()
    temp_df = grid_df.to_crs(crs_lcl)
    temp_df['centroid'] = temp_df['geometry'].centroid

    # Round to nearest grid step — prevents sub-metre float residuals from
    # creating duplicate/split lat-lon values that break pivot().
    temp_df['lat'] = (temp_df['centroid'].y / grid_step).round(0).astype(int) * grid_step
    temp_df['lon'] = (temp_df['centroid'].x / grid_step).round(0).astype(int) * grid_step

    return temp_df


def lakes_catchm_values(df_grid, df_lakes,
                        crs_lcl, nd_value,
                        wrk_path, uid_field,
                        uid_value, grid_step):

    # Intersect grid with lakes to find which grid cells contain lakes.
    grid_lakes = gpd.sjoin(df_grid,
                           df_lakes,
                           how="left",
                           predicate="intersects")

    grid_lakes = grid_lakes.replace(np.nan, '')
    grid_lakes["LAKE_ID"] = np.where(grid_lakes['Hylak_id'] == '', nd_value, 1)

    grid_centroids = grid_latlon(grid_lakes, crs_lcl, grid_step)

    df_grid_lakes = pd.DataFrame(grid_centroids[['LAKE_ID', 'lat', 'lon']].copy())

    # Resolve duplicates: any cell touching a lake → 1, otherwise nd_value.
    df_grid_lakes = df_grid_lakes.groupby(['lat', 'lon'], as_index=False)['LAKE_ID'].max()

    df_pivot_grid_lakes = df_grid_lakes.pivot(index='lat', columns='lon', values='LAKE_ID')
    df_pivot_grid_lakes = df_pivot_grid_lakes.sort_index(ascending=False)

    # Replace inf, then fill all NaN/NA with nd_value (no lake).
    # Use numpy nan rather than pd.NA so fillna() works consistently across
    # pandas versions, then cast to int so np.savetxt fmt='%d' never sees floats.
    df_pivot_grid_lakes = df_pivot_grid_lakes.replace([float('inf'), float('-inf')], np.nan)
    df_pivot_grid_lakes = df_pivot_grid_lakes.ffill(axis=1).bfill(axis=1)
    df_pivot_grid_lakes = df_pivot_grid_lakes.ffill(axis=0).bfill(axis=0)
    df_pivot_grid_lakes = df_pivot_grid_lakes.fillna(nd_value).astype(int)

    utils.shetran_csv_file(wrk_path,
                           f'{uid_field}_{uid_value}_lakes',
                           df_pivot_grid_lakes, 'd')
    log.info(f'\n --- \n {uid_field}_{uid_value} Lake file created\n --- \n')

    

#############################################################
# Logging to console
#############################################################
# Set log level to info
log = setup_logging()

log.info("\n --- \n Creating SHETRAN Lake file\n --- \n")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("creating lakes map")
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

def lakes_map(unique_field,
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
    
    xmin,ymin,xmax,ymax = grid.total_bounds
    bbox = (xmin,ymin,xmax,ymax)
    
    lakes_path = Path(Path().resolve() / 'vector_data/HydroLAKES_polys_v10.shp')
    lakes = gpd.read_file(lakes_path, bbox=bbox)

    lakes_catchm_values(grid, lakes,
                        crs_local, ND,
                        dir_abs, unique_field,
                        unique_value, WIDTH)
    
#############################################################
# PROCESS
#############################################################
if __name__ == "__main__":
    lakes_map()

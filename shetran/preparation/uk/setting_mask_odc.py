# -*- coding: utf-8 -*-
"""==============================================================================
Title          :setting_mask_odc.py
Description    :Rasterises each catchment boundary to the 500 m model grid
               and writes the SHETRAN catchment mask (in-catchment cells 0,
               outside -9999).
Author         :Luis FP Velasquez
Date           :2023-07
Version        :1.0
Outputs        :<unique_field>_<id>/model_input/<unique_field>_<id>_mask.txt
Usage          :normally run by setting_model_inputs.py; on its own:
                python setting_mask_odc.py --ctchmnt_path=<catchments shapefile>
                --unique_field=NRFA --crs_projected=27700
=============================================================================="""
# =============================================================================
# Packages - Libraries
# =============================================================================
import geopandas as gpd
import pandas as pd
# from shapely.geometry import Polygon
from shapely import geometry
import numpy as np
import numbers
from pathlib import Path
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

def _resolve_crs(catchm, path_shp, crs_gbl, crs_lcl):
    """Return the GeoDataFrame with a guaranteed CRS set.

    geopandas can return crs=None even when a valid .prj file exists, because
    some ESRI WKT strings are not recognised by pyproj's EPSG matcher.
    This helper tries strategies in order:

    1. CRS already set by geopandas — use it directly.
    2. A .prj file exists — parse it with pyproj.CRS.from_wkt().
    3. Assign crs_lcl directly — the individual catchment shapefiles are always
       saved in the projected CRS by create_catchm_shp(), so this is safe.
    """
    from pyproj import CRS as ProjCRS

    if catchm.crs is not None:
        return catchm

    prj_path = Path(str(path_shp).replace('.shp', '.prj'))
    if prj_path.exists():
        try:
            prj_crs = ProjCRS.from_wkt(prj_path.read_text())
            log.info(
                f'\n --- \n CRS read from .prj: {prj_crs.name} '
                f'(authority={prj_crs.to_authority()})\n --- \n'
            )
            catchm = catchm.set_crs(prj_crs)
            return catchm
        except Exception as e:
            log.warning(f'\n --- \n Could not parse .prj ({e}).\n --- \n')

    # Final fallback: the individual catchment shapefiles are created by
    # create_catchm_shp() which always projects to crs_lcl, so assign it
    # directly rather than guessing crs_gbl.
    log.warning(
        f'\n --- \n Could not determine CRS from file. '
        f'Assigning crs_lcl=EPSG:{crs_lcl} directly.\n --- \n'
    )
    catchm = catchm.set_crs(epsg=crs_lcl)
    return catchm


def fishnet(path_shp:str,crs_gbl:int,crs_lcl:int,
            wdth:int, hght:int):

    # Always work with plain ints so epsg= never receives a string.
    # Click passes --crs_projected as a string when called via subprocess,
    # which silently breaks geopandas/pyproj in some versions and leaves
    # coordinates in degrees — causing the while-loop to hang.
    crs_gbl = int(crs_gbl)
    crs_lcl = int(crs_lcl)
    wdth    = int(wdth)

    # Read shp file to geopandas dataframe
    catchm = gpd.read_file(Path(path_shp))

    # Resolve CRS — handles None even when a valid .prj exists.
    catchm = _resolve_crs(catchm, path_shp, crs_gbl, crs_lcl)

    # Reproject only if needed (skip if already in the target CRS).
    from pyproj import CRS as ProjCRS
    target_crs = ProjCRS.from_epsg(crs_lcl)
    if not catchm.crs.equals(target_crs):
        log.info(f' Reprojecting from {catchm.crs.to_authority()} to EPSG:{crs_lcl}')
        catchm = catchm.to_crs(epsg=crs_lcl)
    else:
        log.info(f' Shapefile is already in EPSG:{crs_lcl} — skipping reprojection.')

    # Get the bbox for the projected polygon
    xmin, ymin, xmax, ymax = catchm.total_bounds

    # Sanity-check: width must be much smaller than the bbox extent,
    # otherwise the while-loop will hang for a very long time.
    x_extent = xmax - xmin
    y_extent = ymax - ymin
    estimated_cells = (x_extent / wdth) * (y_extent / wdth)
    log.info(
        f'\n --- \n Fishnet bbox (EPSG:{crs_lcl}): '
        f'x=[{xmin:.1f}, {xmax:.1f}] y=[{ymin:.1f}, {ymax:.1f}] '
        f'width={wdth}  estimated cells={estimated_cells:.0f}\n --- \n'
    )
    if estimated_cells > 1_000_000:
        raise ValueError(
            f'Fishnet would generate ~{estimated_cells:.0f} cells '
            f'(bbox {x_extent:.1f} x {y_extent:.1f}, width={wdth}). '
            f'This is almost certainly a units mismatch — WIDTH in config.ini '
            f'is in the units of EPSG:{crs_lcl}. '
            f'For British National Grid (metres) a typical value is 1000.'
        )

    # Build the fishnet
    geom_array = []
    x, y = xmin, ymin
    while y <= ymax:
        while x <= xmax:
            geom = geometry.Polygon(
                [(x, y), (x, y + wdth), (x + wdth, y + wdth), (x + wdth, y), (x, y)]
            )
            geom_array.append(geom)
            x += wdth
        x = xmin
        y += wdth

    log.info(f'\n --- \n The grid mask has been generated as a list of values\n --- \n')
    return geom_array

def shetran_fishnet(py_fishnet:str,crs_gbl:int, crs_lcl:int,
                    path_shp:str,nd_value:int, wrk_path:str,
                    uid_field:str, wdth:int, hght:int):

    # Ensure all CRS values are plain ints (same reason as in fishnet()).
    crs_gbl = int(crs_gbl)
    crs_lcl = int(crs_lcl)

    # Create grid as geopandas dataframe
    grid = gpd.GeoDataFrame({'geometry':py_fishnet})
    grid.set_crs(epsg=crs_lcl, inplace=True)
    
    # Read shp file to geopandas dataframe
    catchm = gpd.read_file(Path(path_shp))

    # Resolve CRS using the same helper as fishnet() — handles the case where
    # geopandas returns None even though a valid .prj file exists.
    catchm = _resolve_crs(catchm, path_shp, crs_gbl, crs_lcl)

    # Reproject only if needed.
    from pyproj import CRS as ProjCRS
    target_crs = ProjCRS.from_epsg(crs_lcl)
    if not catchm.crs.equals(target_crs):
        catchm = catchm.to_crs(epsg=crs_lcl)
    else:
        log.info(f' shetran_fishnet: already in EPSG:{crs_lcl} — skipping reprojection.')
    
    # Get uid for the unique field
    '''there needs to be only one value'''
    if len(catchm[uid_field].to_list()) == 1:
        uid_value = catchm[uid_field].values[0]
    else:
        log.info('There is an error in you catchment '/
                'the data has two uid for this catchment')

    # Intersect grid with catchment to add SHETRAN ID
    # 1. only get grids that intersect the cathcment
    result = gpd.overlay(catchm,grid, how='intersection', keep_geom_type=False)
    # 2. add area column
    result['area'] =result.apply(lambda row: row.geometry.area,axis=1)
    # 3. only keep grid where the intersected area is at least 50%
    result = result[result['area'] >= (wdth * hght)/2]
    
    # Intersect main grid with grid inside catchment
    intersection = gpd.sjoin(grid, result, how="left", predicate="contains")
    
    # Only keep the columns needed
    intersect_final = intersection[[uid_field, 'geometry']].copy()

    # Assing SHETRAN ID if value is True
    intersect_final["SHETRAN_ID"] = np.where(intersect_final[uid_field].notnull(), 0, nd_value)

    # Save grid file as shp file - this will be an input on other scripts
    # add CRS before saving
    grid_wgs84 = intersect_final.copy()
    # Change CRS to EPSG: 4326
    grid_wgs84 = intersect_final.to_crs(crs_gbl)

    # Save WGS84 grid for other processes
    grid_filename = f'active_data/{uid_field}_{uid_value}_grid_WGS84.shp'
    grid_wgs84.to_file(Path(wrk_path / f'{grid_filename}'))

    # Get the centroid for each grid — round to nearest grid step to avoid
    # sub-metre float residuals creating duplicate/split lat-lon values.
    intersect_final['centroid'] = intersect_final['geometry'].centroid
    intersect_final['lat'] = (intersect_final['centroid'].y / wdth).round(0).astype(int) * wdth
    intersect_final['lon'] = (intersect_final['centroid'].x / wdth).round(0).astype(int) * wdth

    # Change geopandas to pandas ready to create csv file
    df_grid = pd.DataFrame(intersect_final[['SHETRAN_ID', 'lat', 'lon']].copy())

    # Aggregate duplicates before pivot — multiple fishnet cells can round to
    # the same lat/lon; take max so active cells (0) beat nodata (-9999).
    df_grid = df_grid.groupby(['lat', 'lon'], as_index=False)['SHETRAN_ID'].max()

    # Pivot into 2-D grid (lat rows × lon columns).
    df_pivot = df_grid.pivot(index='lat', columns='lon', values='SHETRAN_ID')
    df_pivot = df_pivot.sort_index(ascending=False)

    # Fill any NaN at grid edges after pivoting — irregular catchment shapes
    # (like catchment 85001) leave edge cells as NaN which np.savetxt %d
    # cannot handle. Fill with nd_value (nodata = not part of catchment).
    df_pivot = df_pivot.replace([float('inf'), float('-inf')], np.nan)
    df_pivot = df_pivot.ffill(axis=1).bfill(axis=1)
    df_pivot = df_pivot.ffill(axis=0).bfill(axis=0)
    df_pivot = df_pivot.fillna(nd_value).astype(int)

    # Creating the text file for mask
    utils.shetran_csv_file(wrk_path, f'{uid_field}_{uid_value}_mask', df_pivot, 'd')
    
    log.info(f"\n --- \n The grid mask has been created\n")
    return intersect_final
    

#############################################################
# Logging to console
#############################################################
# Set log level to info
log = setup_logging()

log.info("\n --- \n Creating catchment mask\n --- \n")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("creating catchment mask")
@click.option("--ctchmnt_path", 
            default=None, help="Enter the complete path to the catchment shapefile")
@click.option("--unique_field", 
            default='HYBAS_ID', 
            help="Enter the field to be used as unique ids - if using "
                "HydroSHEDS then HYBAS_ID will be used as default")
@click.option("--crs_projected", 
            default=3395, 
            help='''The default value is the EPSG for the Mercator projection''')

def masking(ctchmnt_path,
            unique_field,
            crs_projected):
    
    # Setting the path to the work environment
    dir_abs = Path(ctchmnt_path).resolve().parent.parent
    
    # Read config file values
    config.read('config.ini')
    
    # grid resolution setting
    WIDTH = config.getint('res_setting', 'WIDTH')
    HEIGHT = config.getint('res_setting', 'HEIGHT')

    # Setting CRS — cast to int explicitly: when called via subprocess the
    # Click option arrives as a string even though type=int is declared,
    # which causes silent projection failures in some geopandas/pyproj versions.
    crs_global = config.getint('crs_setting', 'GLB')
    crs_local = int(crs_projected)
    
    log.info(f'this is the local crs {crs_local}')

    # No data value
    ND = config.getint('res_setting', 'NO_DATA')
    
    fishnet_py = fishnet(ctchmnt_path,crs_global,
                        crs_local,WIDTH, HEIGHT)
    
    shetran_fishnet(fishnet_py,crs_global, crs_local,
                    ctchmnt_path,ND, dir_abs, unique_field,
                    WIDTH, HEIGHT)
    
#############################################################
# PROCESS
#############################################################
if __name__ == "__main__":
    masking()
    
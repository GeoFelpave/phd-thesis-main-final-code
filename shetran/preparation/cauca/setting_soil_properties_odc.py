# -*- coding: utf-8 -*-
"""==============================================================================
Title          :setting_soil_properties_odc.py
Description    :Loads the HiHydroSoil v2.0 van Genuchten parameters (six
               depths) and the GLHYMPS permeability from the Open Data Cube,
               builds a soil profile for each model cell, and writes the
               subsurface map and the SHETRAN LibraryFile.xml with the soil
               property and soil detail blocks.
Author         :Luis FP Velasquez
Date           :2023-07
Version        :1.1
Outputs        :<unique_field>_<id>_subsurface.txt,
               <unique_field>_<id>_LibraryFile.xml
Usage          :normally run by setting_model_inputs.py; on its own:
                python setting_soil_properties_odc.py --unique_field=SZH --unique_value=<id> --crs_projected=3116
Notes          :v1.1 - the soil-product loads run in parallel
               (ThreadPoolExecutor); each product writes its own temporary
               file.
=============================================================================="""
# =============================================================================
# Packages - Libraries
# =============================================================================
from pathlib import Path
import geopandas as gpd
import pandas as pd
import rasterstats
import rioxarray
import numpy as np
import logging
import time
import click
from concurrent.futures import ThreadPoolExecutor, as_completed

# XML libraries
from dicttoxml import dicttoxml
import xml.etree.ElementTree as ET
# from dict2xml import dict2xml
from xml.dom.minidom import parseString

# ODC modules
import datacube

# Custom modules
import utils

# Modules for config.ini
from configparser import ConfigParser
config = ConfigParser()

# Disable scientific notation in Pandas - globally
pd.set_option('display.float_format', lambda x: '%.9f' % x)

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


def read_odc(dc_product:str, xmn:int, 
            ymn:int, xmx:int, ymx:int):
    
    log.info(f'\n --- \n Reading {dc_product} from ODC\n --- \n')
    
    dc = datacube.Datacube(app="hihydrosoil")
    buffer = 0.125

    ds = _odc_load_with_retry(dc, dc_product,
                              lat=(ymn - buffer, ymx + buffer),
                              lon=(xmn - buffer, xmx + buffer))

    # ODC may load with 'longitude'/'latitude' dim names; rioxarray needs 'x'/'y'.
    # Without renaming, rasterio emits NotGeoreferencedWarning during any warp
    # step (including to_raster) and uses the identity matrix, giving wrong stats.
    rename_map = {}
    if 'longitude' in ds.dims:
        rename_map['longitude'] = 'x'
    if 'latitude' in ds.dims:
        rename_map['latitude'] = 'y'
    if rename_map:
        ds = ds.rename(rename_map)

    # Strip grid_mapping conflict then write CRS and set spatial dims explicitly.
    for var in ds.data_vars:
        ds[var].attrs.pop('grid_mapping', None)
        ds[var].encoding.pop('grid_mapping', None)
    ds = ds.rio.write_crs("EPSG:4326")
    ds = ds.rio.set_spatial_dims(x_dim='x', y_dim='y', inplace=True)

    return ds

def soil_catchm_values(file_name, dc_array, 
                    df_mask, soil_var, 
                    wrk_path, soil_depth, 
                    nd_value, uid_field, uid_value):
    
    mask_path = Path(wrk_path / 
                    f'active_data/{uid_field}_{uid_value}_grid_WGS84.shp')

    da = dc_array[soil_var]
    da = da.squeeze(drop=False)

    da.attrs.pop('grid_mapping', None)
    da.encoding.pop('grid_mapping', None)

    x_dim = 'x' if 'x' in da.dims else 'longitude'
    y_dim = 'y' if 'y' in da.dims else 'latitude'
    da = da.rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim, inplace=False)
    if da.rio.crs is None:
        da = da.rio.write_crs("EPSG:4326")

    # Pass numpy array + affine directly to rasterstats — no tif write/read.
    # This eliminates the NotGeoreferencedWarning from rasterio features.rasterize
    # which occurs because rasterio cannot reliably read back the CRS/transform
    # from tifs written by rioxarray in all versions.
    affine_transform = da.rio.transform()
    data_array = da.values  # 2-D numpy array

    mask_geoms = gpd.read_file(mask_path).geometry.tolist()

    soil_stats = rasterstats.zonal_stats(
        mask_geoms,
        data_array,
        affine=affine_transform,
        stats="mean",
        all_touched=True,
        nodata=nd_value
    )

    prop_mean = [x['mean'] for x in soil_stats]

    df_mask['property_value'] = prop_mean
    
    if soil_depth != '200_2000cm':
        df_mask['property_value'] = df_mask['property_value'] * 0.0001
    else:
        # GLHYMPS logKferr conversion to m/day.
        # logKferr values close to -∞ produce Ksat ≈ 0, creating a completely
        # impermeable geology layer that traps water in the subsurface and
        # causes severe peak flow underestimation. Apply a minimum floor of
        # 0.001 m/day (~1e-8 m/s) representing very low but non-zero bedrock
        # permeability — physically realistic for any geological material.
        KSAT_GEOLOGY_MIN = 0.001  # m/day — slow bedrock permeability floor
        df_mask['property_value'] = (10**(df_mask['property_value'] / 100)) * 10000000
        df_mask['property_value'] = df_mask['property_value'].clip(lower=KSAT_GEOLOGY_MIN)

    return df_mask



def soil_catchm_dataframe(soil_grid_df, crs_lcl, soil_var, soil_depth, grid_step):
    crs_lcl = int(crs_lcl)
    grid_step = int(grid_step)

    temp_df = pd.DataFrame()
    temp_df = soil_grid_df.to_crs(crs_lcl)
    temp_df['centroid'] = temp_df['geometry'].centroid

    # Round to nearest grid step — prevents sub-metre float residuals from
    # creating duplicate lat/lon values that break downstream pivot operations.
    temp_df['lat'] = (temp_df['centroid'].y / grid_step).round(0).astype(int) * grid_step
    temp_df['lon'] = (temp_df['centroid'].x / grid_step).round(0).astype(int) * grid_step

    df_grid_soil = pd.DataFrame(temp_df[['lat', 
                                    'lon', 
                                    'SHETRAN_ID', 
                                    'property_value']].copy())
    
    # fill any possible NaN using linear interpolation
    df_grid_soil['property_value'] = df_grid_soil['property_value'].interpolate(limit_direction='both')
    
    # add the soil depth for reference
    df_grid_soil['soil_depth'] = soil_depth
    
    # add the soil property name for reference
    df_grid_soil['property_name'] = soil_var
    
    return df_grid_soil

def soil_properties(product_name,
                    xmn, ymn, xmx, ymx,
                    df_mask, wrk_path, 
                    nd_value, crs_lcl,
                    uid_field, uid_value,
                    grid_step):
    
    var_name = product_name.split("_")[1]
    depth = '_'.join(product_name.split("_")[2:])

    # ODC data
    array_odc = read_odc(product_name, xmn, ymn, xmx, ymx)

    # Hihydrosoil values for SHETRAN mask
    df_properties = soil_catchm_values(product_name, 
                                    array_odc, 
                                    df_mask, 
                                    var_name,
                                    wrk_path, 
                                    depth, 
                                    nd_value,
                                    uid_field, 
                                    uid_value)
    
    # set var name if doing geology
    if product_name == 'ghlymps_logKferr_200_2000cm':
        var_name = 'Ksat'
        
    df_soil = soil_catchm_dataframe(df_properties, 
                                crs_lcl,
                                var_name, 
                                depth,
                                grid_step)
    
    return df_soil
    
def geology(product_name, xmn, ymn, 
            xmx, ymx,
            df_mask, wrk_path, 
            nd_value, crs_lcl, 
            lst_dataframes,
            uid_field, uid_value):
    
    df_properties = pd.DataFrame()
    df_soil = pd.DataFrame()

    # Set variables
    value = product_name
    
    df_geology = soil_properties(value, xmn, 
                                ymn, xmx, 
                                ymx,df_mask, 
                                wrk_path, nd_value, 
                                crs_lcl,uid_field, 
                                uid_value)

    # Add data to the list of dataframes
    lst_dataframes.append(df_geology)

    # Create dataframe for other properties at the same depth
    prop_lst = ['ALFA','N','WCres','WCsat']
    prop_values = [0.01,5.0,0.2,0.3]

    for count, value in enumerate(prop_lst):
        # copy the Ksat dataframe to create the other
        # this only works because the soil properties are constant across grids
        df_temp = pd.DataFrame() # create clear df for each loop iteration
        df_temp = df_geology.copy()
        
        # Replace values in dataframe
        df_temp['property_value'] = prop_values[count]
        df_temp['property_name'] = value
        
        # add data to the list of dataframes 
        lst_dataframes.append(df_temp)
    
    log.info("\n --- \n Geology layer has been created\n --- \n")
    return lst_dataframes

def soil_column(lst_dataframes):
    log.info("\n --- \n Creating data for the soil column\n --- \n")
    
    # combine all dataframe
    df_soil_all = pd.concat(lst_dataframes)
    df_soil_all = df_soil_all.reset_index()
    
    # Round values before contiuing with process
    df_soil_all['property_value'] = df_soil_all['property_value'].round(4)
    
    # Pivot table - soil properties as columns
    pivoted = df_soil_all.pivot(index=['lat','lon', 'soil_depth', 'SHETRAN_ID'], 
                                columns='property_name', 
                                values='property_value').reset_index()
    
    # Order pivot table
    pivoted_order = pivoted.copy()
    pivoted_order = pivoted_order.sort_values(by=['lat', 'lon', 'soil_depth'])


    ## Create the depth column
    layer_order = [1, 2, 3, 4, 5, 6, 7]
    depth_conditions = [
        pivoted_order['soil_depth'] == '0_5cm', 
        pivoted_order['soil_depth'] == '5_15cm',
        pivoted_order['soil_depth'] == '15_30cm',
        pivoted_order['soil_depth'] == '30_60cm',
        pivoted_order['soil_depth'] == '60_100cm',
        pivoted_order['soil_depth'] == '100_200cm',
        pivoted_order['soil_depth'] == '200_2000cm'
        ]

    # Adding the soil depth column
    pivoted_order['layer_order'] = np.select(depth_conditions, layer_order)

    # Sort by category and soil layer
    pivoted_order = pivoted_order.sort_values(by=['lat', 'lon', 'layer_order'])
    pivoted_order.reset_index(drop=True, inplace=True)

    # Drop unnecessary columns
    pivoted_order = pivoted_order.drop('layer_order', axis=1)
    
    # Set of columns needed
    lst_cols =['lat', 'lon', 'ALFA', 'Ksat', 'N', 'WCres', 'WCsat', 'soil_depth', 'SHETRAN_ID'] 

    # Copy dataframe to avoid any error or crashes
    df_soils_types = pivoted_order[lst_cols].copy().reset_index(drop=True)

    # Create list of soil types ID
    # This create the list without comparing. 
    # The comparison between soil properties will happen at latter stage
    lst_soil_type = []
    for i in range(0, len(df_soils_types)):
        # lst_soil_type.append(f'st_{str(i).zfill(5)}')
        lst_soil_type.append(i+1)
        
    # Sort by category and soil layer
    # df_soils_types = df_soils_types.sort_values(by=['soil_depth'])

    # Add list to dataframe
    df_soils_types['soil_type_ID'] = lst_soil_type

    # Add soil category column
    df_soils_types['soil_category_ID'] = np.nan

    # df_soils_types.sort_index()

    return df_soils_types

def soil_type_categ(df_soilColumn):
    log.info("\n --- \n Defining soil type and category using the soil column information\n --- \n")
    
    df_soils_types_final = df_soilColumn.copy()

    # Soil characteristic columns — these define whether two cells have the
    # same soil type. ALL properties across ALL layers must match.
    lst_cols_charact = ['ALFA', 'Ksat', 'N', 'WCres', 'WCsat']

    # Build a complete soil profile fingerprint per grid cell (lat, lon).
    # Two cells share a soil type only if EVERY property at EVERY depth layer
    # is identical. The old code used df.isin(list) which checks whether each
    # value appears ANYWHERE in the list — not column-by-column equality —
    # causing cells with different Ksat/WCsat to be assigned the same soil type.

    # Step 1: For each (lat, lon) group, concatenate all layer property values
    # into a single tuple that represents the full soil profile.
    profile_cols = lst_cols_charact + ['soil_depth']
    df_profile = df_soils_types_final.groupby(['lat', 'lon']).apply(
        lambda g: tuple(g.sort_values('soil_depth')[profile_cols].values.flatten())
    ).reset_index()
    df_profile.columns = ['lat', 'lon', 'profile_fingerprint']

    # Step 2: Assign a soil_type_ID — identical fingerprints get the same ID.
    unique_profiles = {fp: i+1 for i, fp in enumerate(df_profile['profile_fingerprint'].unique())}
    df_profile['soil_type_ID'] = df_profile['profile_fingerprint'].map(unique_profiles)

    # Step 3: Map soil_type_ID back to df_soils_types_final via (lat, lon).
    df_soils_types_final = df_soils_types_final.merge(
        df_profile[['lat', 'lon', 'soil_type_ID']],
        on=['lat', 'lon'],
        how='left',
        suffixes=('_old', '')
    )
    if 'soil_type_ID_old' in df_soils_types_final.columns:
        df_soils_types_final = df_soils_types_final.drop(columns=['soil_type_ID_old'])

    # Step 4: Assign soil_category_ID — one category per unique (lat, lon) grid cell.
    # All layers of the same grid cell share the same category ID.
    latlon_to_cat = {}
    cnt_cat = 1
    for _, row in df_soils_types_final[['lat', 'lon']].drop_duplicates().iterrows():
        key = (row['lat'], row['lon'])
        if key not in latlon_to_cat:
            latlon_to_cat[key] = cnt_cat
            cnt_cat += 1

    df_soils_types_final['soil_category_ID'] = df_soils_types_final.apply(
        lambda r: latlon_to_cat[(r['lat'], r['lon'])], axis=1
    ).astype(int)

    n_types = df_soils_types_final['soil_type_ID'].nunique()
    n_cats  = df_soils_types_final['soil_category_ID'].nunique()
    log.info(f"\n --- \n {n_types} unique soil type(s), {n_cats} grid cell(s) "
             f"with soil category assigned\n --- \n")

    return df_soils_types_final

def project_file(df_soil_types_category, wrk_path,
                uid_field, uid_value,
                start_date, end_date):
    
    log.info("\n --- \n Creating final project file\n")
    
    df_xml_v1 = df_soil_types_category.copy()

    ## 1. Create the depth column
    # Layer 7 (geology/bedrock from GLHYMPS) is kept at 20.0m depth — this is
    # correct and consistent with calibrated SHETRAN models. The original bug
    # was NOT the depth but the zero Ksat. With Ksat >= 0.001 m/day (applied
    # in soil_catchm_values), the 20m layer now drains slowly rather than
    # acting as a completely impermeable sealed tank.
    depth_values = [0.05, 0.15, 0.30, 0.60, 1.00, 2.00, 20.00]
    layer_values = [1, 2, 3, 4, 5, 6, 7]
    depth_conditions = [
        df_xml_v1['soil_depth'] == '0_5cm', 
        df_xml_v1['soil_depth'] == '5_15cm',
        df_xml_v1['soil_depth'] == '15_30cm',
        df_xml_v1['soil_depth'] == '30_60cm',
        df_xml_v1['soil_depth'] == '60_100cm',
        df_xml_v1['soil_depth'] == '100_200cm',
        df_xml_v1['soil_depth'] == '200_2000cm'
        ]

    # 2. Adding the soil depth column
    df_xml_v1['soil_depth_meters'] = np.select(depth_conditions, depth_values)

    # 3. Adding the layer value column
    df_xml_v1['soil_layer'] = np.select(depth_conditions, layer_values)

    # 4. Add soil number column based on the index
    df_xml_v1['soil_number'] = df_xml_v1.index.values + 1

    # Assign per-layer soil type IDs for VS08.
    # VS08 requires each layer to have its own soil type number so SHETRAN
    # applies the correct hydraulic properties at each depth. The old code used
    # the grid-cell-level soil_type_ID (same for all 7 layers of a cell), which
    # caused VS08 to show '1 1 1 1 1 1 1' — applying type 1 properties
    # (Ksat ~19.7 m/day) to all depths including the geology layer.
    # The correct format is '7 6 5 4 3 2 1' — each layer has a unique type ID.
    # Per-layer type: type_id = (soil_type_ID - 1) * n_layers + layer_number
    n_layers = 7
    df_xml_v1['soil_type_layer_ID'] = (
        (df_xml_v1['soil_type_ID'] - 1) * n_layers + df_xml_v1['soil_layer']
    ).astype(int)

    # 5. Create soil properties column ready for xml — use per-layer soil type
    lst_soil_properties = ['soil_number', 'soil_type_layer_ID',
                        'WCsat', 'WCres', 'Ksat',
                        'ALFA','N']

    # 6. Create soil details column ready for xml — use per-layer soil type
    lst_soil_details = ['soil_category_ID', 'soil_layer',
                        'soil_type_layer_ID', 'soil_depth_meters']

    # 7. Create Soil Property and Detail columns
    df_xml_v1['SoilProperty'] = df_xml_v1[lst_soil_properties].values.tolist()
    df_xml_v1['SoilDetail'] = df_xml_v1[lst_soil_details].values.tolist()

    # 8. Sort by category and soil layer
    df_xml_v1 = df_xml_v1.sort_values(by=['soil_category_ID', 'soil_layer'])
    
    # 9. Change soil property and soil detail to list
    '''Changing the column to list generates a list of lists. 
    Before converting to XML it is necessary to change each 
    list to a single string element separated by a comma.
    The final output should be a list where each element is 
    the list of soil properties as a string. It should go 
    from a list of lists to a simple list of elements'''

    lst_soilProp_header = config.get('xml', 'soilProp_header').split(',')
    lst_soilDet_header = config.get('xml', 'soilDet_header').split(',')

    # 10. Soil Property to list of list
    lst_soilPrprty_xml = list(df_xml_v1.SoilProperty)

    # 11. Changing to list of list ready for dicitonary
    for i, lst_item in enumerate(lst_soilPrprty_xml):
        lst_soilPrprty_xml[i] = ", ".join([str(item) for item in lst_item])

    # 12. Soil Detail to list of list
    lst_soilDetail_xml = list(df_xml_v1.SoilDetail)

    # 13. Changing to list of list ready for dicitonary
    for i, lst_item in enumerate(lst_soilDetail_xml):
        lst_soilDetail_xml[i] = ", ".join([str(item) for item in lst_item])

    # 14. Add header to the list of soil properties
    lst_soilPrprty_xml = [", ".join([str(item) for item in lst_soilProp_header])] + lst_soilPrprty_xml

    # 15. Add header to the list of soil details
    lst_soilDetail_xml = [", ".join([str(item) for item in lst_soilDet_header])] + lst_soilDetail_xml
    
    # 16. Create dicts ready for XML
    # Dict flie tags
    dict_tags = {
        'ProjectFile':f'{uid_field}_{uid_value}_LibraryFile',
        'CatchmentName':f'{uid_field}_{uid_value}',
        'DEMMeanFileName':f'{uid_field}_{uid_value}_dem_mean.txt',
        'DEMminFileName':f'{uid_field}_{uid_value}_dem_min.txt',
        'MaskFileName':f'{uid_field}_{uid_value}_mask.txt',
        'VegMap':f'{uid_field}_{uid_value}_lc.txt',
        'SoilMap':f'{uid_field}_{uid_value}_subsurface.txt',
        'LakeMap':f'{uid_field}_{uid_value}_lakes.txt',
        'PrecipMap':f'{uid_field}_{uid_value}_total_precipitation_map.txt',
        'PeMap':f'{uid_field}_{uid_value}_potential_evapotranspiration_map.txt'
    }

    # Vegetation details
    '''This will need to be reviewed and coded rather than having it hard coded into the script'''
    # lst_vegdetails = [
    #     'VegetationTypeNumber, VegetationType,'\
    #     'CanopyStorageCapacity, LeafAreaIndex,'\
    #     'MaximumRootingDepth, AE/PEatFieldCapacity,'
    #     'StricklerCoefficient',
    #     '1, Arable, 1.5, 1, 0.8, 0.6, 2.5',
    #     '2, BareGround, 0, 0, 0.1, 0.4, 3.0',
    #     '3, Grass, 1.5, 1, 1.0, 0.6, 0.5',
    #     '4, Forest, 5, 1, 1.8, 1.0, 1.0',
    #     '5, FloodedVegetation, 0, 0, 0.1, 0.4, 3.0',
    #     '6, Urban, 0.3, 0.3, 0.5, 0.4, 5.0'
    # ]
    # Cauca vegetation parameters — 6-type tropical/Andean scheme.
    # Values adopted from literature ranges documented in thesis
    # Table tab:cauca_veg_adopted (Section 3.5.2), using a dominant
    # land cover per zone rationale consistent with the uncalibrated
    # open-everything philosophy of this research.
    #
    # Type mapping must match setting_land_cover_odc.py ESA remapping:
    #   1 = Arable (Crops)       — Middle Cauca dominant (sugarcane)
    #   2 = Bare Ground
    #   3 = Grass / Paramo       — Upper Cauca dominant (>3,200m)
    #   4 = Forest               — montane/tropical, all zones
    #   5 = Flooded Vegetation   — Lower Cauca wetlands/riparian
    #   6 = Urban
    lst_vegdetails = [
        'VegetationTypeNumber, VegetationType,'
        'CanopyStorageCapacity, LeafAreaIndex,'
        'MaximumRootingDepth, AE/PEatFieldCapacity,'
        'StricklerCoefficient',
        '1, Arable,            0.5, 3.0, 1.5, 0.33, 32',
        '2, BareGround,        0.0, 0.0, 0.1, 0.13, 22',
        '3, GrassParamo,       1.0, 2.0, 0.9, 0.65, 27',
        '4, Forest,            2.8, 5.0, 3.7, 0.43, 15',
        '5, FloodedVegetation, 1.3, 5.0, 0.3, 0.73, 13',
        '6, Urban,             0.2, 0.6, 0.3, 0.13, 60',
    ]

    tp_file_name = f'{uid_field}_{uid_value}_total_precipitation_{start_date.split("-")[0]}'\
        f'{start_date.split("-")[1]}_{end_date.split("-")[0]}{end_date.split("-")[1]}'
        
    pe_file_name = f'{uid_field}_{uid_value}_potential_evapotranspiration_{start_date.split("-")[0]}'\
    f'{start_date.split("-")[1]}_{end_date.split("-")[0]}{end_date.split("-")[1]}'
    
    ## Settign name for temp files in XML 
    # tmax_file_name = f'{uid_field}_{uid_value}_2m_temperature_max_{start_date.split("-")[0]}'\
    # f'{start_date.split("-")[1]}_{end_date.split("-")[0]}{end_date.split("-")[1]}'
    
    # tmin_file_name = f'{uid_field}_{uid_value}_2m_temperature_min_{start_date.split("-")[0]}'\
    # f'{start_date.split("-")[1]}_{end_date.split("-")[0]}{end_date.split("-")[1]}'
    
    tmean_file_name = f'{uid_field}_{uid_value}_2m_temperature_mean_{start_date.split("-")[0]}'\
    f'{start_date.split("-")[1]}_{end_date.split("-")[0]}{end_date.split("-")[1]}'
    
    # ensuring the date is correct in the xml file
    """Shetran needs the n day + 1 for the end of the simulation"""
    
    
    #################################
    # This step below needs reviewing
    #################################
    end_d = end_date.split("-")[2]
    end_m = end_date.split("-")[1]
    end_y = end_date.split("-")[0]
    
    # if end_d == '31' and end_m == '12':
    #     end_d = 1
    #     end_m = 1
    #     end_y = int(end_y) + 1
    # else:
    #     end_d = int(end_d) + 1
    #     end_m = int(end_m) + 1
    #################################
    ################################# 
     
    end_dict_tags = {
        'InitialConditions':'0',
        'PrecipitationTimeSeriesData':f'{tp_file_name}.csv',
        'PrecipitationTimeStep':24,
        'EvaporationTimeSeriesData':f'{pe_file_name}.csv',
        'EvaporationTimeStep':24,
        # 'MaxTempTimeSeriesData':f'{tmax_file_name}.csv',
        # 'MinTempTimeSeriesData':f'{tmin_file_name}.csv',
        'MaxTempTimeSeriesData':f'{tmean_file_name}.csv',
        'MinTempTimeSeriesData':f'{tmean_file_name}.csv',
        'StartDay':f'{start_date.split("-")[2]}',
        'StartMonth':f'{start_date.split("-")[1]}',
        'StartYear':f'{start_date.split("-")[0]}',
        'EndDay':f'{str(end_d).zfill(2)}',
        'EndMonth':f'{str(end_m).zfill(2)}',
        'EndYear':f'{str(end_y).zfill(2)}',
        # 'EndDay':f'{end_date.split("-")[2]}',
        # 'EndMonth':f'{end_date.split("-")[1]}',
        # 'EndYear':f'{end_date.split("-")[0]}',
        'RiverGridSquaresAccumulated':'2',
        'DropFromGridToChannelDepth':'2',
        'MinimumDropBetweenChannels':'0.5',
        'RegularTimestep':'1.0',
        'IncreasingTimestep':'0.05',
        'SimulatedDischargeTimestep':'24.0',
        'SnowmeltDegreeDayFactor':'0.0002'    
    }

    # 17. Add vegetation detail tag to dict
    dict_tags.update(VegetationDetails=lst_vegdetails)

    # 18. Add soilt property tag to dict
    dict_tags.update(SoilProperties=lst_soilPrprty_xml)

    # 19. Add soilt detail tag to dict
    dict_tags.update(SoilDetails=lst_soilDetail_xml)

    # 20. Add end tag to dict
    dict_tags.update(end_dict_tags)
    
    # 21. Form XML file
    # Conver dict to XML
    my_item_func = lambda x: 'SoilProperty' if x == 'SoilProperties' else ('SoilDetail' if x == 'SoilDetails' else 'VegetationDetail')
    xml = dicttoxml(dict_tags, custom_root='ShetranInput', item_func = my_item_func, attr_type = False)

    # 22. Saving to a file
    # make sure to remove any indent - needed for the executable
    root = ET.fromstring(xml)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="")

    treestring = "<?xml version='1.0'?>" + ET.tostring(root, encoding='unicode', method='xml')
    with open(Path(wrk_path / f'model_input/{uid_field}_{uid_value}_LibraryFile.xml'), "w") as f:
        f.write(treestring)
    
    log.info("Project file created\n --- \n")

def subsurface_map(df_soil_types_category, wrk_path,
                   nd_value,uid_field,uid_value):
    
    log.info("\n --- \n Creating subsurface map\n")
    
    # 1. Copy df soil types to avoid any issues
    df_subsurface = df_soil_types_category.copy()

    # 2. Change the soil category for SHETRAN_ID equal to -9999
    '''This is needed as the subsurface should be the same as the mask'''
    df_subsurface.loc[df_subsurface.SHETRAN_ID == nd_value, 'soil_category_ID'] = nd_value

    # 3. Drop any duplicates
    '''This is needed as each grid has 7 rows'''
    df_subsurface = df_subsurface.drop_duplicates(subset=['lat', 'lon', 'soil_category_ID'])

    # 4. Only work with the columns needed
    df_subsurface = pd.DataFrame(df_subsurface[['soil_category_ID', 'lat', 'lon']].copy())

    # Pivot into 2-D grid (lat rows × lon columns).
    df_subsurface_pivot = df_subsurface.pivot(index='lat', columns='lon', values='soil_category_ID')
    df_subsurface_pivot = df_subsurface_pivot.sort_index(ascending=False)

    # Fill any NaN/inf post-pivot using 2-D sweep before astype(int).
    # Pre-pivot interpolate() cannot reach edge NaNs that only appear in the
    # 2-D grid, causing IntCastingNaNError.
    df_subsurface_pivot = df_subsurface_pivot.replace([float('inf'), float('-inf')], np.nan)
    df_subsurface_pivot = df_subsurface_pivot.interpolate(method='linear', axis=1, limit_direction='both')
    df_subsurface_pivot = df_subsurface_pivot.interpolate(method='linear', axis=0, limit_direction='both')
    df_subsurface_pivot = df_subsurface_pivot.ffill(axis=1).bfill(axis=1)
    df_subsurface_pivot = df_subsurface_pivot.ffill(axis=0).bfill(axis=0)
    df_subsurface_pivot = df_subsurface_pivot.fillna(nd_value)
    df_subsurface_pivot = df_subsurface_pivot.round(0).astype(int)

    # Creating the subsurface map file
    utils.shetran_csv_file(wrk_path, f'{uid_field}_{uid_value}_subsurface', df_subsurface_pivot, 'd')
    log.info("SHETRAN Subsurface file created\n --- \n")

#############################################################
# Logging to console
#############################################################
# Set log level to info
log = setup_logging()

log.info("\n --- \n Creating SHETRAN subsurface files\n --- \n")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("creating soil data map and config file")
@click.option("--unique_field", 
              default='HYBAS_ID', 
              help="Enter the field to be used as unique ids - if using "
                  "HydroSHEDS then HYBAS_ID will be used as default")
@click.option("--unique_value", 
              default=None, 
              help="Enter the unique identifier for the catchment")
@click.option("--crs_projected", 
              default=3395, 
              help='''The default value is the EPSG for the Mercator projection
              ''')

def surface(unique_field,
            unique_value,
            crs_projected):
    
    # Setting the path to the work environment
    dir_abs = Path(Path().resolve() / f'{unique_field}_{unique_value}')

    # Make sure temp folder directory is empty
    utils.file_remove(Path(dir_abs / 'temp_data/'), 'all')

    # Read config file values
    config.read('config.ini')

    # Setting CRS
    crs_global = config.getint('crs_setting', 'GLB')
    crs_local = crs_projected

    # No data value
    ND = config.getint('res_setting', 'NO_DATA')

    # Grid resolution — needed to round centroids to correct grid step
    WIDTH = config.getint('res_setting', 'WIDTH')
    
    # Get the dates for the file name
    date_start = config.get('time_period', 'start_date')
    date_end = config.get('time_period', 'end_date')

    # Open Data Cube Product
    lst_dc_data = config.get('dc_product', 'lst_soil_products').split(',')
    
    # Read shp file to geopandas dataframe
    grid_path = Path(dir_abs / 
                    f'active_data/{unique_field}_{unique_value}_grid_WGS84.shp')
    grid_soil = gpd.read_file(grid_path)

    xmin, ymin, xmax, ymax = grid_soil.total_bounds
    
    lst_df = []
    geo_product = 'ghlymps_logKferr_200_2000cm'
    all_products = list(lst_dc_data) + [geo_product]

    # Cap concurrent ODC connections to 3 — firing all products simultaneously
    # (7+) overwhelms the S3 connection pool, causing cascading failures and
    # long retry waits. 3 concurrent loads is a safe balance between speed and
    # S3 stability.
    MAX_SOIL_WORKERS = 3

    with ThreadPoolExecutor(max_workers=MAX_SOIL_WORKERS) as executor:
        future_to_product = {
            executor.submit(
                soil_properties,
                value, xmin, ymin, xmax, ymax,
                grid_soil.copy(),
                dir_abs, ND, crs_local,
                unique_field, unique_value, WIDTH
            ): value
            for value in all_products
        }
        failures = []
        for future in as_completed(future_to_product):
            product = future_to_product[future]
            try:
                df_soil = future.result()
                lst_df.append((product, df_soil))
                log.info(f" ✓ Soil product {product} completed")
            except Exception as exc:
                log.error(f" ✗ Soil product {product} failed: {exc}")
                failures.append((product, exc))

    # Retry any failed products sequentially — if parallel S3 loads caused
    # connection contention, sequential retry often succeeds immediately.
    if failures:
        log.warning(f" Retrying {len(failures)} failed product(s) sequentially...")
        still_failed = []
        for product, _ in failures:
            try:
                df_soil = soil_properties(
                    product, xmin, ymin, xmax, ymax,
                    grid_soil.copy(), dir_abs, ND, crs_local,
                    unique_field, unique_value, WIDTH
                )
                lst_df.append((product, df_soil))
                log.info(f" ✓ {product} succeeded on sequential retry")
            except Exception as exc:
                log.error(f" ✗ {product} failed on retry: {exc}")
                still_failed.append((product, exc))

        if still_failed:
            failed_names = ', '.join(p for p, _ in still_failed)
            raise RuntimeError(
                f"The following soil products failed after retry: {failed_names}. "
                f"See log above for individual errors."
            )

    # Restore original order (soil products first, geology last) and build the
    # combined list that the downstream functions expect.
    product_order = {p: i for i, p in enumerate(all_products)}
    lst_df.sort(key=lambda x: product_order[x[0]])
    ordered_dfs = [df for _, df in lst_df]

    # geology() used to append extra constant-property rows to lst_df itself.
    # We replicate that logic here for the geology product.
    # Note: Ksat for the geology layer is already floor-clamped to KSAT_GEOLOGY_MIN
    # inside soil_catchm_values(). The other properties are physical constants
    # appropriate for a low-permeability bedrock layer.
    df_geology = next(df for prod, df in lst_df if prod == geo_product)
    if df_geology is not None:
        prop_lst    = ['ALFA', 'N',   'WCres', 'WCsat']
        prop_values = [0.01,   5.0,   0.2,     0.3   ]
        for prop_name, prop_val in zip(prop_lst, prop_values):
            df_temp = df_geology.copy()
            df_temp['property_value'] = prop_val
            df_temp['property_name']  = prop_name
            ordered_dfs.append(df_temp)

    lst_soil_column = ordered_dfs
    
    # Prepare dataframe for soil type and categories
    df_soil_column = soil_column(lst_soil_column)

    
    # Create soil type and soil categories
    df_soil_type_categ = soil_type_categ(df_soil_column)
    
    # Create project file
    project_file(df_soil_type_categ, dir_abs,
                unique_field, unique_value,
                date_start, date_end)
    
    # Create subsurface map
    subsurface_map(df_soil_type_categ, dir_abs, ND,
                unique_field, unique_value)

    
#############################################################
# PROCESS
#############################################################
if __name__ == "__main__":
    surface()
    
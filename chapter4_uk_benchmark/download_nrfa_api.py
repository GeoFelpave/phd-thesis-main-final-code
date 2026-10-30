# -*- coding: utf-8 -*-
"""==============================================================================
Title          :download_nrfa_api.py
Description    :Downloads NRFA data for every catchment in a shapefile
               through the NRFA API (gauged daily flow, 'gdf', by
               default), one CSV per station.
Author         :Luis FP Velasquez
Date           :2023-11
Version        :1.0
Usage          :python download_nrfa_api.py
                --ctchmnt_path='/path/to/catchments.shp'
                --unique_field='ID_STRING'
Notes          :Writes data_download/<unique_field>_<id>/<unique_field>_<id>_gdf.csv
               in the working directory. Needs geopandas and requests.
               API documentation:
               https://nrfaapps.ceh.ac.uk/nrfa/nrfa-api.html
=============================================================================="""
# =============================================================================
# Packages - Libraries
# =============================================================================
import geopandas as gpd
import requests
import pandas as pd
import csv
from shapely.geometry import Polygon
import subprocess
from pathlib import Path
import logging
import click

# # Custom modules
# import utils

# # Modules for config.ini
# from configparser import ConfigParser
# config = ConfigParser()

# Global vars
BASE_URL = "https://nrfaapps.ceh.ac.uk/nrfa/ws"
# https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series?format=json-object&data-type=gdf&station=21024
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

def catchm_ids(path_shp:str, 
               uid_field:str
               ):
    
    # Read shp file to geopandas dataframe
    catchm = gpd.read_file(Path(path_shp))
    
    # Return list of unique catchment ids
    uid_lst = catchm[uid_field].to_list()
    
    return uid_lst

def folder_struct(lst_uid:list, 
                  wrk_path:str, 
                  uid_field:str,
                  ):
        
    # Go through uid creating the folders needed
    for uid in lst_uid:
        # create top folder
        uid_path = Path(wrk_path / f'data_download/{uid_field}_{uid}')
        Path(uid_path).mkdir(parents=True, exist_ok=True)
        
def set_url(url_base, web_service, data_format, data_type, station_id):
    """This function build the URL form simple queries, including only
    station, data-type, and format parameters. See here for more information
    https://nrfaapps.ceh.ac.uk/nrfa/nrfa-api.html#time-series
    

    Args:
        url_base (_str_): NRFA API base URL
        web_service (_str_): see https://nrfaapps.ceh.ac.uk/nrfa/nrfa-api.html#web-services
        data_format (_str_): see https://nrfaapps.ceh.ac.uk/nrfa/nrfa-api.html#time-series
        data_type (_str_): see https://nrfaapps.ceh.ac.uk/nrfa/nrfa-api.html#parameter-data-type
        station_id (_str_): _description_
    """
    data_url = f'{url_base}/{web_service}?'\
        f'format={data_format}&'\
            f'data-type={data_type}&'\
                f'station={station_id}'
    return(data_url)
    
def nrfa(query_url):

    response = requests.get(query_url)
    
    # Make sure there is a response
    if response.status_code == 200:
        # read data from response
        data = response.json()
        
        # set the data in the right format
        # 1. read station information
        dict_station = data['station']
        df_station = pd.DataFrame([dict_station])
        
        # 2. Station data
        '''The data comes as a list where dates are n, n+2, n+4...
        and data values is n+1, n+3...
        The list can be split using list slicing'''
        lst_dates = data['data-stream'][::2] # start at first element, then every other
        lst_value = data['data-stream'][1::2] # start at second element, then every other
        df_data = pd.DataFrame({'date':lst_dates, 'values':lst_value})
    else:
        print("Request failed with status code:", response.status_code)
        
    return [df_data, dict_station]

def save_csv(wrk_path,
             uid_field,
             station_id,
             data_type,
             data_dataframe,
             station_metadata):
    
    # Saving file to csv
    uid_path = Path(wrk_path / f'data_download/{uid_field}_{station_id}')
    file_name = f'{uid_field}_{station_id}_{data_type}'
    _csvFinal = Path(uid_path / f'{file_name}.csv')
    
    # Create csv file and add header
    with open(_csvFinal,'w') as f_object:
        _writer = csv.writer(f_object)
        for key, value in station_metadata.items():
            _writer.writerow([key, value])
        f_object.close()  
        
    # Add data to csv file
    data_dataframe.to_csv(_csvFinal, mode='a', index=False) 
    

#############################################################
# Logging to console
#############################################################
# Set log level to info
log = setup_logging()

log.info("\n --- \n Creating model input files\n --- \n")


#############################################################
# COMMAND LINE UTILITIES
# web_service, data_format, data_type, station_id
#############################################################
@click.command("creating input files")
@click.option("--ctchmnt_path", 
              default=None, 
              help="Enter the complete path to the catchment shapefile")
@click.option("--unique_field", 
              default='ID_STRING',
              help="Enter the field to be used as unique ids - if using "
              "UKBN2 then ID_STRING will be used as default")
@click.option("--web_service",
              default='time-series',
              help="Enter one of the following options: "
              "station-ids, station-info, time-series")
@click.option("--data_format",
              default='json-object',
              help="Enter one of the following options: "
              "json-object, nrfa-csv, feh-data, feh-csv")
@click.option("--data_type",
              default='gdf',
              help="Enter one of the following options: "
              "gdf, ndf, gmf, nmf, cdr, cdr-d, cmr, pot-stage"
              "pot-flow, gauging-stage, gauging-flow, amax-stage"
              "amax-flow")

def nrfa_data(ctchmnt_path,
              unique_field,
              web_service,
              data_format,
              data_type):
    
    # Setting the path to the work environment
    dir_abs = Path().resolve()
    
    
    ################################
    # PROCESS
    ################################

    # Get uid
    uid_lst = catchm_ids(ctchmnt_path, unique_field)
    
    # Set up folder structure
    log.info("\n --- \n Setting folder structure\n --- \n")
    
    folder_struct(uid_lst, dir_abs,
                  unique_field)

    # # ################################
    # # # CREATING INPUTS
    # # ################################

    for uid in uid_lst:
        
        log.info("\n------------------------------------- \n")
        log.info(f"------Working on ID = {uid}-----------")
        log.info("\n------------------------------------- \n")
        
        # API work
        log.info(f'\n --- \n Getting data from NRFA API\n --- \n')
        
        # building URL
        url_data = set_url(BASE_URL, web_service,
                           data_format, data_type,
                           uid)
        # getting data from NRFA API
        df_nrfa = nrfa(url_data)
        
        # Saving Data to CSV
        save_csv(dir_abs, unique_field,
                 uid, data_type,
                 df_nrfa[0], df_nrfa[1])
                
        
        log.info(f'\n --- \n Data has been saved as csv file\n --- \n')
        
        
#############################################################
# PROCESS
#############################################################
if __name__ == "__main__":
    nrfa_data()

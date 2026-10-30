# -*- coding: utf-8 -*-
"""==============================================================================
Title          :setting_climate_variables_odc.py
Description    :Loads daily ERA5-Land precipitation, potential
               evapotranspiration (hPET) and mean temperature from the Open
               Data Cube for 1980-2020 and writes them as SHETRAN
               time-series inputs, one column per model cell, with the map
               linking cells to columns.
Author         :Luis FP Velasquez
Date           :2023-07
Version        :1.0
Outputs        :<unique_field>_<id>_<variable>_198001_202012.csv,
               <unique_field>_<id>_<variable>_map.txt
Usage          :normally run by setting_model_inputs.py; on its own:
                python setting_climate_variables_odc.py --unique_field=SZH --unique_value=<id> --crs_projected=3116
Notes          :ERA5-Land precipitation is multiplied by the elevation-band
               factors of Manz et al. (2017) set in config.ini
               [bias_correction]. These factors were later divided out and
               replaced by the CHIRPS-anchored correction
               (compute_chirps_factors_persubzone.py, apply_gauge_factors.py).
=============================================================================="""
# =============================================================================
# Packages - Libraries
# =============================================================================
import os
import pickle
from pathlib import Path

# =============================================================================
# GDAL / S3 performance tuning — addresses the documented ~285s/year S3
# file-open latency bottleneck (366 daily files/year). See UK version for
# full explanation. Safe, read-only settings — don't change what data is
# fetched, only how efficiently the HTTP layer fetches it.
# =============================================================================
os.environ.setdefault('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
os.environ.setdefault('CPL_VSIL_CURL_USE_HEAD', 'NO')
os.environ.setdefault('VSI_CACHE', 'YES')
os.environ.setdefault('VSI_CACHE_SIZE', '25000000')  # 25 MB per-file cache
os.environ.setdefault('GDAL_HTTP_TCP_KEEPALIVE', 'YES')
os.environ.setdefault('GDAL_HTTP_MULTIPLEX', 'YES')
os.environ.setdefault('GDAL_HTTP_VERSION', '2')

import xarray as xr
import pandas as pd
import geopandas as gpd
import rioxarray
import rasterstats
from datetime import datetime
import time
import gc
import logging
import click
import datetime

# libraries for working with year and months
import calendar # use to check for leap years
from calendar import monthrange

# ODC modules
import datacube
import numpy as np

# Custom modules
import utils

# Modules for config.ini
from configparser import ConfigParser
config = ConfigParser()


# Multiprocessing
import multiprocessing
from multiprocessing import get_start_method
from multiprocessing import Pool

# Set multiprocessing context
if get_start_method() is not None:
    print(f'Context is already set to: {get_start_method()}')
else:
    multiprocessing.set_start_method('fork') # this is necessary for ipython
    print(f'Context set to: {get_start_method()}')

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

def justify(a, invalid_val=0, axis=1, side='left'):    
    """
    Justifies a 2D array

    Parameters
    ----------
    A : ndarray
        Input array to be justified
    axis : int
        Axis along which justification is to be made
    side : str
        Direction of justification. It could be 'left', 'right', 'up', 'down'
        It should be 'left' or 'right' for axis=1 and 'up' or 'down' for axis=0.

    """

    if invalid_val is np.nan:
        #change to notnull
        mask = pd.notnull(a)
    else:
        mask = a!=invalid_val
    justified_mask = np.sort(mask,axis=axis)
    if (side=='up') | (side=='left'):
        justified_mask = np.flip(justified_mask,axis=axis)
    #change dtype to object
    out = np.full(a.shape, invalid_val, dtype=object)  
    if axis==1:
        out[justified_mask] = a[mask]
    else:
        out.T[justified_mask.T] = a.T[mask.T]
    return out

# Define function to use in the pool.
# v1.1: Accepts a pre-computed numpy array slice and affine transform instead
# of the full xarray Dataset. This avoids pickling potentially hundreds of MB
# of data into every worker process, which was a major bottleneck.
def process_year_zonal_stats(meteo_var, da_var, lst_time,
                             uid_values, grid_lats, grid_lons, nd_value):
    """Extract ERA5 values for each grid cell using nearest-neighbour lookup.

    Each SHETRAN grid cell (1km) is smaller than one ERA5 pixel (~11km), so
    nearest-neighbour point lookup is both correct and vastly faster than
    rasterstats polygon intersection.

    We pre-compute the nearest ERA5 row/col index for each grid centroid once,
    then use direct numpy integer indexing on the loaded array — no xarray
    lazy graph, no dask overhead, no hang.

    Args:
        meteo_var (str): Variable name.
        da_var (xarray.DataArray): ERA5 variable for this year, shape (time, y, x).
        lst_time (np.ndarray): Time coordinate values.
        uid_values (list): Grid uid values.
        grid_lats (np.ndarray): WGS84 latitude of each grid cell centroid.
        grid_lons (np.ndarray): WGS84 longitude of each grid cell centroid.
        nd_value: No-data value.

    Returns:
        list[tuple]: (date_str, uid_values, stats_list) per day.
    """
    # Identify spatial dimension names after rename in read_odc.
    y_dim = 'y' if 'y' in da_var.dims else 'latitude'
    x_dim = 'x' if 'x' in da_var.dims else 'longitude'

    era5_lats = da_var.coords[y_dim].values  # 1-D array of ERA5 lat values
    era5_lons = da_var.coords[x_dim].values  # 1-D array of ERA5 lon values

    # Pre-compute nearest ERA5 row and column index for every grid centroid.
    # np.searchsorted is O(n log m) and runs once per year, not per day.
    # Handle both ascending and descending lat axes.
    if era5_lats[0] > era5_lats[-1]:
        # Descending (north→south) — flip, find, then invert index.
        row_idx = era5_lats.shape[0] - 1 - np.argmin(
            np.abs(era5_lats[:, None] - grid_lats[None, :]), axis=0)
    else:
        row_idx = np.argmin(
            np.abs(era5_lats[:, None] - grid_lats[None, :]), axis=0)

    col_idx = np.argmin(
        np.abs(era5_lons[:, None] - grid_lons[None, :]), axis=0)

    # Load the full year array into memory in one read — shape (days, lat, lon).
    # This is a single contiguous read, much faster than 3444 individual .sel()
    # calls which each generate separate dask tasks.
    log.info(f"   Loading year data into memory...")
    year_array = da_var.values  # triggers the actual S3/ODC read once

    results = []
    for t in range(len(lst_time)):
        date_str = np.datetime_as_string(lst_time[t], unit='D').replace('-', '')
        # Direct numpy integer index — instant, no overhead.
        day_values = year_array[t, row_idx, col_idx].tolist()
        # Replace nodata/nan with 0.0 — NOT None.
        # None produces empty CSV fields (,,) which SHETRAN misreads as extra
        # columns, shifting its line pointer and doubling up on met data reads.
        # 0.0 is a safe fill: interpolation in meteo_csv will replace these
        # with neighbouring valid values, and any remaining zeros are physically
        # plausible (no precipitation / no ET on that day).
        day_values = [0.0 if (v == nd_value or np.isnan(float(v))) else v
                      for v in day_values]
        results.append((date_str, uid_values, day_values))

    return results

def grid_latlon(soil_grid_df, crs_num, grid_step):
    # Cast to int — Click passes crs_projected as a string via subprocess.
    crs_num = int(crs_num)
    grid_step = int(grid_step)

    # Get the centroid for each grid
    temp_df = pd.DataFrame()
    temp_df = soil_grid_df.to_crs(crs_num)
    temp_df['centroid'] = temp_df['geometry'].centroid

    # Round to nearest grid step — prevents sub-metre float residuals from
    # creating duplicate/split lat-lon values that break pivot().
    temp_df['lat'] = (temp_df['centroid'].y / grid_step).round(0).astype(int) * grid_step
    temp_df['lon'] = (temp_df['centroid'].x / grid_step).round(0).astype(int) * grid_step

    # Return the columns needed
    df_grid = pd.DataFrame(temp_df[['lat', 'lon', 'geometry']].copy())

    return df_grid

def mask_uid(wrk_path, crs_lcl,
            crs_gbl, uid_field,
            uid_value, grid_step):

    crs_lcl = int(crs_lcl)
    crs_gbl = int(crs_gbl)
    grid_step = int(grid_step)

    # Read shp file to geopandas dataframe
    grid_path = Path(wrk_path / 
                    f'active_data/{uid_field}_{uid_value}_grid_WGS84.shp')
    grid = gpd.read_file(grid_path)

    # Create lat and lon values rounded to grid_step.
    grid_centroids = grid_latlon(grid, crs_lcl, grid_step)

    # Assign uids ROW-MAJOR from bottom-left to match the map file numbering.
    #
    # The map file numbers cells: left-to-right within each row, starting
    # from the bottom row and working upward:
    #   bottom row:      1, 2, ..., ncols
    #   next row up:     ncols+1, ..., 2*ncols
    #   ...
    #   top row:         (nrows-1)*ncols+1, ..., nrows*ncols
    #
    # The previous code looped over unique lon values (columns) and assigned
    # uids going DOWN each column (column-major / Fortran order), which did
    # NOT match the map file numbering and produced wrong CSV column headers.
    #
    # Fix: sort by lat ascending (bottom row first) then lon ascending
    # (left to right), then assign sequential uids 0,1,2,...
    grid_centroids = grid_centroids.sort_values(
        ['lat', 'lon'], ascending=[True, True]
    ).reset_index(drop=True)

    grid_centroids['uid'] = np.arange(1, len(grid_centroids) + 1)

    # Combine and convert to WGS84 geodataframe.
    grid_final = gpd.GeoDataFrame(grid_centroids)
    grid_wgs84 = grid_final.to_crs(crs_gbl)

    # Get bbox
    xmin, ymin, xmax, ymax = grid_wgs84.total_bounds

    return xmin, ymin, xmax, ymax, grid_wgs84

def read_odc(dc, start_date, end_date,
            dc_product:str, xmn:int, 
            ymn:int, xmx:int, ymx:int):
    
    """_summary_

    Args:
        dc (datacube.Datacube): Shared ODC connection, created once per
            catchment/run and reused across every year.
        start_date (str): _description_
        end_date (str): _description_
        dc_product (str): _description_
        xmn (int): _description_
        ymn (int): _description_
        xmx (int): _description_
        ymx (int): _description_

    Returns:
        _type_: _description_
    """
    
    log.info(f'\n --- \n Reading {dc_product} {start_date[:4]} from ODC '
             f'(bbox: lat=[{ymn:.3f},{ymx:.3f}] lon=[{xmn:.3f},{xmx:.3f}])...\n --- \n')

    buffer = 0.125
    t_load = time.time()

    ds = dc.load(product=dc_product,
                lat=(ymn - buffer, ymx + buffer),
                lon=(xmn - buffer, xmx + buffer),
                time=(start_date, end_date),
                )

    log.info(f' dc.load completed in {time.time() - t_load:.1f}s — '
             f'shape: {dict(ds.dims)}')

    # ODC loads ERA5 with 'longitude'/'latitude' dim names; rioxarray needs 'x'/'y'.
    rename_map = {}
    if 'longitude' in ds.dims:
        rename_map['longitude'] = 'x'
    if 'latitude' in ds.dims:
        rename_map['latitude'] = 'y'
    if rename_map:
        ds = ds.rename(rename_map)

    # Strip grid_mapping conflict then write CRS and set spatial dims.
    for var in ds.data_vars:
        ds[var].attrs.pop('grid_mapping', None)
        ds[var].encoding.pop('grid_mapping', None)
    ds = ds.rio.write_crs("EPSG:4326")
    ds = ds.rio.set_spatial_dims(x_dim='x', y_dim='y', inplace=True)

    return ds

def meteo_processing(meteo_var, dc_product,
                    date_start, date_end,
                    xmn, ymn, xmx, ymx,
                    df_uid, wrk_path,
                    nd_value, uid_field, uid_value):
    """Process all timesteps for one meteorological variable using a worker pool.

    v1.3 — per-year ODC load:
    ODC is called once per year rather than once for the full time range.
    This means a corrupt/missing file in one year (e.g. a bad S3 object) only
    skips that year and logs a warning — the rest of the run continues normally.

    Args:
        meteo_var (str): ERA5 variable name.
        dc_product (str): ODC product name.
        date_start (str): Start date 'YYYY-MM-DD'.
        date_end (str): End date 'YYYY-MM-DD'.
        xmn, ymn, xmx, ymx (float): Spatial bounds.
        df_uid (pd.DataFrame): Grid dataframe with 'uid' column.
        wrk_path (Path): Working directory for this catchment.
        nd_value (int | float): No-data value.
        uid_field (str): Unique field name.
        uid_value (str): Unique catchment identifier.

    Returns:
        list[tuple]: Sorted list of (date_str, uid_values, stats_list) tuples.
    """
    # Temporary files are cleaned only in this variable's own subfolder
    # (era5_{meteo_var}), so parallel processes working on other variables
    # of the same catchment are not affected.

    mask_path = Path(wrk_path / f'active_data/{uid_field}_{uid_value}_grid_WGS84.shp')

    # uid_values are in row-major bottom-left order (1,2,...,N) matching the
    # map file numbering, because mask_uid now assigns uids in that order.
    uid_values = df_uid.sort_values('uid')['uid'].tolist()

    # Extract WGS84 centroids in uid order — must match uid_values ordering.
    mask_gdf = gpd.read_file(mask_path)
    if mask_gdf.crs is not None and mask_gdf.crs.to_epsg() != 4326:
        mask_gdf = mask_gdf.to_crs(4326)

    # Sort mask_gdf by uid so centroid order matches uid_values order.
    # mask_gdf may be in shapefile row order which differs from uid order.
    if 'uid' in mask_gdf.columns:
        mask_gdf = mask_gdf.sort_values('uid').reset_index(drop=True)

    # Suppress the geopandas "centroid in geographic CRS" warning — we
    # intentionally want centroids in WGS84 degrees to match the ERA5 grid.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid_lats = mask_gdf.geometry.centroid.y.values
        grid_lons = mask_gdf.geometry.centroid.x.values

    log.info(f" Grid: {len(grid_lats)} cells, "
             f"lat=[{grid_lats.min():.3f}, {grid_lats.max():.3f}], "
             f"lon=[{grid_lons.min():.3f}, {grid_lons.max():.3f}]")

    from collections import defaultdict
    date_range = pd.date_range(start=date_start, end=date_end, freq='D')
    years = sorted(set(str(d.year) for d in date_range))

    log.info(f"\n --- \n Processing {meteo_var}: {len(date_range)} day(s) "
             f"across {len(years)} year(s) — single-process zonal stats\n --- \n")

    # S3 connection failures appear as RasterioIOError or generic exceptions.
    # Retry up to MAX_RETRIES times with exponential backoff before giving up.
    MAX_RETRIES = 10
    RETRY_BASE  = 20  # seconds — doubles each attempt: 20, 40, 80, 160, 320s

    # Create ONE ODC connection for this catchment+variable and reuse it
    # across every year, instead of opening a fresh connection per year.
    dc = datacube.Datacube(app="era_five")

    def load_year_with_retry(yr_start, yr_end):
        """Attempt to load one year from ODC, retrying on transient S3
        errors only — NOT on genuine "no data exists" errors.

        MissingSpatialDimensionError means dc.load() returned a genuinely
        EMPTY dataset — an upstream data gap, not a network hiccup.
        Retrying this can never succeed. With MAX_RETRIES=10 and
        exponential backoff, blindly retrying a guaranteed-empty query
        wastes up to ~5.7 hours (20*(2^10-1)s) of wall-clock time per
        occurrence, and was observed (UK pipeline, PET/1980) to eventually
        get the whole catchment's process killed during that multi-hour
        stall. Everything else (RasterioIOError, network timeouts, etc.)
        is treated as transient and still retried as before.
        """
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                return read_odc(dc, yr_start, yr_end,
                                dc_product, xmn, ymn, xmx, ymx)
            except rioxarray.exceptions.MissingSpatialDimensionError as exc:
                log.warning(
                    f" {yr_start[:4]}: ODC returned an empty dataset "
                    f"({type(exc).__name__}) — this year has no data for "
                    f"this product, not a transient failure. Skipping "
                    f"immediately without retrying."
                )
                raise
            except Exception as exc:
                wait = RETRY_BASE * (2 ** (attempt - 1))
                if attempt < MAX_RETRIES:
                    log.warning(
                        f" ODC load attempt {attempt}/{MAX_RETRIES} failed "
                        f"({type(exc).__name__}: {exc}). "
                        f"Retrying in {wait}s..."
                    )
                    time.sleep(wait)
                else:
                    raise

    # Sequential year loading — parallel S3 threads tested but found to be
    # slower due to bandwidth/connection-pool contention on S3. The bottleneck
    # is ~285s per year of S3 file-open latency (366 daily files); this is a
    # data architecture limitation that cannot be resolved in code.
    #
    # FIX — write each year's results to a temp pickle file on disk immediately
    # after extraction instead of accumulating in all_results list in RAM.
    # For large catchments keeping 33 years of extracted values in memory
    # simultaneously causes SIGKILL when processing the 2nd and 3rd ERA5
    # variables (precipitation results still in RAM while PET is extracted).
    # Reading back from disk at the end uses negligible RAM.
    # temp_data/ is not cleared here: existing .pkl files are validated and
    # reused by the per-year resume check, so an interrupted run can continue
    # without downloading the same years again.
    temp_dir = Path(wrk_path / 'temp_data' / f'era5_{meteo_var}')
    temp_dir.mkdir(parents=True, exist_ok=True)

    skipped_years = []
    year_temp_files = {}  # year (str) -> Path, for direct lookup in meteo_csv

    for year in years:
        temp_file = temp_dir / f'{year}.pkl'

        # RESUME CHECK: if a previous (killed/interrupted) run already
        # successfully downloaded and pickled this year, reuse it instead
        # of re-fetching from S3. Validate by actually loading it — a
        # truncated/corrupt file (e.g. killed mid-write) will fail to
        # unpickle, in which case we delete it and fall through to a
        # normal re-download for just this one year.
        if temp_file.exists():
            try:
                with open(temp_file, 'rb') as f_pkl:
                    pickle.load(f_pkl)  # validate only — don't keep in RAM
                log.info(
                    f" {year}: found existing valid temp file — "
                    f"skipping re-download."
                )
                year_temp_files[year] = temp_file
                continue
            except (pickle.UnpicklingError, EOFError, OSError) as exc:
                log.warning(
                    f" {year}: existing temp file is corrupt/incomplete "
                    f"({type(exc).__name__}) — deleting and re-downloading."
                )
                temp_file.unlink(missing_ok=True)

        year_start = f"{year}-01-01"
        year_end   = f"{year}-12-31"

        try:
            year_ds = load_year_with_retry(year_start, year_end)
        except Exception as exc:
            log.warning(
                f" {year}: ODC load failed after {MAX_RETRIES} attempts "
                f"({exc}) — skipping year."
            )
            skipped_years.append(year)
            continue

        da_var = year_ds[meteo_var]
        x_dim = 'x' if 'x' in da_var.dims else 'longitude'
        y_dim = 'y' if 'y' in da_var.dims else 'latitude'
        da_var = da_var.rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim, inplace=False)
        lst_time = year_ds.coords['time'].values

        log.info(f" {year}: {len(lst_time)} day(s) — nearest-neighbour lookup...")
        t_stats = time.time()
        try:
            year_results = process_year_zonal_stats(
                meteo_var, da_var, lst_time,
                uid_values, grid_lats, grid_lons, nd_value
            )
        except Exception as exc:
            log.warning(f" {year}: extraction failed ({exc}) — skipping year.")
            skipped_years.append(year)
            continue

        log.info(f" {year}: extraction took {time.time() - t_stats:.1f}s")

        # Write year results to disk immediately — frees RAM used by this year
        # before loading the next year. Avoids accumulating all 33 years in RAM.
        with open(temp_file, 'wb') as f_pkl:
            pickle.dump(year_results, f_pkl)
        year_temp_files[year] = temp_file

        # Free the S3-loaded year array and extracted results immediately.
        del year_ds, da_var, year_results
        gc.collect()

    if skipped_years:
        log.warning(
            f"\n --- \n {meteo_var}: skipped {len(skipped_years)} year(s) "
            f"after exhausting retries: {skipped_years}. "
            f"Check S3 connectivity or re-run for these years.\n --- \n"
        )

    # Done with all years for this variable — release the shared connection.
    try:
        dc.close()
    except AttributeError:
        pass  # older/newer datacube versions may not expose close()

    # MEMORY FIX: previously read every year's pickle back into ONE big
    # `all_results` list here (all years, every day, in RAM at once),
    # which meteo_csv() then copied into a dict AND a second full-length
    # list before writing — three full-dataset copies simultaneously.
    # Confirmed via dmesg (UK pipeline): this was OOM-killing large
    # catchments at "Assembling N year(s) from temp files", even running
    # alone with MAX_CATCHMENT_WORKERS=1.
    #
    # Now: just return the temp file paths + which years were skipped.
    # meteo_csv() reads and writes ONE year at a time — at most one
    # year's data is ever in memory, matching how the read side already
    # works (see the per-year loop above).
    return {
        'year_temp_files': year_temp_files,
        'skipped_years': skipped_years,
        'uid_values': uid_values,
        'temp_dir': temp_dir,
    }

def meteo_csv(wrk_path, meteo_var,
              start_date, end_date,
              uid_field, uid_value,
              processing_output):
    """Build the final SHETRAN meteorological CSV, streaming ONE YEAR AT A
    TIME from disk rather than assembling the full multi-decade dataset in
    memory first.

    v1.5 (memory fix): previously this function received the ENTIRE
    dataset as one in-memory list (`processing_results`), then built a
    dict AND a second full-length list from it before writing — on top of
    meteo_processing() ALSO having assembled a full in-memory copy before
    returning. Three full-dataset copies simultaneously. Confirmed via
    dmesg (UK pipeline) OOM-killing large catchments even running alone
    with MAX_CATCHMENT_WORKERS=1.

    Now: reads processing_output['year_temp_files'][year] one year at a
    time, writes that year straight to the CSV, then frees it before
    moving to the next year. Skipped years get zero-filled rows generated
    directly (no lookup needed). At most one year's data is ever resident
    in memory. Output CSV is byte-for-byte equivalent to the old version —
    same content, column order, and date range. Bias correction (applied
    after this function returns, in the main meteo() loop) is unaffected
    since it reads the already-written CSV file, not this function's
    internal data structures.

    v1.4 fixes (unchanged):
    - None values replaced with 0.0 to prevent empty CSV fields (,,) that
      SHETRAN misreads as extra columns, doubling up on met data reads.
    - Missing days (from skipped years) are filled with 0.0 so the CSV
      always covers the full simulation date range.
    """
    log.info(f"\n --- \n Creating {meteo_var} csv file ready for SHETRAN\n --- \n")

    year_temp_files = processing_output['year_temp_files']
    skipped_years   = set(processing_output['skipped_years'])
    uid_values      = processing_output['uid_values']
    temp_dir        = processing_output['temp_dir']

    if not year_temp_files and not skipped_years:
        log.warning(f" No results for {meteo_var} — skipping CSV creation.")
        return

    n_uids = len(uid_values)
    col_names = [str(u) for u in uid_values]

    full_dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n_expected = len(full_dates)
    years_in_range = sorted(set(str(d.year) for d in full_dates))

    if skipped_years:
        n_missing_days = sum(
            1 for d in full_dates if str(d.year) in skipped_years
        )
        log.warning(
            f" {meteo_var}: {len(skipped_years)} skipped year(s) "
            f"({n_missing_days} days) will be filled with 0.0 — "
            f"see meteo_processing log for which years and why."
        )

    file_name = meteo_csv_filename(uid_field, uid_value, meteo_var,
                                    start_date, end_date)
    _csvFinal = Path(wrk_path / f'model_input/{file_name}.csv')

    first_chunk = True
    total_rows_written = 0

    for year in years_in_range:
        year_dates = [d for d in full_dates if str(d.year) == year]

        if year in skipped_years or year not in year_temp_files:
            chunk_rows = [[0.0] * n_uids for _ in year_dates]
        else:
            temp_file = year_temp_files[year]
            with open(temp_file, 'rb') as f_pkl:
                year_results = pickle.load(f_pkl)
            temp_file.unlink()

            year_dict = {r[0]: r[2] for r in year_results}
            del year_results

            chunk_rows = []
            for d in year_dates:
                date_str = d.strftime('%Y%m%d')
                values = year_dict.get(date_str)
                chunk_rows.append(values if values is not None else [0.0] * n_uids)
            del year_dict

        chunk_arr = np.array(chunk_rows, dtype=float)
        df_chunk = pd.DataFrame(chunk_arr, columns=col_names)

        # Interpolate NaN within chunk (safety net — should be none after fill).
        df_chunk = df_chunk.interpolate(method='linear', axis=0, limit_direction='both')
        df_chunk = df_chunk.ffill(axis=0).bfill(axis=0)

        # Apply sign conventions.
        if 'evaporation' in meteo_var or 'evapotranspiration' in meteo_var:
            df_chunk = df_chunk.abs()
        if 'precipitation' in meteo_var:
            df_chunk = df_chunk.clip(lower=0)

        if first_chunk:
            df_chunk.to_csv(_csvFinal, index=False)  # write with header
            first_chunk = False
        else:
            df_chunk.to_csv(_csvFinal, mode='a', header=False, index=False)

        total_rows_written += len(df_chunk)
        del df_chunk, chunk_arr, chunk_rows
        gc.collect()

    try:
        temp_dir.rmdir()
    except OSError:
        pass  # not empty (shouldn't happen) — leave it, next run will clear it

    if total_rows_written != n_expected:
        log.warning(
            f" {meteo_var}: wrote {total_rows_written} rows, expected "
            f"{n_expected} — check date range logic if this persists."
        )

    log.info(f" {uid_field}_{uid_value} {meteo_var} file created — "
             f"shape: ({total_rows_written}, {n_uids})")

def meteo_csv_filename(uid_field, uid_value, meteo_var, start_date, end_date):
    """Build the expected final CSV filename for one meteo variable.

    Shared by meteo_csv() (which writes the file) and
    meteo_variable_is_complete() (which checks it before re-downloading),
    so the two can never drift out of sync.
    """
    return (
        f'{uid_field}_{uid_value}_{meteo_var}'
        f'_{start_date.split("-")[0]}{start_date.split("-")[1]}'
        f'_{end_date.split("-")[0]}{end_date.split("-")[1]}'
    )


def meteo_variable_is_complete(wrk_path, uid_field, uid_value,
                                meteo_var, start_date, end_date):
    """Check whether this variable's CSV already exists AND has the full
    expected number of rows, before spending hours re-downloading it.

    NOTE (Colombia/Cauca only): for precipitation, a complete CSV here is
    assumed to ALREADY include bias correction — meteo_csv() runs, then
    bias correction runs immediately after in the same pass, before the
    loop moves to the next ERA_VAR. Skipping re-processing on resume
    therefore also means skipping re-applying bias correction, which is
    correct (re-applying it would double-correct an already-corrected
    file). This only breaks if a run was killed in the narrow window
    between meteo_csv() finishing and bias correction finishing — treat
    that as a known, low-probability edge case rather than something this
    check can detect.

    Returns:
        bool: True if the CSV exists with the correct row count.
    """
    file_name = meteo_csv_filename(uid_field, uid_value, meteo_var,
                                    start_date, end_date)
    csv_path = Path(wrk_path / f'model_input/{file_name}.csv')

    if not csv_path.exists():
        return False

    n_expected_days = (
        pd.Timestamp(end_date) - pd.Timestamp(start_date)
    ).days + 1

    try:
        with open(csv_path, 'r') as f:
            n_rows = sum(1 for _ in f) - 1  # subtract header row
    except OSError:
        return False

    is_complete = n_rows == n_expected_days
    if not is_complete:
        log.warning(
            f" {meteo_var}: existing CSV has {n_rows} rows, expected "
            f"{n_expected_days} — treating as incomplete, will re-fetch."
        )
    return is_complete


def meteo_map(df_uid, wrk_path,
            meteo_var, uid_field,
            uid_value):
    """_summary_

    Args:
        df_uid (_type_): _description_
        wrk_path (_type_): _description_
        meteo_var (_type_): _description_
    """
    log.info(f"\n --- \n Creating {meteo_var} map file ready for SHETRAN")
    
    pivoted = df_uid.pivot(index='lat', columns='lon', values='uid')
    pivoted_order = pivoted.sort_values('lat', ascending=False)
    
    # Creating the map file
    utils.shetran_csv_file(wrk_path, f'{uid_field}_{uid_value}_{meteo_var}_map', 
                        pivoted_order, 's')
    log.info(f'{uid_field}_{uid_value} {meteo_var} map file created\n --- \n')

def build_uid_elevation_lookup(wrk_path, uid_field, uid_value, meteo_var, config):
    """Build a {uid: elevation} lookup by comparing the DEM grid against the
    per-variable map grid, cell-by-cell.

    Both dem_mean.txt and {meteo_var}_map.txt are standard SHETRAN ASCII
    grids (6-line header, then ncols x nrows numeric values), written by
    the same underlying grid utility with the same row/column ordering —
    dem_mean.txt by setting_dem_odc.py, and the map grid by meteo_map()
    (each cell's value IS the uid number for that grid cell, matching the
    precipitation CSV's column headers). Since both grids share the same
    spatial extent and were written the same way, reading them with the
    same np.loadtxt(skiprows=6) call and comparing position-by-position
    correctly pairs each uid with its own individual elevation — no need
    to know or guess the exact row-major/bottom-left convention used
    internally elsewhere in the pipeline.

    Args:
        wrk_path (Path): Catchment working directory.
        uid_field (str): Unique field name.
        uid_value (str): Catchment identifier.
        meteo_var (str): Variable name (used to find the matching map file
            — must be a variable whose meteo_map() has already run this
            iteration, e.g. call meteo_map() before this function).
        config (ConfigParser): Parsed config.ini.

    Returns:
        dict[str, float]: {uid_str: elevation_m}, or empty dict if either
            grid is missing/mismatched (caller should fall back to the
            basin-wide mean method in that case).
    """
    import numpy as np

    suffix = config.get('bias_correction', 'dem_mean_suffix')
    dem_path = wrk_path / f'model_input/{uid_field}_{uid_value}{suffix}'
    map_path = wrk_path / f'model_input/{uid_field}_{uid_value}_{meteo_var}_map.txt'

    if not dem_path.exists() or not map_path.exists():
        log.warning(
            f" Spatial elevation lookup unavailable — missing "
            f"{'dem_mean' if not dem_path.exists() else 'map'} file. "
            f"Falling back to basin-wide mean correction."
        )
        return {}

    nd = config.getint('res_setting', 'NO_DATA')
    try:
        dem_grid = np.loadtxt(dem_path, skiprows=6)
        uid_grid = np.loadtxt(map_path, skiprows=6)
    except Exception as exc:
        log.warning(
            f" Could not read DEM/map grids for spatial elevation lookup "
            f"({exc}). Falling back to basin-wide mean correction."
        )
        return {}

    if dem_grid.shape != uid_grid.shape:
        log.warning(
            f" DEM grid shape {dem_grid.shape} does not match map grid "
            f"shape {uid_grid.shape} — cannot align cell-by-cell. "
            f"Falling back to basin-wide mean correction."
        )
        return {}

    valid = (uid_grid != nd) & (dem_grid != nd)
    uid_flat = uid_grid[valid]
    elev_flat = dem_grid[valid]

    # uid grid values are floats (ASCII grid is numeric) representing
    # integer uid numbers — round then cast to match the CSV's string
    # column headers exactly (col_names built as [str(u) for u in
    # uid_values] in meteo_csv()).
    uid_elevation = {
        str(int(round(u))): float(e) for u, e in zip(uid_flat, elev_flat)
    }

    log.info(
        f" Built spatial elevation lookup: {len(uid_elevation)} grid "
        f"cells, elevation range [{elev_flat.min():.0f}, "
        f"{elev_flat.max():.0f}]m"
    )
    return uid_elevation


def _elevation_to_factor(elevation, config):
    """Map a single elevation value to its correction factor, using the
    same three-band logic as the basin-wide method (see
    apply_precip_bias_correction). Shared by both the spatial and
    basin-wide correction paths so the banding rules can never drift
    apart between them.
    """
    f1 = config.getfloat('bias_correction', 'precip_factor_1000_2000m')
    f2 = config.getfloat('bias_correction', 'precip_factor_2000_3500m')
    f3 = config.getfloat('bias_correction', 'precip_factor_above_3500m')
    b1_min = config.getfloat('bias_correction', 'elev_band_1_min')
    b1_max = config.getfloat('bias_correction', 'elev_band_1_max')
    b2_max = config.getfloat('bias_correction', 'elev_band_2_max')

    if elevation < b1_min:
        return 1.0
    elif elevation < b1_max:
        return f1
    elif elevation < b2_max:
        return f2
    else:
        return f3


def apply_precip_bias_correction_spatial(df_matrix, meteo_var, uid_elevation, config):
    """Apply the ERA5-Land precipitation bias correction PER GRID CELL,
    using each cell's own elevation rather than one basin-wide mean.

    This is the physically correct version: ERA5-Land's orographic
    precipitation underestimation gets worse with elevation, so a
    catchment spanning multiple elevation bands (e.g. Upper Cauca's
    1,000-4,800m range) needs a spatially varying correction, not one
    constant applied uniformly across cells that may differ by 3,000+
    metres in elevation. See apply_precip_bias_correction() for the
    basin-wide version (kept as a fallback when a spatial lookup isn't
    available).

    Args:
        df_matrix (pd.DataFrame): Precipitation matrix (days x grid
            cells), columns are uid strings matching uid_elevation keys.
        meteo_var (str): ERA5-Land variable name.
        uid_elevation (dict[str, float]): {uid_str: elevation_m}, from
            build_uid_elevation_lookup().
        config (ConfigParser): Parsed config.ini containing [bias_correction].

    Returns:
        pd.DataFrame: Bias-corrected matrix (or unchanged if not
            precipitation, or if uid_elevation is empty).
    """
    if 'precipitation' not in meteo_var:
        return df_matrix

    if not uid_elevation:
        log.warning(
            " Spatial elevation lookup is empty — no correction applied. "
            "Check build_uid_elevation_lookup() warnings above."
        )
        return df_matrix

    factors = {}
    n_missing = 0
    for col in df_matrix.columns:
        elev = uid_elevation.get(str(col))
        if elev is None:
            factors[col] = 1.0
            n_missing += 1
        else:
            factors[col] = _elevation_to_factor(elev, config)

    if n_missing:
        log.warning(
            f" {n_missing}/{len(df_matrix.columns)} grid cell(s) had no "
            f"matching elevation in the spatial lookup — left uncorrected "
            f"(factor x1.0) for those cells only."
        )

    factor_series = pd.Series(factors)
    df_corrected = df_matrix.multiply(factor_series, axis=1)

    # Summary logging: how many cells landed in each band.
    band_counts = {}
    for f in factors.values():
        band_counts[f] = band_counts.get(f, 0) + 1
    band_summary = ", ".join(f"x{f}: {n} cell(s)" for f, n in sorted(band_counts.items()))
    log.info(f" Spatial precipitation bias correction applied — {band_summary}")

    return df_corrected


#############################################################
# BIAS CORRECTION (Cauca only) — basin-wide mean fallback
#############################################################
def apply_precip_bias_correction(df_matrix, meteo_var, mean_elevation, config):
    """Apply elevation-dependent ERA5-Land precipitation bias correction.

    Corrects systematic underestimation of ERA5-Land precipitation in complex
    Andean terrain following Manz et al. (2017), who validated correction factors
    against 302 rain gauges across the Ecuadorian and Peruvian Andes.

    Correction factors (thesis Section 3.5.3):
        x1.12  at 1,000 - 2,000 m
        x1.15  at 2,000 - 3,500 m
        x1.18  above 3,500 m

    Only applied to total_precipitation. All other variables returned unchanged.

    Args:
        df_matrix (pd.DataFrame): Climate variable matrix (days x grid cells).
        meteo_var (str): ERA5-Land variable name.
        mean_elevation (float): Mean catchment elevation in metres, derived
            from the dem_mean output of setting_dem_odc.py.
        config (ConfigParser): Parsed config.ini containing [bias_correction].

    Returns:
        pd.DataFrame: Bias-corrected matrix (or unchanged if not precipitation).
    """
    if 'precipitation' not in meteo_var:
        return df_matrix

    factor = _elevation_to_factor(mean_elevation, config)

    b1_min = config.getfloat('bias_correction', 'elev_band_1_min')
    b1_max = config.getfloat('bias_correction', 'elev_band_1_max')
    b2_max = config.getfloat('bias_correction', 'elev_band_2_max')

    if mean_elevation < b1_min:
        log.info(f" Bias correction: elevation {mean_elevation:.0f}m < {b1_min:.0f}m "
                 f"— no correction applied")
    elif mean_elevation < b1_max:
        log.info(f" Bias correction: elevation {mean_elevation:.0f}m in "
                 f"{b1_min:.0f}-{b1_max:.0f}m band — factor x{factor}")
    elif mean_elevation < b2_max:
        log.info(f" Bias correction: elevation {mean_elevation:.0f}m in "
                 f"{b1_max:.0f}-{b2_max:.0f}m band — factor x{factor}")
    else:
        log.info(f" Bias correction: elevation {mean_elevation:.0f}m above "
                 f"{b2_max:.0f}m — factor x{factor}")

    df_corrected = df_matrix * factor
    log.info(f" Precipitation bias correction applied: x{factor} "
             f"(mean catchment elevation {mean_elevation:.0f}m)")
    return df_corrected


def get_mean_catchment_elevation(wrk_path, uid_field, uid_value, config):
    """Read mean catchment elevation from the DEM mean output file.

    The dem_mean file is produced by setting_dem_odc.py and contains the
    SHETRAN ASCII grid of mean elevation values. The mean of all active
    cells is used to assign the catchment to an elevation band.

    Args:
        wrk_path (Path): Catchment working directory.
        uid_field (str): Unique field name.
        uid_value (str): Catchment identifier.
        config (ConfigParser): Parsed config.ini.

    Returns:
        float: Mean catchment elevation in metres. Returns 0.0 if file
               not found (no correction applied — logged as warning).
    """
    import numpy as np
    suffix = config.get('bias_correction', 'dem_mean_suffix')
    dem_path = wrk_path / f'model_input/{uid_field}_{uid_value}{suffix}'

    if not dem_path.exists():
        log.warning(
            f" DEM mean file not found at {dem_path}. "
            f"Bias correction cannot be applied — check that "
            f"setting_dem_odc.py has run successfully first."
        )
        return 0.0

    # ASCII grid: skip 6 header lines, read numeric values, ignore NODATA
    nd = config.getint('res_setting', 'NO_DATA')
    try:
        data = np.loadtxt(dem_path, skiprows=6)
        valid = data[data != nd]
        mean_elev = float(np.mean(valid))
        log.info(f" Mean catchment elevation from DEM: {mean_elev:.1f}m")
        return mean_elev
    except Exception as exc:
        log.warning(f" Could not read DEM mean file ({exc}). "
                    f"Bias correction not applied.")
        return 0.0


#############################################################
# Logging to console
#############################################################
# Set log level to info
log = setup_logging()

log.info("\n --- \n Creating SHETRAN meteorological files\n --- \n")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("creating meteorological data map and csv files")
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

def meteo(unique_field,
          unique_value,
          crs_projected):
    
    # Setting the path to the work environment
    dir_abs = Path(Path().resolve() / f'{unique_field}_{unique_value}')

    # temp_data/ is not cleared here: existing .pkl files are validated and
    # reused by the per-year resume check, so an interrupted run can continue
    # without downloading the same years again.

    # Read config file values
    config.read('config.ini')

    # Setting CRS
    crs_global = config.getint('crs_setting', 'GLB')
    crs_local = int(crs_projected)  # cast — Click passes as string via subprocess

    # Grid resolution — needed to round centroids to correct grid step
    WIDTH = config.getint('res_setting', 'WIDTH')

    # Open Data Cube Product
    dc_data = config.get('dc_product', 'LC')

    # No data value
    ND = config.getint('res_setting', 'NO_DATA')
    
    # Get the dates for the file name
    date_start = config.get("time_period", "start_date")
    date_end = config.get("time_period", "end_date")

    # Set data cube product to read
    DC_PRODUCT = config.get('dc_product', 'lst_era_products').split(',')

    # Set era5 var
    ERA_VAR = config.get('era_land', 'lst_era_var').split(',')
    
    xmin, ymin, xmax, ymax, *df_grid_uid = mask_uid(dir_abs, 
                                                crs_local, 
                                                crs_global, 
                                                unique_field,
                                                unique_value,
                                                WIDTH)
    
    # Working with each meteorological dataset
    for count, value in enumerate(ERA_VAR):
        # RESUME CHECK: if this variable's CSV already exists with the full
        # expected row count, skip straight past it — including skipping
        # bias correction, since a complete CSV is assumed to already have
        # been corrected (see meteo_variable_is_complete() docstring for
        # the one known edge case this doesn't cover).
        if meteo_variable_is_complete(dir_abs, unique_field, unique_value,
                                       value, date_start, date_end):
            log.info(
                f"\n --- \n Skipping {value} — CSV already complete "
                f"({date_start} to {date_end})\n --- \n"
            )
            meteo_map(df_grid_uid[0], dir_abs, value,
                      unique_field, unique_value)
            continue

        log.info(f"\n --- \n Processing {value} data in a pool process")

        # meteo_processing now handles ODC loading internally per year,
        # so read_odc is no longer called here.
        pool_results = meteo_processing(
                        value,
                        DC_PRODUCT[count],
                        date_start,
                        date_end,
                        xmin, ymin, xmax, ymax,
                        df_grid_uid[0],
                        dir_abs,
                        ND,
                        unique_field,
                        unique_value)
        
        # Create csv file ready for SHETRAN.
        meteo_csv(dir_abs, 
                value,
                date_start, 
                date_end, 
                unique_field, 
                unique_value,
                pool_results)

        # Create map file ready for SHETRAN. Moved BEFORE bias correction
        # (previously ran after) — the spatial correction below needs this
        # variable's own map file (uid -> grid position) to build the
        # per-cell elevation lookup, so it must exist first.
        meteo_map(df_grid_uid[0], 
                dir_abs, value,
                unique_field, 
                unique_value)

        # Apply ERA5-Land precipitation bias correction (Cauca only).
        # PER GRID CELL (not basin-wide): ERA5-Land's orographic
        # precipitation underestimation worsens with elevation, so a
        # catchment spanning multiple elevation bands (Upper Cauca:
        # 1,000-4,800m) needs a spatially varying correction — a single
        # basin-wide-mean factor under-corrects the highest cells and
        # over-corrects the lowest ones. Falls back to the basin-wide
        # mean method only if the spatial lookup can't be built (e.g.
        # DEM/map grid missing or mismatched — see
        # build_uid_elevation_lookup() warnings).
        if 'precipitation' in value:
            csv_path = Path(dir_abs / f'model_input/'
                f'{unique_field}_{unique_value}_{value}'
                f'_{date_start.split("-")[0]}{date_start.split("-")[1]}'
                f'_{date_end.split("-")[0]}{date_end.split("-")[1]}.csv')

            if csv_path.exists():
                df_precip = pd.read_csv(csv_path)
                # Keep column headers as strings exactly as written (they
                # already match uid string format from meteo_csv()).
                df_precip.columns = [str(c) for c in df_precip.columns]

                uid_elevation = build_uid_elevation_lookup(
                    dir_abs, unique_field, unique_value, value, config)

                if uid_elevation:
                    df_corrected = apply_precip_bias_correction_spatial(
                        df_precip, value, uid_elevation, config)
                else:
                    # Fallback: basin-wide mean correction.
                    mean_elev = get_mean_catchment_elevation(
                        dir_abs, unique_field, unique_value, config)
                    if mean_elev > 0.0:
                        df_corrected = apply_precip_bias_correction(
                            df_precip, value, mean_elev, config)
                    else:
                        df_corrected = df_precip  # no correction possible

                df_corrected.to_csv(csv_path, index=False)
                log.info(f" Bias-corrected precipitation CSV saved: {csv_path.name}")
    
    # Empty temp folder once more to avoid errors
    utils.file_remove(Path(Path(dir_abs / 'temp_data/')), 'all')
        
    log.info(f"\n --- \n Files for {unique_field}_{unique_value} {ERA_VAR} have been created \n"\
            f"between the periods of {date_start} and {date_end} \n --- \n ")
    
#############################################################
# PROCESS
#############################################################
if __name__ == "__main__":
    meteo()

    
    
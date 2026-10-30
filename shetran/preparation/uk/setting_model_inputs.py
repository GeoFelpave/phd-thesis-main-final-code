# -*- coding: utf-8 -*-
"""==============================================================================
Title          :setting_model_inputs.py
Description    :Builds the SHETRAN input files for every catchment in a
               shapefile, UK validation catchments (Chapter 4), by running the preparation scripts in
               turn for each catchment: mask, DEM, land cover, lakes,
               climate and soil properties. Catchments are processed in
               parallel; each writes to its own folder.
Author         :Luis FP Velasquez
Date           :2023-09
Version        :1.1
Outputs        :<unique_field>_<id>/model_input/ for each catchment
Usage          :python setting_model_inputs.py
                --ctchmnt_path=<catchments shapefile>
                --unique_field=NRFA
               Run from this folder: reads config.ini and
               catchments_crs_info.csv (projected CRS per catchment).
Notes          :v1.1 - catchments processed in parallel
               (ProcessPoolExecutor); keep max_workers below the CPU count.
=============================================================================="""
# =============================================================================
# Packages - Libraries
# =============================================================================
import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon
import subprocess
from pathlib import Path
import logging
import click
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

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

def catchm_ids(path_shp:str, 
            uid_field:str
            ):
    
    # Read shp file to geopandas dataframe
    catchm = gpd.read_file(Path(path_shp))
    
    # Return list of unique catchment ids
    uid_lst = catchm[uid_field].to_list()

    # De-duplicate while preserving first-seen order. Without this, a
    # shapefile with two rows sharing the same uid_field value (multi-
    # polygon catchments split into separate features, or a genuine data
    # entry duplicate) causes ProcessPoolExecutor to submit that catchment
    # TWICE — two processes writing to the same folder simultaneously,
    # which can corrupt each other's in-progress temp files (observed:
    # one process's meteo_processing() call wiping another's .pkl files
    # mid-run, causing FileNotFoundError).
    seen = set()
    deduped_lst = []
    n_duplicates = 0
    for uid in uid_lst:
        if uid in seen:
            n_duplicates += 1
            continue
        seen.add(uid)
        deduped_lst.append(uid)

    if n_duplicates:
        log.warning(
            f"\n --- \n Source shapefile has {n_duplicates} duplicate "
            f"{uid_field} value(s) — each catchment will only be "
            f"processed once. If these represent genuine separate "
            f"features (e.g. multi-polygon catchments split across rows), "
            f"consider dissolving them in the source shapefile instead of "
            f"relying on this de-duplication.\n --- \n"
        )

    return deduped_lst

def create_catchm_shp(path_shp,
                    active_path, 
                    uid_field,
                    uid_value
                    ):
    
    # Read shp file to geopandas dataframe
    catchm = gpd.read_file(Path(path_shp))

    # Some shapefiles use an ESRI WKT format in their .prj that pyproj cannot
    # auto-match to an EPSG code, so geopandas returns crs=None.
    # If that happens, read the CRS directly from the .prj file so that the
    # individual catchment shapefiles are written WITH a valid .prj.
    # Without this, every downstream script sees crs=None and falls back to
    # the wrong CRS, causing reprojection failures or inf coordinates.
    if catchm.crs is None:
        prj_path = Path(str(path_shp).replace('.shp', '.prj'))
        if prj_path.exists():
            try:
                from pyproj import CRS as ProjCRS
                prj_crs = ProjCRS.from_wkt(prj_path.read_text())
                catchm = catchm.set_crs(prj_crs)
                log.info(
                    f'\n --- \n Source shapefile has no auto-detected CRS. '
                    f'Assigned from .prj: {prj_crs.name}\n --- \n'
                )
            except Exception as e:
                log.warning(f'Could not read CRS from .prj: {e}')

    # query geopandas with all data
    if isinstance(uid_value, str):
        exp = f'{uid_field} == "{uid_value}"'
    else:
        exp = f'{uid_field} == {uid_value}'
        
    final_gpd = catchm.query(exp)
    
    # create individual files
    final_gpd.to_file(Path(active_path / f'{uid_field}_{uid_value}.shp'))

def folder_struct(lst_uid:list, 
                wrk_path:str,
                path_shp:str, 
                uid_field:str
                ):
    
    # Go through uid creating the folders needed
    new_lst_uid = []
    for uid in lst_uid:
        
        uid_path = Path(wrk_path / f'{uid_field}_{uid}')
        
        # Check if folder exist and create if it doesn't exist
        if uid_path.exists() is False:
            # create top folder
            Path(uid_path).mkdir(parents=True, exist_ok=True)
            
            # create subfolders
            Path(Path(uid_path / 'active_data')).mkdir(parents=True, exist_ok=True)
            Path(Path(uid_path / 'model_input')).mkdir(parents=True, exist_ok=True)
            Path(Path(uid_path / 'temp_data')).mkdir(parents=True, exist_ok=True)

            # save individual catchments
            log.info(f"\n --- \n Create catchment Shapefile for {uid_field}:{uid}\n --- \n")
            create_catchm_shp(path_shp, Path(uid_path / 'active_data'),uid_field,uid)
        
        # Check if the model_input folder has the right number of files
        '''This is needed in case of re-running the script
        SHETRAN needs 13 files as input'''
        flag = len(list(Path(Path(uid_path / 'model_input')).iterdir()))
        if flag != 13:
            new_lst_uid.append(uid)
    
    log.info("\n --- \n Created new list of uid in case of re-run\n --- \n")
    return new_lst_uid
    

def crs(main_dir, uid_field):
    
    # read crs config file
    crs_file = Path(main_dir / 'catchments_crs_info.csv')
    
    # set dataframe with the data
    crs_df = pd.read_csv(crs_file)
    crs_df = crs_df.astype(str) # datframe elements need to be strings
    crs_df.columns = ['COUNTRY', uid_field, 'UTM CRS', 'EPSG']
    ref_dict = dict(zip(crs_df[uid_field], crs_df['EPSG']))
    
    # set final dictionary {catch_id: epsg}
    return ref_dict
    

def _acquire_catchment_lock(uid_path: Path) -> bool:
    """Prevent two processes from ever working the same catchment at once.

    This addresses a real, repeatedly-observed failure mode: after killing
    and restarting this pipeline (which happens often during debugging —
    Ctrl+C, `kill`, laptop sleep/power loss), a subprocess sometimes
    survives the kill and keeps running. A fresh invocation of this script
    then sees that catchment's model_input folder still has <13 files
    (since it's still legitimately, currently being worked on) and queues
    it AGAIN — two processes end up writing to the same folder
    simultaneously, corrupting each other's in-progress temp files.

    Uses an atomic exclusive file create (fails if the file already
    exists) so there's no race window between checking and creating.
    Stores the PID inside so a stale lock from a genuinely-dead process
    (confirmed via os.kill(pid, 0)) can be detected and cleared safely,
    rather than a lock file permanently blocking all future runs.

    Returns:
        bool: True if the lock was acquired (safe to proceed), False if
            another live process already holds it (skip this catchment).
    """
    import os
    lock_path = uid_path / '.processing.lock'

    if lock_path.exists():
        try:
            other_pid = int(lock_path.read_text().strip())
            os.kill(other_pid, 0)  # raises OSError if that PID is dead
            # PID is alive — genuinely still being processed elsewhere.
            return False
        except (ValueError, ProcessLookupError, OSError):
            # Lock file is stale (empty/corrupt, or PID no longer exists)
            # — safe to clear and proceed.
            log.warning(
                f" Found stale lock at {lock_path} (process no longer "
                f"running) — clearing it and proceeding."
            )
            lock_path.unlink(missing_ok=True)

    try:
        # O_EXCL makes this atomic: fails if another process created the
        # file in the split second since our check above.
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, 'w') as f:
            f.write(str(os.getpid()))
        return True
    except FileExistsError:
        return False


def _release_catchment_lock(uid_path: Path) -> None:
    lock_path = uid_path / '.processing.lock'
    lock_path.unlink(missing_ok=True)


def process_catchment(uid, unique_field, crs_local, dir_abs):
    """Run all SHETRAN input scripts for a single catchment.

    Each catchment writes exclusively to its own subdirectory so this
    function is safe to call concurrently from multiple processes — with
    the exception of the SAME catchment being processed twice at once,
    which is now prevented by a lock file (see _acquire_catchment_lock).

    Args:
        uid (str): Catchment unique identifier value.
        unique_field (str): Field name used as unique id.
        crs_local (str | int): EPSG code for the projected CRS.
        dir_abs (Path): Absolute path to the working directory.

    Returns:
        str: uid of the completed catchment, or None if skipped because
            another process already holds the lock for it.

    Raises:
        subprocess.CalledProcessError: If any sub-script exits with a
            non-zero return code (check=True propagates the error).
    """
    import time as _time

    uid_path = Path(dir_abs / f'{unique_field}_{uid}')

    if not _acquire_catchment_lock(uid_path):
        print(
            f"\n[{uid}] ⏭ Skipping — another process is already working "
            f"on this catchment (lock held).", flush=True
        )
        return None

    try:
        t_start = _time.time()
        print(f"\n[{uid}] ▶ Starting catchment processing", flush=True)

        basin_path = Path(dir_abs / f'{unique_field}_{uid}/active_data/{unique_field}_{uid}.shp')

        scripts = [
            ('setting_mask_odc.py', [
                f'--ctchmnt_path={basin_path}',
                f'--unique_field={unique_field}',
                f'--crs_projected={crs_local}',
            ]),
            ('setting_dem_odc.py', [
                f'--unique_field={unique_field}',
                f'--unique_value={uid}',
                f'--crs_projected={crs_local}',
            ]),
            ('setting_land_cover_odc.py', [
                f'--unique_field={unique_field}',
                f'--unique_value={uid}',
                f'--crs_projected={crs_local}',
            ]),
            ('setting_lakes_odc.py', [
                f'--unique_field={unique_field}',
                f'--unique_value={uid}',
                f'--crs_projected={crs_local}',
            ]),
            ('setting_climate_variables_odc.py', [
                f'--unique_field={unique_field}',
                f'--unique_value={uid}',
                f'--crs_projected={crs_local}',
            ]),
            ('setting_soil_properties_odc.py', [
                f'--unique_field={unique_field}',
                f'--unique_value={uid}',
                f'--crs_projected={crs_local}',
            ]),
        ]

        for script, args in scripts:
            print(f"[{uid}] ► {script}", flush=True)
            subprocess.run(['python', script] + args, check=True,
                            cwd=Path(__file__).resolve().parent)
            print(f"[{uid}] ✓ {script} done", flush=True)

        elapsed = _time.time() - t_start
        print(f"[{uid}] ▶ All scripts complete in {elapsed/60:.1f} min", flush=True)
        return uid
    finally:
        # Always release the lock, even if a script raised an exception —
        # otherwise one failed catchment would permanently block all
        # future runs from ever retrying it.
        _release_catchment_lock(uid_path)


#############################################################
# Logging to console
#############################################################
# Set log level to info
log = setup_logging()

log.info("\n --- \n Creating model input files\n --- \n")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("creating input files")
@click.option("--ctchmnt_path", 
            default=None, 
            help="Enter the complete path to the folder with the catchments .shp files")
@click.option("--unique_field", 
            default='HYBAS_ID', 
            help="Enter the field to be used as unique ids - if using "
                "HydroSHEDS then HYBAS_ID will be used as default")

def shetran_inputs(ctchmnt_path,
                unique_field):
    
    # Setting the path to the work environment
    dir_abs = Path().resolve()
    
    ################################
    # PROCESS
    ################################

    # Get uid
    uid_lst = catchm_ids(ctchmnt_path, unique_field)
    
    # # Set up folder structure and new uid_list in case of a re-rung
    log.info("\n --- \n Setting folder structure\n --- \n")
    uid_lst =  folder_struct(uid_lst, dir_abs, ctchmnt_path, unique_field)
    
    # Built CRS dictionary
    'This is needed if catchment are in different CRS systems'
    crs_dict = crs(dir_abs, unique_field)
    print(crs_dict)
    
    # ################################
    # CREATING INPUTS — parallel across catchments
    # ################################
    # Each catchment writes exclusively to its own subdirectory, so there are
    # no shared-file conflicts between workers.
    #
    # TUNING NOTE: The climate script spawns its own inner Pool(n_cpu-1) per
    # catchment. Set max_workers so that:
    #   max_workers * (cpu_count - 1)  <=  cpu_count
    # A safe default is 2; raise it if the climate pool size is reduced.
    cpu_count = multiprocessing.cpu_count()

    # The climate script no longer uses an inner Pool (replaced with single-
    # process nearest-neighbour lookup). The soil script uses a small inner
    # ThreadPoolExecutor(max_workers=3) which is I/O-bound and doesn't
    # compete heavily for CPU. Safe to run more catchments in parallel.
    #
    # ── TUNING ───────────────────────────────────────────────────────────────
    # Set MAX_CATCHMENT_WORKERS to control how many catchments run in parallel.
    # Each catchment is I/O-bound (S3 reads) so more workers than physical cores
    # is fine. Recommended starting points:
    #   2  — safe on any machine, guaranteed 2 parallel catchments
    #   4  — good for 6+ core machines
    #  10  — maximum (avoids memory pressure from many simultaneous ODC loads)
    # The auto formula below uses cpu_count - 2, capped at 10.
    # Override by replacing the line below with e.g.: MAX_CATCHMENT_WORKERS = 2
    # ─────────────────────────────────────────────────────────────────────────
    # MAX_CATCHMENT_WORKERS = max(2, min(10, cpu_count - 2))
    MAX_CATCHMENT_WORKERS = 1

    log.info(f"\n --- \n Processing {len(uid_lst)} catchment(s) "
             f"with max_workers={MAX_CATCHMENT_WORKERS} "
             f"(cpu_count={cpu_count})\n --- \n")

    # Build (uid, crs_local) pairs up front so the executor only receives
    # plain serialisable values (no geopandas/config objects).
    uid_crs_pairs = []
    for uid in uid_lst:
        uid_int = int(uid)  # strip leading zeros; works for numeric IDs only
        crs_local = crs_dict.get(str(uid_int))
        uid_crs_pairs.append((uid, crs_local))

    with ProcessPoolExecutor(max_workers=MAX_CATCHMENT_WORKERS) as executor:
        futures = {
            executor.submit(process_catchment, uid, unique_field, crs_local, dir_abs): uid
            for uid, crs_local in uid_crs_pairs
        }
        for future in as_completed(futures):
            uid = futures[future]
            try:
                completed_uid = future.result()
                log.info(f"\n ✓ Catchment {completed_uid} completed successfully\n")
            except subprocess.CalledProcessError as exc:
                log.error(f"\n ✗ Catchment {uid} failed: {exc}\n")
                
#############################################################
# PROCESS
#############################################################
if __name__ == "__main__":
    shetran_inputs()

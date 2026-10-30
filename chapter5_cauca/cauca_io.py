# -*- coding: utf-8 -*-
"""==============================================================================
Title          :cauca_io.py
Description    :Shared functions and constants for the Chapter 5 scripts
               (also used by Chapter 6): loading SHETRAN discharge and
               mass-balance output, reading ESRI ASCII grids and
               LibraryFile.xml, and reading the shegraph HDF5 output.
Author         :Luis FP Velasquez

Features of the Cauca SHETRAN files that the loaders handle:
  - in the mask grid, active cells are 0 and NODATA is -9999
  - the yllcorner in _lc.txt is offset by (nrows-1)*cellsize, so land cover
    is indexed against the mask instead
  - the mass-balance time axis is not exactly 24-hourly
  - the HDF5 file stores one spatial slab per time step, so reading one
    cell's time series decompresses the whole file
  - HDF5 group names begin with two spaces
=============================================================================="""
import logging
import re
import struct
import xml.etree.ElementTree as ET
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# Zone definitions — IDEAM Zona Hidrografica 26
#
# Source: phd-thesis-main/Chapter3/chapter3.tex, tab:cauca_zones (the LIVE
# thesis, last edited 2026-09-17), corroborated by GIS_Task_Checklist_Ch4_5_6.md
# section 2 and verified by summing AREA_HA over the 36-subzone shapefile:
#   upper 6,093 km2 | middle 24,401 km2 | lower 15,277 km2 | total 45,771 km2
# against the thesis's ~6,100 / ~24,400 / ~15,300 / ~45,800.
#
# NOTE a superseded copy of chapter3.tex under archive/20260216/ gives a
# different and wrong split (upper 2601-2604 / middle 2605-2613 /
# lower 2614-2619, summing to the old 63,300 km2 physical-basin figure).
# Do not use it. Code 2623 is not assigned in IDEAM's codification.
# =============================================================================
ZONE_CODES = {
    'upper':  set(range(2601, 2607)),
    'middle': set(range(2607, 2620)) | {2622} | set(range(2627, 2638)),
    'lower':  {2620, 2621, 2624, 2625, 2626},
}
ZONE_ORDER = ['upper', 'middle', 'lower']

ALL_SUBZONE_CODES = sorted(set(range(2601, 2638)) - {2623})   # 36 subzones

# Documented per-zone climatology, used only to flag modelled output as
# consistent or inconsistent, never to alter it. Rainfall and elevation from
# Chapter 3 (Table tab:cauca_zones); specific discharge and runoff coefficient
# from the literature (Mosquera 2023 paramo range for Upper; Restrepo 2006 for
# Middle/Lower).
DOCUMENTED_CLIMATOLOGY = {
    'upper':  {'p_mm_yr': (2000, 4000), 'elev_m': (1000, 4800),
               'q_spec_l_s_km2': 60, 'runoff_coef': 0.67},
    'middle': {'p_mm_yr': (1500, 2000), 'elev_m': (500, 1500),
               'q_spec_l_s_km2': 35, 'runoff_coef': 0.57},
    'lower':  {'p_mm_yr': (1200, 1800), 'elev_m': (200, 800),
               'q_spec_l_s_km2': 25, 'runoff_coef': 0.42},
}

# Bimodal ITCZ-driven seasonality (Poveda 2006, via chapter3.tex study-area
# section). Chapter 5 must use this, not a Northern-Hemisphere DJF/JJA split.
WET_SEASONS = {'primary': (4, 5), 'secondary': (10, 11)}       # Apr-May, Oct-Nov
DRY_SEASONS = {'primary': (12, 1, 2), 'secondary': (6, 7, 8)}  # Dec-Feb, Jun-Aug

# ENSO reference years (strong events used in Section 5.2).
# El Nino -> reduced rainfall and discharge; La Nina -> increased.
ENSO_YEARS = {
    'el_nino':  [(1997, 1998), (2015, 2016)],
    'la_nina':  [(1999, 2000), (2010, 2011)],
}

# Thresholds defined in the source documents. A threshold not listed here
# is left as NaN with a logged warning.
DRY_SEASON_Q_FRACTION = 0.50   # month is "dry" if mean Q < 50% of annual mean
DROUGHT_YEAR_FRACTION = 0.80   # year is a "drought" if annual Q < 80% of mean
TREND_SIGNIFICANCE_P = 0.05
DROUGHT_SPLIT_YEAR = 2005      # 1990-2004 vs 2005-2020

# Elevation bands of the original ERA5-Land precipitation correction (Manz et
# al. 2017, -10% to -25% across 302 Andean gauges; Chapter 3). These upward
# factors were later withdrawn and replaced by the CHIRPS-anchored correction
# (see precip_correction_audit.py); the band edges are still used by
# precip_station_inventory.py. No band is defined below 1,000 m.
ERA5_CORRECTION_BANDS = [
    ((1000, 2000), 1.12),
    ((2000, 3500), 1.15),
    ((3500, None), 1.18),
]
ERA5_CORRECTION_UNDEFINED_BELOW_M = 1000

SNOWMELT_DEGREE_DAY_FACTOR = 0.0002   # mm s-1 degC-1, chapter3.tex line 633

# Model origin, from <StartYear>/<StartMonth>/<StartDay> in every LibraryFile
# and from the first row of every discharge file.
MODEL_ORIGIN = pd.Timestamp('1980-01-01')

NODATA_ASCII = -9999.0
NODATA_HDF5 = -1.0            # the shegraph sentinel is -1.0, not -9999

# Printed in place of any statistic the source documents leave undefined, or
# that too small an n makes meaningless, with a logged warning.
NOT_COMPUTABLE_TEXT = 'not computable'

# Land-cover class codes, from the 6-class <VegetationDetail> scheme in every
# LibraryFile. Class 5 does not occur in any of the four available subzones.
LAND_COVER_LABELS = {
    1: 'Arable', 2: 'BareGround', 3: 'GrassParamo',
    4: 'Forest', 5: 'FloodedVegetation', 6: 'Urban',
}

log = logging.getLogger(__name__)


def setup_logging(level=logging.INFO):
    """Module-level logger with a single stream handler, matching Chapter 4."""
    logger = logging.getLogger(__name__)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(levelname)s %(message)s'))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# =============================================================================
# Subzone discovery and zone assignment
# =============================================================================
def zone_for_subzone(code):
    """Map an IDEAM subzone code (int or str) to 'upper'/'middle'/'lower'.

    Returns None for a code outside Zona Hidrografica 26 (including 2623,
    which IDEAM does not assign), and logs it rather than guessing.
    """
    code = int(code)
    for zone, codes in ZONE_CODES.items():
        if code in codes:
            return zone
    log.warning(f" subzone {code} is not in any Cauca zone (Zona 26 is "
                f"2601-2637 with 2623 unassigned) — zone left as None")
    return None


def subzone_code(subzone_dir):
    """Extract the numeric subzone code from a directory name like SZH_2601."""
    m = re.search(r'(\d{4})', Path(subzone_dir).name)
    if not m:
        raise ValueError(f"no 4-digit subzone code in {subzone_dir!r}")
    return int(m.group(1))


# A subzone directory is only usable once SHETRAN has finished and the outputs
# have finished copying. Runs arrive incrementally (and over a slow external
# volume), so a half-copied directory is a normal state, not an error — but it
# must not reach the loaders, where it surfaces as an opaque
# "no file matching 'mass_balance'" from file_to_read().
REQUIRED_OUTPUTS = ('mass_balance', 'discharge_sim_regulartimestep')


def subzone_dir_is_complete(d, required=REQUIRED_OUTPUTS):
    """(bool, list of missing identifiers) for one subzone directory."""
    model_input = Path(d) / 'model_input'
    if not model_input.is_dir():
        return False, ['model_input/']
    names = [p.name for p in model_input.iterdir() if p.is_file()]
    missing = [r for r in required if not any(r in n for n in names)]
    return (not missing), missing


def find_subzone_dirs(data_path, unique_field='SZH', require_complete=True):
    """Sorted subzone directories under data_path whose name starts with
    unique_field. Mirrors Chapter 4's find_catchment_dirs().

    By default only COMPLETE directories are returned. An incomplete one is
    skipped with a warning naming what is missing, so a partially-copied or
    still-running subzone is reported rather than crashing the pipeline at a
    later, less obvious point. Pass require_complete=False to see every
    directory regardless.
    """
    root = Path(data_path)
    if not root.is_dir():
        raise FileNotFoundError(f"data path does not exist: {root}")
    dirs = sorted(p for p in root.iterdir()
                  if p.is_dir() and p.name.startswith(unique_field))
    if not dirs:
        log.warning(f" no subzone directories starting with {unique_field!r} "
                    f"under {root}")
        return dirs
    if not require_complete:
        return dirs

    keep, skipped = [], []
    for d in dirs:
        ok, missing = subzone_dir_is_complete(d)
        (keep if ok else skipped).append(d if ok else (d, missing))

    # Existence is not enough: a SHETRAN run that CRASHES still leaves a
    # discharge file, just a short one. SZH_2612 died at 1980-04-23 with a
    # Fortran stack trace and produced 114 days instead of 14,975 — which
    # passed a file-existence check and then corrupted every zone statistic
    # downstream. The full length is taken as the modal row count across the
    # subzones present, so no magic constant is needed and the test
    # self-calibrates as more runs arrive.
    counts = {}
    for d in keep:
        try:
            f = file_to_read('discharge_sim_regulartimestep',
                             shetran_output_files(Path(d) / 'model_input'))
            with open(f) as fh:
                counts[d] = sum(1 for _ in fh)
        except (FileNotFoundError, OSError):
            counts[d] = 0
    if counts:
        full = max(set(counts.values()), key=list(counts.values()).count)
        short = [d for d, n in counts.items() if n < full]
        for d in short:
            log.warning(f" {d.name}: TRUNCATED run — discharge has "
                        f"{counts[d]} rows against {full} elsewhere. The run "
                        f"did not finish (check run_progress.log for a crash "
                        f"trace). Skipped.")
        keep = [d for d in keep if d not in short]
        skipped += [(d, ['a complete discharge record']) for d in short]

    # A run can finish with the right number of rows and still be unusable.
    # SZH_2620 produced 11,322 daily values of EXACTLY zero while its mass
    # balance recorded 93,038 mm of precipitation: water entered, some
    # evaporated, and nothing reached the outlet. That is a routing failure,
    # not a dry catchment, and a row-count test cannot see it. It reached the
    # water balance and crashed it on a divide-by-zero three functions later.
    degenerate = []
    for d in list(keep):
        try:
            f = file_to_read('discharge_sim_regulartimestep',
                             shetran_output_files(Path(d) / 'model_input'))
            tot = 0.0
            with open(f) as fh:
                next(fh); next(fh)
                for i, line in enumerate(fh):
                    if i > 2000:
                        break
                    parts = line.rsplit(',', 1)
                    if len(parts) == 2:
                        try:
                            tot += float(parts[1])
                        except ValueError:
                            pass
            if tot <= 0.0:
                degenerate.append(d)
        except (FileNotFoundError, OSError, StopIteration):
            continue
    for d in degenerate:
        log.warning(f" {d.name}: DEGENERATE run — simulated discharge is zero "
                    f"at every timestep while the mass balance records "
                    f"precipitation. Nothing reaches the outlet, so this is a "
                    f"routing failure rather than a dry catchment. Skipped.")
    if degenerate:
        keep = [d for d in keep if d not in degenerate]
        skipped += [(d, ['a non-zero discharge record']) for d in degenerate]

    for d, missing in skipped:
        if ('a complete discharge record' in missing
                or 'a non-zero discharge record' in missing):
            continue
        log.warning(f" {d.name}: INCOMPLETE, skipped — missing "
                    f"{', '.join(missing)}. Still copying, or the run has not "
                    f"finished.")
    if skipped:
        log.warning(f" {len(keep)} of {len(dirs)} subzone directories are "
                    f"usable; re-run once the rest have landed.")
    return keep


def shetran_output_files(outputs_path):
    """Every file under a path, recursively. Matches Chapter 4."""
    return [p for p in Path(outputs_path).glob('**/*') if p.is_file()]


def file_to_read(ref_str, lst_file_paths):
    """First path whose filename contains ref_str."""
    for p in lst_file_paths:
        if ref_str in Path(p).name:
            return p
    raise FileNotFoundError(f"no file matching {ref_str!r}")


# =============================================================================
# Discharge
#
# Same reader as Chapter 4. Each subzone gives 14,975 daily rows,
# 1980-01-01 to 2020-12-30, with no NaNs. Line 1 is descriptive, line 2 is the
# header, and each row carries an ISO8601 date, so dates are not inferred from
# the row count.
# =============================================================================
def simulated_disch(file_identifier, files_lst, date_start, date_end):
    """Load a SHETRAN simulated-discharge CSV into ['date', 'Discharge'].

    date_end is EXCLUSIVE, matching Chapter 4. Warns loudly if the date filter
    yields nothing, which is the signature of a start-date mismatch.
    """
    f = file_to_read(file_identifier, files_lst)
    df = pd.read_csv(f, skiprows=1)
    df.columns = ['date', 'time_hours', 'Discharge']
    df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d %H:%M:%S')
    df['Discharge'] = pd.to_numeric(df['Discharge'], errors='coerce')
    df = df[df['date'].between(pd.Timestamp(date_start),
                               pd.Timestamp(date_end) - timedelta(days=1))]
    if df.empty:
        log.warning(f" {Path(f).name}: 0 rows in [{date_start}, {date_end}). "
                    f"The run starts {MODEL_ORIGIN.date()} — check the "
                    f"requested window, not the file.")
    return df[['date', 'Discharge']].reset_index(drop=True)


def apply_warmup_exclusion(df, analysis_start_date):
    """Drop rows before analysis_start_date. Pass None or '' to disable.

    Applied after loading. The default, 1990-01-01, matches Chapter 4 and
    gives 11,322 days.
    """
    if not analysis_start_date:
        return df
    before = len(df)
    df = df[df['date'] >= pd.Timestamp(analysis_start_date)].reset_index(drop=True)
    log.info(f"   warm-up exclusion to {analysis_start_date}: "
             f"dropped {before - len(df)} rows, {len(df)} remain")
    return df


def load_subzone_discharge(subzone_dir, date_start, date_end,
                           analysis_start_date=None,
                           shetran_disch_file='discharge_sim_regulartimestep'):
    """Convenience wrapper: (code, zone, df) for one subzone directory."""
    code = subzone_code(subzone_dir)
    files = shetran_output_files(Path(subzone_dir) / 'model_input')
    df = simulated_disch(shetran_disch_file, files, date_start, date_end)
    df = apply_warmup_exclusion(df, analysis_start_date)
    return code, zone_for_subzone(code), df


# =============================================================================
# Mass balance
#
# Format: line 1 descriptive ("Spatially Averaged Totals (mm) over the
# simulation"), line 2 the header, then one row per printed timestep.
# The Cumulative_* columns are cumulative totals in mm and must be DIFFERENCED
# for annual or seasonal values. The five *_Storage columns are instantaneous
# state, not cumulative.
#
# The Time(Hours) axis is not an exact 24 h grid: it starts at 0.050 and drifts
# (ending at 359400.05-359400.20 depending on subzone) because SHETRAN's
# adaptive inner timestep lands slightly off the print boundary. Mapping to
# dates therefore rounds hours/24 rather than assuming exact multiples.
# =============================================================================
CUMULATIVE_COLUMNS = [
    'Cumulative_Precipitation', 'Cumulative_Canopy_Evaporation',
    'Cumulative_Soil_Evaporation', 'Cumulative_Transpiration',
    'Cumulative_Aquifer_Flow', 'Cumulative_Discharge',
]
STORAGE_COLUMNS = [
    'Canopy_Storage', 'Snow_Storage', 'Subsurface_Storage',
    'Land_Surface_Storage', 'Channel_Storage',
]
ET_COMPONENTS = ['Cumulative_Canopy_Evaporation',
                 'Cumulative_Soil_Evaporation',
                 'Cumulative_Transpiration']


def mass_balance(subzone_dir, file_identifier='mass_balance'):
    """Load a SHETRAN mass-balance CSV, adding a real 'date' column.

    Returns the full frame with cumulative totals as-loaded (mm) plus:
      date  — MODEL_ORIGIN + round(Time(Hours)/24) days
      ET_cumulative — canopy + soil evaporation + transpiration
    """
    files = shetran_output_files(Path(subzone_dir) / 'model_input')
    f = file_to_read(file_identifier, files)
    df = pd.read_csv(f, skiprows=1)
    df.columns = [c.strip() for c in df.columns]
    hours = df['Time(Hours)'].astype(float)
    day_index = np.rint(hours / 24.0).astype(int)
    df['date'] = MODEL_ORIGIN + pd.to_timedelta(day_index, unit='D')
    df['ET_cumulative'] = df[ET_COMPONENTS].sum(axis=1)

    if df['date'].duplicated().any():
        n = int(df['date'].duplicated().sum())
        log.warning(f" {Path(f).name}: {n} duplicate date(s) after rounding "
                    f"the non-uniform hour axis — keeping the last per date")
        df = df.drop_duplicates(subset='date', keep='last')
    return df.reset_index(drop=True)


def water_balance_totals(df_mb, date_start=None, date_end=None):
    """Mean annual water balance (mm/yr) over a window, by differencing the
    cumulative columns between the first and last rows in range.

    Returns a dict with p_mm_yr, et_mm_yr, q_mm_yr, the three ET components,
    aquifer_mm_yr, storage change, runoff coefficient, ET/P and n_years.
    Differencing endpoints — not summing — is what these columns require.
    """
    d = df_mb
    if date_start is not None:
        d = d[d['date'] >= pd.Timestamp(date_start)]
    if date_end is not None:
        d = d[d['date'] < pd.Timestamp(date_end)]
    if len(d) < 2:
        log.warning(" water_balance_totals: fewer than 2 rows in window")
        return {}

    first, last = d.iloc[0], d.iloc[-1]
    years = (last['date'] - first['date']).days / 365.25
    if years <= 0:
        return {}

    def rate(col):
        return (last[col] - first[col]) / years

    p = rate('Cumulative_Precipitation')
    et = rate('ET_cumulative')
    q = rate('Cumulative_Discharge')
    # Storage change is a state difference, not a cumulative difference.
    ds = sum(last[c] - first[c] for c in STORAGE_COLUMNS) / years

    return {
        'n_years': round(years, 2),
        'date_start': first['date'].strftime('%Y-%m-%d'),
        'date_end': last['date'].strftime('%Y-%m-%d'),
        'p_mm_yr': p,
        'et_mm_yr': et,
        'q_mm_yr': q,
        'canopy_evap_mm_yr': rate('Cumulative_Canopy_Evaporation'),
        'soil_evap_mm_yr': rate('Cumulative_Soil_Evaporation'),
        'transpiration_mm_yr': rate('Cumulative_Transpiration'),
        'aquifer_flow_mm_yr': rate('Cumulative_Aquifer_Flow'),
        'storage_change_mm_yr': ds,
        'runoff_coef': q / p if p else np.nan,
        'et_over_p': et / p if p else np.nan,
        'closure_residual_mm_yr': p - et - q - ds,
    }


# =============================================================================
# ESRI ASCII grids
#
# Two features of the Cauca grids:
#  1. _mask.txt holds only 0 (in-catchment) and -9999 (NODATA). Active cells
#     are "not NODATA"; `mask != 0` would exclude everything.
#  2. _lc.txt's yllcorner is offset from the other five grids by exactly
#     (nrows-1)*cellsize — the signature of computing it from the first
#     (northernmost) row's lower edge instead of the last. Offsets observed:
#     2601 50,000 / 2605 38,500 / 2606 42,000 / 2611 30,000, matching
#     (nrows-1)*500 exactly in each case. As in Chapter 4, only this exact
#     pattern is accepted, not a general mismatch.
# =============================================================================
GEOREF_KEYS = ['ncols', 'nrows', 'xllcorner', 'yllcorner', 'cellsize']


def read_esri_ascii(path):
    """Read a 6-line-header ESRI ASCII grid into (header_dict, 2-D array).

    Row 0 of the array is the NORTHERNMOST row, per the ASCII grid convention.
    """
    header = {}
    with open(path) as fh:
        for _ in range(6):
            key, value = fh.readline().split()
            header[key.lower()] = float(value)
    array = np.loadtxt(path, skiprows=6)
    if array.shape != (int(header['nrows']), int(header['ncols'])):
        raise ValueError(f"{Path(path).name}: data shape {array.shape} does "
                         f"not match header {int(header['nrows'])}x"
                         f"{int(header['ncols'])}")
    return header, array


def active_mask(mask_header, mask_array):
    """Boolean array of in-catchment cells: simply "not NODATA".

    SHETRAN marks in-catchment cells with 0, the opposite of the usual
    1-is-active convention, so a `!= 0` test would remove the catchment.
    The Cauca _mask.txt files contain only 0 and -9999.
    """
    return mask_array != mask_header.get('nodata_value', NODATA_ASCII)


def _lc_yllcorner_offset_is_known_bug(lc_header, ref_header):
    """True if lc's yllcorner differs from the reference by exactly
    (nrows-1)*cellsize and everything else matches (the known header
    offset).
    """
    if any(not np.isclose(lc_header[k], ref_header[k])
           for k in GEOREF_KEYS if k != 'yllcorner'):
        return False
    offset = lc_header['yllcorner'] - ref_header['yllcorner']
    expected = (ref_header['nrows'] - 1) * ref_header['cellsize']
    return bool(np.isclose(offset, expected))


def read_subzone_grids(subzone_dir, grids=('dem_mean', 'dem_min', 'mask',
                                           'lc', 'subsurface', 'lakes')):
    """Read a subzone's ESRI grids, checking georeferencing consistency.

    Returns {name: (header, array)} for every grid that is safe to index
    against the mask. A grid whose header disagrees with the mask's on
    anything other than the known _lc yllcorner bug is DROPPED with a warning
    naming the differing keys, rather than silently misaligned.
    """
    files = shetran_output_files(Path(subzone_dir) / 'model_input')
    out, ref = {}, None

    mask_path = file_to_read('_mask.txt', files)
    ref, mask_array = read_esri_ascii(mask_path)
    out['mask'] = (ref, mask_array)

    for name in grids:
        if name == 'mask':
            continue
        try:
            path = file_to_read(f'_{name}.txt', files)
        except FileNotFoundError:
            log.warning(f" {Path(subzone_dir).name}: no _{name}.txt")
            continue
        header, array = read_esri_ascii(path)

        differing = [k for k in GEOREF_KEYS
                     if not np.isclose(header[k], ref[k])]
        if not differing:
            out[name] = (header, array)
            continue

        if differing == ['yllcorner'] and _lc_yllcorner_offset_is_known_bug(header, ref):
            log.info(f"   {Path(subzone_dir).name}/_{name}.txt: known "
                     f"yllcorner header bug detected (offset "
                     f"{header['yllcorner'] - ref['yllcorner']:.0f} m = "
                     f"(nrows-1)*cellsize) — indexing directly against the "
                     f"mask")
            out[name] = (header, array)
        else:
            log.warning(f" {Path(subzone_dir).name}/_{name}.txt: "
                        f"georeferencing differs from the mask on "
                        f"{differing} and does not match the known "
                        f"(nrows-1)*cellsize pattern — DROPPED, dependent "
                        f"statistics will be NaN")
    return out


def subzone_area_km2_from_mask(mask_header, mask_array):
    """Catchment area from active cell count and cellsize."""
    n = int(active_mask(mask_header, mask_array).sum())
    return n * mask_header['cellsize'] ** 2 / 1e6


def land_cover_mix(grids):
    """Percentage of active cells in each land-cover class.

    Returns {} if _lc was dropped by read_subzone_grids().
    """
    if 'lc' not in grids:
        log.warning(" land_cover_mix: _lc unavailable, returning {}")
        return {}
    mask_header, mask_array = grids['mask']
    lc_header, lc_array = grids['lc']
    act = active_mask(mask_header, mask_array)
    values = lc_array[act]
    values = values[values != lc_header.get('nodata_value', NODATA_ASCII)]
    if values.size == 0:
        return {}
    out = {}
    for code, label in LAND_COVER_LABELS.items():
        out[f'landcover_{label.lower()}_pct'] = round(
            100.0 * float((values == code).sum()) / values.size, 3)
    out['dominant_landcover'] = LAND_COVER_LABELS.get(
        int(pd.Series(values).mode().iloc[0]), 'unknown')
    return out


def elevation_stats(grids):
    """Mean/min/max elevation over active cells, from _dem_mean."""
    if 'dem_mean' not in grids:
        return {}
    mask_header, mask_array = grids['mask']
    dem_header, dem_array = grids['dem_mean']
    act = active_mask(mask_header, mask_array)
    el = dem_array[act]
    el = el[el != dem_header.get('nodata_value', NODATA_ASCII)]
    if el.size == 0:
        return {}
    return {'elev_mean_m': round(float(el.mean()), 1),
            'elev_min_m': round(float(el.min()), 1),
            'elev_max_m': round(float(el.max()), 1)}


# =============================================================================
# LibraryFile.xml
#
# Trap: <VegetationDetail>, <SoilProperty> and <SoilDetail> hold COMMA-SEPARATED
# TEXT, not child elements, and the FIRST element of each collection is a
# header row. So a naive len() overcounts the data rows by one.
# =============================================================================
LIBRARY_SCALARS = [
    'CatchmentName', 'InitialConditions',
    'StartDay', 'StartMonth', 'StartYear', 'EndDay', 'EndMonth', 'EndYear',
    'RiverGridSquaresAccumulated', 'DropFromGridToChannelDepth',
    'MinimumDropBetweenChannels', 'RegularTimestep', 'IncreasingTimestep',
    'SimulatedDischargeTimestep', 'SnowmeltDegreeDayFactor',
    'PrecipitationTimeStep', 'EvaporationTimeStep',
    'MaxTempTimeSeriesData', 'MinTempTimeSeriesData',
]


def _collection_rows(root, tag):
    """Comma-separated rows of a LibraryFile collection, minus its header."""
    elements = [e.text for e in root.iter(tag) if e.text]
    if not elements:
        return [], []
    header = [h.strip() for h in elements[0].split(',')]
    rows = [[v.strip() for v in e.split(',')] for e in elements[1:]]
    return header, rows


def parse_library_file(subzone_dir, with_soil=False):
    """Parse a subzone's LibraryFile.xml.

    Returns a dict of scalars plus 'vegetation' (DataFrame of the 6 classes).
    with_soil=True additionally counts soil rows and distinct van Genuchten
    property vectors — an 8.7 MB parse, so it is opt-in.
    """
    files = shetran_output_files(Path(subzone_dir))
    path = file_to_read('LibraryFile.xml', files)
    root = ET.parse(path).getroot()

    out = {}
    for key in LIBRARY_SCALARS:
        node = root.find(f'.//{key}')
        out[key] = node.text.strip() if node is not None and node.text else None

    veg_header, veg_rows = _collection_rows(root, 'VegetationDetail')
    veg = pd.DataFrame(veg_rows, columns=veg_header) if veg_rows else pd.DataFrame()
    for col in veg.columns:
        if col != 'VegetationType':
            veg[col] = pd.to_numeric(veg[col], errors='coerce')
    out['vegetation'] = veg
    out['n_vegetation_classes'] = len(veg)

    # Both temperature series point at the same file in every Cauca subzone,
    # so there is no diurnal range for the degree-day snowmelt method to use.
    out['temp_max_equals_min'] = (out['MaxTempTimeSeriesData'] is not None and
                                  out['MaxTempTimeSeriesData'] ==
                                  out['MinTempTimeSeriesData'])

    if with_soil:
        _, soil_rows = _collection_rows(root, 'SoilProperty')
        out['n_soil_property_rows'] = len(soil_rows)
        vectors = {tuple(r[2:]) for r in soil_rows if len(r) >= 7}
        out['n_distinct_soil_property_vectors'] = len(vectors)
        _, detail_rows = _collection_rows(root, 'SoilDetail')
        out['n_soil_detail_rows'] = len(detail_rows)
        if detail_rows:
            out['n_soil_layers'] = len({r[1] for r in detail_rows})
    return out


# =============================================================================
# The 36-subzone IDEAM boundary layer
#
# The authoritative, already-finished area table (Ch4 lesson: prefer finished
# authoritative data over recomputing). Read with pyshp rather than geopandas
# to avoid a GDAL dependency.
#
# Two traps: AREA_HA / SHAPE_Area are pre-computed in projected metres while
# the geometry is EPSG:4326, so polygon .area would return degrees squared —
# always use AREA_HA. And the .dbf stores UTF-8 without a matching codepage,
# so names need an explicit decode or come back as 'Alto RA-o Cauca'.
# =============================================================================
def load_subzone_boundaries(shapefile_path, with_geometry=False):
    """Read the 36-subzone IDEAM layer into a DataFrame.

    Columns: szh, name, area_ha, area_km2, zone (+ 'parts' when
    with_geometry=True, as lists of (lon, lat) rings).
    """
    import shapefile   # pyshp

    reader = shapefile.Reader(str(shapefile_path), encoding='utf-8',
                              encodingErrors='replace')
    records, shapes = reader.records(), (reader.shapes() if with_geometry else None)

    rows = []
    for i, rec in enumerate(records):
        d = rec.as_dict()
        code = int(float(d['SZH']))
        row = {
            'szh': code,
            'name': d.get('NOMSZH'),
            'area_ha': float(d['AREA_HA']),
            'area_km2': float(d['AREA_HA']) / 100.0,
            'zone': zone_for_subzone(code),
        }
        if with_geometry:
            shp = shapes[i]
            bounds = list(shp.parts) + [len(shp.points)]
            row['parts'] = [shp.points[bounds[j]:bounds[j + 1]]
                            for j in range(len(shp.parts))]
        rows.append(row)

    df = pd.DataFrame(rows).sort_values('szh').reset_index(drop=True)
    missing = set(ALL_SUBZONE_CODES) - set(df['szh'])
    if missing:
        log.warning(f" subzone layer is missing codes {sorted(missing)}")
    return df


# =============================================================================
# Climate input CSVs (~1-2.5 GB each)
#
# Layout, verified: row 1 is the column header and is literally "1,2,...,N"
# (SHETRAN cell indices); rows 2+ are one row per day, one column per cell of
# the FULL rectangular grid (N = ncols*nrows), with no date column. Rows run
# daily from MODEL_ORIGIN, 14,976 of them (1980-01-01 to 2020-12-31) — one MORE
# than the discharge file.
#
# The matching _map.txt gives the cell-index -> raster-position lookup and its
# yllcorner is CORRECT (unlike _lc.txt). Only the columns belonging to active
# mask cells should be averaged; the rest lie outside the catchment.
# =============================================================================
CLIMATE_VARIABLES = ['total_precipitation', 'potential_evapotranspiration',
                     '2m_temperature_mean']


def climate_active_columns(subzone_dir, variable):
    """1-based SHETRAN cell indices of the active mask cells, for `variable`."""
    files = shetran_output_files(Path(subzone_dir) / 'model_input')
    mask_header, mask_array = read_esri_ascii(file_to_read('_mask.txt', files))
    map_header, map_array = read_esri_ascii(
        file_to_read(f'_{variable}_map.txt', files))

    differing = [k for k in GEOREF_KEYS
                 if not np.isclose(map_header[k], mask_header[k])]
    if differing:
        log.warning(f" {Path(subzone_dir).name}: _{variable}_map.txt "
                    f"georeferencing differs from the mask on {differing}")
        return np.array([], dtype=int)

    ids = np.unique(map_array[active_mask(mask_header, mask_array)].astype(int))
    return ids[ids > 0]


def climate_mean_series(subzone_dir, variable, every_n_days=1,
                        date_start=None, date_end=None):
    """Catchment-mean daily series for a climate variable, over active cells.

    every_n_days > 1 samples rows to keep the read cheap on these very wide
    files — a 30-day sample reproduces the 41-year mean to well within 1%.
    Returns a DataFrame ['date', variable].
    """
    ids = climate_active_columns(subzone_dir, variable)
    if ids.size == 0:
        return pd.DataFrame(columns=['date', variable])

    files = shetran_output_files(Path(subzone_dir) / 'model_input')
    csv = file_to_read(f'_{variable}_1980', files)

    skiprows = None
    if every_n_days > 1:
        skiprows = lambda i: i != 0 and (i - 1) % every_n_days != 0  # noqa: E731

    df = pd.read_csv(csv, skiprows=skiprows, usecols=[int(i) - 1 for i in ids])
    day_index = np.arange(len(df)) * every_n_days
    out = pd.DataFrame({
        'date': MODEL_ORIGIN + pd.to_timedelta(day_index, unit='D'),
        variable: df.mean(axis=1).to_numpy(),
    })
    if date_start is not None:
        out = out[out['date'] >= pd.Timestamp(date_start)]
    if date_end is not None:
        out = out[out['date'] < pd.Timestamp(date_end)]
    return out.reset_index(drop=True)


# =============================================================================
# shegraph HDF5 (~400-780 MB per subzone)
#
# Contains exactly five variables, fixed by input_SZH_XXXX_visualisation_plan.txt:
#   '  1 net_rain' mm/hour  (R, C, T)     all cells, 14,976 daily steps
#   '  2 ph_depth' m        (R, C, T)     all cells, 14,976 daily steps
#   '  3 theta'    m3/m3    (R, C, 33, T) all cells, 493 MONTHLY steps
#   '  4 ovr_flow' m3/s     (L, 4, T)     RIVER ELEMENTS only, 4 faces
#   '  5 srf_dep'  m        (L, T)        RIVER ELEMENTS only
# There is NO gridded discharge and NO evapotranspiration of any kind.
#
# Group names carry two leading spaces — quote them literally.
#
# Spatial alignment, verified empirically against _dem_mean.txt (MAD 0.034 m
# over 1,932 cells; flipping raises it to 296.6 m): array[1:-1, 1:-1] is
# row-for-row the ASCII raster, row 0 northernmost, NO flip. The halo is one
# cell wide. The in-file NODATA sentinel is -1.0, not -9999.
#
# Chunking: every value dataset is chunked as one full spatial slab per
# timestep, gzipped. A single-date map is one cheap chunk; d[i, j, :] for one
# cell's series decompresses the ENTIRE file. Loop time outside, slice space
# inside — the readers below enforce that.
# =============================================================================
SHEGRAPH_VARIABLES = {
    'net_rain': ('  1 net_rain', 'mm/hour', 'grid'),
    'ph_depth': ('  2 ph_depth', 'm', 'grid'),
    'theta':    ('  3 theta', 'm3/m3', 'grid_layered'),
    'ovr_flow': ('  4 ovr_flow', 'm3/s', 'river'),
    'srf_dep':  ('  5 srf_dep', 'm', 'river'),
}


def shegraph_path(subzone_dir):
    return file_to_read('shegraph.h5',
                        shetran_output_files(Path(subzone_dir) / 'model_input'))


def shegraph_time_hours(h5, variable):
    """The variable's own time axis in hours (each has a separate one)."""
    group, _, _ = SHEGRAPH_VARIABLES[variable]
    return h5[f'VARIABLES/{group}/time'][:]


def shegraph_dates(h5, variable):
    """The variable's time axis as dates, via MODEL_ORIGIN + round(hours/24)."""
    hours = shegraph_time_hours(h5, variable)
    return MODEL_ORIGIN + pd.to_timedelta(np.rint(hours / 24.0).astype(int),
                                          unit='D')


def shegraph_river_series(subzone_dir, variable='srf_dep'):
    """Full (n_elements, n_timesteps) array for a river-element variable.

    Safe to read whole: srf_dep is ~91 MB at most. For ovr_flow the four face
    fluxes are reduced to a single net magnitude per element per timestep by
    taking the maximum absolute face flux, which is the channel throughput.
    """
    import h5py

    group, units, scope = SHEGRAPH_VARIABLES[variable]
    if scope != 'river':
        raise ValueError(f"{variable} is not a river-element variable")

    with h5py.File(shegraph_path(subzone_dir), 'r') as h5:
        data = h5[f'VARIABLES/{group}/value'][:]
        dates = shegraph_dates(h5, variable)

    if data.ndim == 3:                      # ovr_flow: (L, 4, T)
        data = np.abs(data).max(axis=1)
    data = np.where(data == NODATA_HDF5, np.nan, data)
    return data, dates, units


def shegraph_grid_timemean(subzone_dir, variable='net_rain',
                           date_start=None, date_end=None, layer=0):
    """Time-mean map of a gridded variable, streamed one timestep at a time.

    Returns (2-D array on the ASCII grid, units). Accumulates in a single
    forward pass so each gzip chunk is touched exactly once — never indexes a
    single cell across time, which would decompress the whole file.
    """
    import h5py

    group, units, scope = SHEGRAPH_VARIABLES[variable]
    if scope not in ('grid', 'grid_layered'):
        raise ValueError(f"{variable} is not a gridded variable")

    with h5py.File(shegraph_path(subzone_dir), 'r') as h5:
        dset = h5[f'VARIABLES/{group}/value']
        dates = shegraph_dates(h5, variable)

        keep = np.ones(len(dates), dtype=bool)
        if date_start is not None:
            keep &= np.asarray(dates >= pd.Timestamp(date_start))
        if date_end is not None:
            keep &= np.asarray(dates < pd.Timestamp(date_end))
        indices = np.flatnonzero(keep)
        if indices.size == 0:
            log.warning(f" {variable}: no timesteps in the requested window")
            return None, units

        total = np.zeros(dset.shape[:2], dtype=np.float64)
        count = np.zeros(dset.shape[:2], dtype=np.int64)
        for t in indices:
            slab = dset[:, :, layer, t] if scope == 'grid_layered' else dset[:, :, t]
            valid = slab != NODATA_HDF5
            total[valid] += slab[valid]
            count[valid] += 1

    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return mean[1:-1, 1:-1], units          # strip the one-cell halo


# CONSTANTS/number's last dimension indexes element type, in this order.
# In these files the four *bank* layers are entirely -1 (unused in
# these runs); channel links occupy the four *link* layers and are numbered
# 1..L, while square elements are numbered L+1.. (e.g. SZH_2611: links 1-817,
# squares 818-2749). So a river element index from ovr_flow/srf_dep refers to
# a LINK, and must be located via the link layers — not layer 0, which is the
# square numbering.
SHEGRAPH_EL_TYPES = ['square', 'N-bank', 'E-bank', 'S-bank', 'W-bank',
                     'N-link', 'E-link', 'S-link', 'W-link']
SHEGRAPH_LINK_LAYERS = {'N': 5, 'E': 6, 'S': 7, 'W': 8}


def shegraph_river_cell_positions(subzone_dir):
    """Grid positions of each river element (channel link).

    Returns a DataFrame ['element', 'row', 'col', 'face'] on the ASCII grid's
    indexing (row 0 northernmost, halo stripped). A link is shared between two
    adjacent cells, so an element normally appears twice — once as one cell's
    E-link and again as its neighbour's W-link, for example. Use
    shegraph_river_representative_cells() for one row per element.

    The element numbers here are the same 1..L indices ovr_flow and srf_dep
    are ordered by (their 'element nos.' attribute is a trivial 1:1 map), so
    this is what lets channel discharge be drawn on the 500 m grid for
    Figures 5.4 and 5.6.
    """
    import h5py

    with h5py.File(shegraph_path(subzone_dir), 'r') as h5:
        numbers = h5['CONSTANTS/number'][:]

    frames = []
    for face, layer in SHEGRAPH_LINK_LAYERS.items():
        inner = numbers[1:-1, 1:-1, layer]
        rows, cols = np.nonzero(inner > 0)
        if rows.size:
            frames.append(pd.DataFrame({
                'element': inner[rows, cols].astype(int),
                'row': rows, 'col': cols, 'face': face,
            }))
    if not frames:
        log.warning(f" {Path(subzone_dir).name}: no channel links found in "
                    f"CONSTANTS/number link layers")
        return pd.DataFrame(columns=['element', 'row', 'col', 'face'])
    return pd.concat(frames, ignore_index=True).sort_values('element')


def shegraph_river_representative_cells(subzone_dir):
    """One grid cell per river element, for plotting. DataFrame
    ['element', 'row', 'col'] indexed so element i is at position i-1.
    """
    pos = shegraph_river_cell_positions(subzone_dir)
    if pos.empty:
        return pos
    return (pos.drop_duplicates(subset='element', keep='first')
               .loc[:, ['element', 'row', 'col']]
               .reset_index(drop=True))


def grid_cell_lonlat(subzone_dir):
    """(lon, lat) arrays of every grid cell centre, on the ASCII grid's
    indexing (row 0 northernmost).

    Read from `SZH_XXXX_grid_WGS84.shp`, which is the 500 m model grid itself
    in EPSG:4326 — so no reprojection is needed and none is asserted. The
    ASCII grids are in an unstated projected CRS, which this avoids.

    Trap handled: the shapefile's feature order is BOTTOM-UP, so a row-major
    reshape must be flipped to match the ASCII grid. Verified against the
    mask footprint.
    """
    import shapefile

    d = Path(subzone_dir)
    grid_shp = next(d.glob('**/*_grid_WGS84.shp'), None)
    if grid_shp is None:
        raise FileNotFoundError(f'no *_grid_WGS84.shp under {d}')

    header, _ = read_esri_ascii(
        file_to_read('_mask.txt', shetran_output_files(d / 'model_input')))
    nrows, ncols = int(header['nrows']), int(header['ncols'])

    shapes = shapefile.Reader(str(grid_shp)).shapes()
    if len(shapes) != nrows * ncols:
        raise ValueError(f'{grid_shp.name} has {len(shapes)} features but the '
                         f'grid is {nrows}x{ncols}')
    lon = np.array([np.mean([p[0] for p in s.points[:-1]]) for s in shapes])
    lat = np.array([np.mean([p[1] for p in s.points[:-1]]) for s in shapes])
    return (lon.reshape(nrows, ncols)[::-1], lat.reshape(nrows, ncols)[::-1])


def snap_to_channel(subzone_dir, gauge_lon, gauge_lat,
                    search_radius_km=1.0, analysis_start=None,
                    analysis_end=None):
    """Snap a gauge to SHETRAN's own channel network.

    Returns a dict describing the channel element the gauge most plausibly
    sits on, and critically `flow_fraction_of_outlet` — the share of the
    subzone's outlet flow that passes that point in the model.

    This replaces an earlier, cruder proxy that compared the gauge's altitude
    to the subzone's DEM minimum. Two reasons the channel network is better:
    a D8 accumulation computed here on the 500 m `dem_mean` fails outright
    (38 pits in SZH_2605, and its apparent outlet accumulates only 12% of the
    subzone at 1,349 m against a true minimum of 979 m), whereas SHETRAN has
    already solved the routing; and flow fraction is the quantity actually
    needed — it says directly how much of the subzone drains past the gauge.

    Among elements within the search radius the STRONGEST is chosen, not the
    nearest: a gauge on a main stem often sits within a few hundred metres of
    a trivial tributary, and snapping to that would compare the observed main
    -stem record against a headwater trickle.
    """
    values, dates, _ = shegraph_river_series(subzone_dir, 'ovr_flow')
    keep = np.ones(len(dates), dtype=bool)
    if analysis_start is not None:
        keep &= np.asarray(dates >= pd.Timestamp(analysis_start))
    if analysis_end is not None:
        keep &= np.asarray(dates < pd.Timestamp(analysis_end))
    mean_flow = np.nanmean(values[:, keep], axis=1)

    pos = shegraph_river_representative_cells(subzone_dir)
    if pos.empty:
        return None
    lon, lat = grid_cell_lonlat(subzone_dir)
    pos = pos.assign(lon=lon[pos['row'], pos['col']],
                     lat=lat[pos['row'], pos['col']],
                     mean_flow=mean_flow[pos['element'].to_numpy() - 1])

    outlet_flow = float(pos['mean_flow'].max())
    km = np.hypot((pos['lon'] - gauge_lon) * 111.32 *
                  np.cos(np.radians(gauge_lat)),
                  (pos['lat'] - gauge_lat) * 110.57)
    pos = pos.assign(km_from_gauge=km)

    within = pos[pos['km_from_gauge'] <= search_radius_km]
    if within.empty:
        log.warning(f" no channel element within {search_radius_km} km of "
                    f"({gauge_lon:.4f}, {gauge_lat:.4f})")
        return None
    best = within.loc[within['mean_flow'].idxmax()]

    return {
        'element': int(best['element']),
        'row': int(best['row']), 'col': int(best['col']),
        'km_from_gauge': round(float(best['km_from_gauge']), 3),
        'model_mean_flow_m3s': round(float(best['mean_flow']), 3),
        'outlet_mean_flow_m3s': round(outlet_flow, 3),
        'flow_fraction_of_outlet': round(float(best['mean_flow']) / outlet_flow, 4)
        if outlet_flow else np.nan,
        'series': pd.DataFrame({'date': dates,
                                'Discharge_sim': values[int(best['element']) - 1, :]}),
    }


def shegraph_square_numbering(subzone_dir):
    """(inner square-element numbering array, n_simulated) on the ASCII grid.

    Useful as a cross-check: SHETRAN occasionally drops a mask cell from the
    simulation (SZH_2611 has exactly one, at inner row 27 col 57, carrying -1
    where the mask says active). Comparing this count against the mask's
    active count surfaces that rather than letting it pass silently.
    """
    import h5py

    with h5py.File(shegraph_path(subzone_dir), 'r') as h5:
        inner = h5['CONSTANTS/number'][1:-1, 1:-1, 0]
    return inner, int((inner > 0).sum())


# =============================================================================
# Plausibility flag — the precipitation blocker
# =============================================================================
def climatology_check(zone, p_mm_yr=None, q_spec_l_s_km2=None,
                      runoff_coef=None):
    """Compare modelled values against the documented zone climatology.

    Returns flag columns, never altered values.
    """
    ref = DOCUMENTED_CLIMATOLOGY.get(zone)
    if ref is None:
        return {'climatology_consistent': None}

    lo, hi = ref['p_mm_yr']
    out = {
        'documented_p_mm_yr': f'{lo}-{hi}',
        'documented_q_spec_l_s_km2': ref['q_spec_l_s_km2'],
        'documented_runoff_coef': ref['runoff_coef'],
    }
    consistent = True

    if p_mm_yr is not None and np.isfinite(p_mm_yr):
        out['p_ratio_to_documented'] = round(p_mm_yr / ((lo + hi) / 2), 3)
        if not (lo <= p_mm_yr <= hi):
            consistent = False
            log.warning(
                f" {zone}: modelled P = {p_mm_yr:,.0f} mm/yr is OUTSIDE the "
                f"documented {lo}-{hi} mm/yr ({out['p_ratio_to_documented']}x "
                f"the mid-range).")

    if q_spec_l_s_km2 is not None and np.isfinite(q_spec_l_s_km2):
        ratio = q_spec_l_s_km2 / ref['q_spec_l_s_km2']
        out['q_spec_ratio_to_literature'] = round(ratio, 3)
        if not 0.5 <= ratio <= 2.0:
            consistent = False
            log.warning(
                f" {zone}: modelled specific discharge "
                f"{q_spec_l_s_km2:,.1f} L/s/km2 is {ratio:.2f}x the "
                f"literature {ref['q_spec_l_s_km2']} L/s/km2")

    if runoff_coef is not None and np.isfinite(runoff_coef):
        out['runoff_coef_minus_documented'] = round(
            runoff_coef - ref['runoff_coef'], 3)

    out['climatology_consistent'] = consistent
    return out

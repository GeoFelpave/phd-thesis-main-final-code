# -*- coding: utf-8 -*-
"""==============================================================================
Title          :shetran_performance_analysis_new.py
Description    :Compares SHETRAN simulated discharge with NRFA observed
               discharge for each catchment: performance statistics and a
               hydrograph per catchment. Also provides the discharge
               loading and alignment functions used by the other
               Chapter 4 scripts.
Author         :Luis FP Velasquez
Date           :2024-02
Version        :2.2
Outputs        :all_catchments_performance_stats.csv, plots/<id>_obs_vs_sim.png
Usage          :python shetran_performance_analysis_new.py
                --ctchmnt_path='/path/to/catchments/folder'
                --nrfa_path='/path/to/nrfa/data/'
                --unique_field='ID_STRING'
Notes          :Simulation 1980-2020; statistics from 1990 onwards
               (--analysis_start_date) to exclude the warm-up. PBIAS,
               log-NSE and volume error are computed here; the other
               metrics use HydroErr.

Changes v2.2:
  - Simulated discharge is read using the dates in the SHETRAN output file.
    Earlier versions inferred dates from the row count, which misaligned
    the simulated and observed series.
  - --start_date/--end_date filter rows by date, as for observed discharge.
Changes v2.1:
  - Added --analysis_start_date to exclude the model warm-up.
  - PBIAS computed directly; HydroErr has no pbias function.
  - New colour palette (plot_style.py).
Changes v2.0:
  - Single observed vs simulated hydrograph; added log-NSE and volume
    error; all statistics written to one CSV.
python version :3.13
=============================================================================="""
# =============================================================================
# Packages - Libraries
# =============================================================================
import logging
import click
from pathlib import Path
from datetime import datetime as dt
from datetime import timedelta
import pandas as pd
import numpy as np
import HydroErr as he

from bokeh.io import export_png
from bokeh.plotting import figure

from plot_style import (COLOUR_OBSERVED, COLOUR_SIMULATED,
                         style_figure, datetime_formatter,
                         obs_sim_legend, figure_with_stats,
                         EXPORT_SCALE_FACTOR)


#############################################################
# FUNCTIONS
#############################################################
def setup_logging(level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger(__name__)
    if not log.handlers:
        console = logging.StreamHandler()
        log.addHandler(console)
    log.setLevel(level)
    return log


def file_to_read(ref_str, lst_file_paths):
    """Return the first file path whose name contains ref_str."""
    lst_fls = list(filter(lambda x: ref_str in str(x), lst_file_paths))
    if not lst_fls:
        raise FileNotFoundError(f"No file containing '{ref_str}' found.")
    return lst_fls[0]


def shetran_output_files(outputs_path):
    """Return all files under outputs_path recursively."""
    out_path = Path(outputs_path)
    return [x for x in out_path.glob('**/*') if x.is_file()]


def simulated_disch(file_identifier, files_lst, date_start, date_end):
    """Load SHETRAN simulated discharge into a DataFrame with a date column.

    SHETRAN output file format:

        line 1: descriptive text, e.g. 'Simulated discharge(m3/s) at the
                outlet - regular timestep 24.00 hours. ...'  (skipped)
        line 2: header 'Date_yyyy/mm/dd_hours(iso8601format),Time(hours),
                Outlet-Discharge'
        line 3+: comma-separated data, e.g.
                '1980-01-01 00:00:00,.000,62.24452'

    Each row carries an ISO8601 date, so dates are read from the file
    rather than inferred from the row count. date_start/date_end filter
    the loaded rows, as nrfa_disch() does for observed discharge.
    """
    dis_file = file_to_read(file_identifier, files_lst)

    df_dis = pd.read_csv(dis_file, skiprows=1)
    df_dis.columns = ['date', 'time_hours', 'Discharge']
    df_dis['date'] = pd.to_datetime(df_dis['date'], format='%Y-%m-%d %H:%M:%S')
    df_dis['Discharge'] = pd.to_numeric(df_dis['Discharge'], errors='coerce')

    df_dis = df_dis[df_dis['date'].between(date_start, date_end - timedelta(days=1))]

    if len(df_dis) == 0:
        log.warning(f"   Simulated: 0 rows in [{date_start.date()}, {date_end.date()}) "
                    f"— check --start_date/--end_date against the file's actual range.")
    else:
        log.info(f"   Simulated: {len(df_dis)} rows → "
                 f"{df_dis['date'].min().date()} to {df_dis['date'].max().date()}")

    return df_dis[['date', 'Discharge']].reset_index(drop=True)


def nrfa_disch(nrfa_path, fld_name, date_start, date_end):
    """Load NRFA observed discharge into a DataFrame for the given date range.

    NRFA CSV format:
        rows 0-5 : metadata (id, name, easting, northing, lat, lon)
        row 6    : header  'date,values'
        row 7+   : data    'YYYY-MM-DD,flow'
    """
    nrfa_dir  = Path(nrfa_path) / fld_name
    nrfa_file = nrfa_dir / f'{fld_name}_gdf.csv'

    df_nrfa = pd.read_csv(nrfa_file, skiprows=6)
    # Columns are 'date' and 'values' — rename to standard names.
    df_nrfa.columns = ['date', 'Discharge']
    df_nrfa['date']      = pd.to_datetime(df_nrfa['date'], format='%Y-%m-%d')
    df_nrfa['Discharge'] = pd.to_numeric(df_nrfa['Discharge'], errors='coerce')
    df_nrfa = df_nrfa[df_nrfa['date'].between(date_start,
                                               date_end - timedelta(days=1))]
    return df_nrfa[['date', 'Discharge']].reset_index(drop=True)


def align_dataframes(df_sim, df_obs):
    """Merge simulated and observed on date, keeping only common dates.

    Stats functions require arrays of equal length with no NaN. Aligning on
    the date column ensures both arrays cover exactly the same time period,
    which avoids misleading statistics when the date ranges differ slightly.
    """
    merged = pd.merge(df_sim, df_obs, on='date', suffixes=('_sim', '_obs'))
    merged = merged.dropna(subset=['Discharge_sim', 'Discharge_obs'])
    return merged


def apply_warmup_exclusion(df_merged, analysis_start_date):
    """Drop rows before analysis_start_date from an aligned obs/sim frame.

    Used to exclude the model warm-up (1980-1989 for the thesis runs)
    from statistics and plots. Pass analysis_start_date=None to use the
    full aligned overlap.
    """
    if analysis_start_date is None:
        return df_merged
    trimmed = df_merged[df_merged['date'] >= analysis_start_date].reset_index(drop=True)
    log.info(f" Warm-up exclusion: {len(df_merged) - len(trimmed)} rows dropped "
             f"before {analysis_start_date.date()} "
             f"({len(trimmed)} rows remain)")
    return trimmed


def hydrograph_figure(df_sim, df_obs, catchment_id, width=1400, height=500):
    """Build (but do not export) the observed-vs-simulated hydrograph figure
    for one catchment — factored out of hydrograph_combined() so the
    Appendix B composite figure can embed the
    same plot alongside a catchment's FDC/seasonal panels without exporting
    it standalone first.

    - Observed plotted as a thicker line behind simulated for visibility.
    - Shared y-axis starts at 0.
    - Chapter 4 blue/orange palette (plot_style.py).
    - Toolbar removed for clean export.
    """
    title = f'Observed vs Simulated Discharge — Catchment {catchment_id}'

    p = figure(
        width=width, height=height,
        x_axis_type='datetime',
        title=title,
        x_axis_label='Date',
        y_axis_label='Discharge (m³/s)',
        toolbar_location=None,
    )
    style_figure(p, title)
    p.y_range.start = 0

    # Observed — thicker line drawn first so simulated sits on top.
    obs_line = p.line(
        df_obs['date'], df_obs['Discharge'],
        line_color=COLOUR_OBSERVED, line_width=2.0, line_alpha=0.9,
    )

    # Simulated — slightly thinner and semi-transparent to let observed show.
    sim_line = p.line(
        df_sim['date'], df_sim['Discharge'],
        line_color=COLOUR_SIMULATED, line_width=1.5, line_alpha=0.85,
    )

    obs_sim_legend(p, obs_line, sim_line, location='top_left')
    p.xaxis.formatter = datetime_formatter()
    return p


def hydrograph_combined(df_sim, df_obs, catchment_id, stats_dict,
                        output_location):
    """Single combined plot: observed and simulated on the same axes, with
    a stats badge row below the plot so nothing overlaps the hydrograph.
    """
    p = hydrograph_figure(df_sim, df_obs, catchment_id)

    stats = [
        ('NSE',      f"{stats_dict.get('nse', np.nan):.3f}"),
        ('log-NSE',  f"{stats_dict.get('log_nse', np.nan):.3f}"),
        ('KGE',      f"{stats_dict.get('kge_2012', np.nan):.3f}"),
        ('PBIAS',    f"{stats_dict.get('pbias', np.nan):.2f}%"),
        ('RMSE',     f"{stats_dict.get('rmse', np.nan):.3f}"),
        ('Vol Err',  f"{stats_dict.get('volume_error', np.nan):.3f}"),
    ]
    layout = figure_with_stats(p, stats)

    # Save.
    plots_dir = Path(output_location) / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    file_name = str(plots_dir / f'{catchment_id}_obs_vs_sim.png')
    export_png(layout, filename=file_name, scale_factor=EXPORT_SCALE_FACTOR)
    log.info(f" Plot saved: {file_name}")


def volume_error(sim_array, obs_array):
    """Volumetric error: (sum(sim) - sum(obs)) / sum(obs).

    Positive = model overestimates total volume.
    Negative = model underestimates total volume.
    """
    obs_sum = np.sum(obs_array)
    if obs_sum == 0:
        return np.nan
    return (np.sum(sim_array) - obs_sum) / obs_sum


def pbias(sim_array, obs_array):
    """Percent bias: 100 * (sum(sim) - sum(obs)) / sum(obs).

    Computed here because HydroErr has no `pbias` function.
    Same underlying quantity as volume_error(), expressed as a percentage
    (Gupta et al., 1999 definition). Positive = model overestimates volume.
    """
    obs_sum = np.sum(obs_array)
    if obs_sum == 0:
        return np.nan
    return 100.0 * (np.sum(sim_array) - obs_sum) / obs_sum


def log_nse(sim_array, obs_array):
    """Nash-Sutcliffe Efficiency on log-transformed flows.

    More sensitive to low flows than standard NSE.
    A small epsilon avoids log(0).
    """
    eps = 0.01 * np.mean(obs_array)
    log_sim = np.log(sim_array + eps)
    log_obs = np.log(obs_array + eps)
    numerator = np.sum((log_obs - log_sim) ** 2)
    denominator = np.sum((log_obs - np.mean(log_obs)) ** 2)
    if denominator == 0:
        return np.nan
    return 1.0 - (numerator / denominator)


def hydro_stats(df_merged, catchment_id):
    """Calculate performance statistics from pre-aligned merged DataFrame.

    Returns a dict of stats AND a single-row DataFrame for aggregation.

    Args:
        df_merged (pd.DataFrame): Output of align_dataframes() (optionally
            passed through apply_warmup_exclusion()) — must have
            'Discharge_sim' and 'Discharge_obs' columns, no NaN.
        catchment_id (str): Used as row identifier in the output DataFrame.

    Returns:
        tuple: (stats_dict, df_stats)
    """
    sim = df_merged['Discharge_sim'].values.astype(float)
    obs = df_merged['Discharge_obs'].values.astype(float)

    # HydroErr statistics.
    he_stats = {
        'nse':       he.nse(sim, obs),
        'kge_2012':  he.kge_2012(sim, obs),
        'rmse':      he.rmse(sim, obs),
        'mse':       he.mse(sim, obs),
        'pearson_r': he.pearson_r(sim, obs),
    }

    # Custom stats not in HydroErr (pbias included — see pbias() docstring).
    he_stats['pbias']        = pbias(sim, obs)
    he_stats['log_nse']      = log_nse(sim, obs)
    he_stats['volume_error'] = volume_error(sim, obs)

    # Build single-row DataFrame.
    df_stats = pd.DataFrame([he_stats])
    df_stats.insert(0, 'catchment_id', catchment_id)
    df_stats.insert(1, 'n_days', len(df_merged))
    df_stats.insert(2, 'date_start', df_merged['date'].min().strftime('%Y-%m-%d'))
    df_stats.insert(3, 'date_end',   df_merged['date'].max().strftime('%Y-%m-%d'))

    return he_stats, df_stats


def crs(main_dir, uid_field):
    """Read CRS lookup CSV and return {catchment_id: epsg} dict."""
    crs_file = Path(main_dir) / 'catchments_crs_info.csv'
    crs_df = pd.read_csv(crs_file).astype(str)
    crs_df.columns = ['COUNTRY', uid_field, 'UTM CRS', 'EPSG']
    return dict(zip(crs_df[uid_field], crs_df['EPSG']))


def find_catchment_dirs(ctchmnt_path, unique_field):
    """Return sorted subdirectories of ctchmnt_path matching unique_field_*.

    Shared by every Chapter 4 script.
    """
    _dir_catchmt = Path(ctchmnt_path)
    return sorted([
        p for p in _dir_catchmt.iterdir()
        if p.is_dir() and p.name.startswith(unique_field)
    ])


def load_aligned_discharge(catchment_dir, nrfa_path, start, end,
                           analysis_start_date=None,
                           shetran_disch_file='discharge_sim_regulartimestep',
                           catchment_id=None):
    """Load, align, and (optionally) warm-up-trim obs/sim discharge for one
    catchment. Shared entry point for every downstream script (BFI, FDC,
    seasonal, IUA) so the loading/alignment logic is never reimplemented.

    `catchment_id` defaults to the trailing segment of the folder name, which
    is correct for the baseline `ID_STRING_<id>` folders. Pass it explicitly
    for the sensitivity run folders (`ID_STRING_<id>_<param>_<dir>`), whose
    trailing segment is the perturbation, not the catchment (see
    build_sensitivity_runs.py).

    Returns:
        (catchment_id, df_merged) — df_merged has columns
        ['date', 'Discharge_sim', 'Discharge_obs'].
    """
    if catchment_id is None:
        catchment_id = catchment_dir.name.split('_')[-1]

    lst_files = shetran_output_files(catchment_dir)
    df_sim    = simulated_disch(shetran_disch_file, lst_files, start, end)

    # NRFA data is stored under a folder named for the catchment. Try the
    # folder name first (correct for the baseline `ID_STRING_<id>` folders),
    # then the bare id, then the `ID_STRING_<id>` form — the last is what the
    # sensitivity run folders need, since their own name carries a
    # perturbation suffix the NRFA store knows nothing about.
    df_obs = None
    for key in (catchment_dir.name, catchment_id, f'ID_STRING_{catchment_id}'):
        try:
            df_obs = nrfa_disch(nrfa_path, key, start, end)
            break
        except FileNotFoundError:
            continue
    if df_obs is None:
        raise FileNotFoundError(
            f"No NRFA record found under {nrfa_path} for any of "
            f"'{catchment_dir.name}', '{catchment_id}', "
            f"'ID_STRING_{catchment_id}'")

    df_merged = align_dataframes(df_sim, df_obs)
    df_merged = apply_warmup_exclusion(df_merged, analysis_start_date)

    return catchment_id, df_merged


#############################################################
# Logging to console
#############################################################
log = setup_logging()


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("shetran performance analysis")
@click.option("--ctchmnt_path",
              default=None,
              help="Path to folder containing one subfolder per catchment")
@click.option("--nrfa_path",
              default=None,
              help="Path to folder containing NRFA observed discharge data")
@click.option("--crs_path",
              default=None,
              help="Path to catchments_crs_info.csv (optional)")
@click.option("--unique_field",
              default='ID_STRING',
              help="Field used as unique catchment identifier")
@click.option("--start_date",
              default='1980-01-01',
              help="Earliest date to load for BOTH simulated and observed "
                   "discharge (default: 1980-01-01) — check this against "
                   "your data's actual start date, do not assume it; the "
                   "simulated file carries its own dates and rows outside "
                   "[start_date, end_date) are simply filtered out.")
@click.option("--end_date",
              default='2020-12-31',
              help="Latest date (exclusive) to load for both series "
                   "(default: 2020-12-31)")
@click.option("--analysis_start_date",
              default='1990-01-01',
              help="First date included in statistics/plots, used to exclude "
                   "the model warm-up period (default: 1990-01-01, i.e. "
                   "a 1980-1989 warm-up and a 1990-2020 analysis "
                   "period). Pass '' to disable and use the full aligned "
                   "overlap instead.")

def shetran_analysis(ctchmnt_path, nrfa_path, crs_path,
                     unique_field, start_date, end_date, analysis_start_date):

    log.info("\n --- \n SHETRAN Performance Analysis v2.1\n --- \n")

    _dir_catchmt = Path(ctchmnt_path)

    start = dt.strptime(start_date, '%Y-%m-%d')
    end   = dt.strptime(end_date,   '%Y-%m-%d')
    warmup_cutoff = (dt.strptime(analysis_start_date, '%Y-%m-%d')
                     if analysis_start_date else None)

    # Collect only subdirectories that match the unique_field prefix
    # (e.g. ID_STRING_*). This prevents other folders like 'catchments'
    # or 'python' from being processed as catchments.
    _lst_dir = find_catchment_dirs(ctchmnt_path, unique_field)
    log.info(f" Found {len(_lst_dir)} catchment folders matching '{unique_field}_*'\n")

    # Accumulate stats rows from all catchments for the combined CSV.
    all_stats_rows = []
    lst_errors     = []

    for _dir in _lst_dir:

        try:
            log.info(f"\n --- \n Processing {_dir.name}\n --- \n")

            catchment_id, df_merged = load_aligned_discharge(
                _dir, nrfa_path, start, end,
                analysis_start_date=warmup_cutoff,
            )

            if len(df_merged) < 10:
                raise ValueError(
                    f"Only {len(df_merged)} overlapping days after alignment — "
                    f"check date ranges and file contents."
                )

            log.info(f" Aligned records: {len(df_merged)} days "
                     f"({df_merged['date'].min().date()} → "
                     f"{df_merged['date'].max().date()})")

            # Calculate statistics.
            stats_dict, df_stats = hydro_stats(df_merged, catchment_id)
            all_stats_rows.append(df_stats)

            log.info(f" NSE={stats_dict['nse']:.3f}  "
                     f"log-NSE={stats_dict['log_nse']:.3f}  "
                     f"KGE={stats_dict['kge_2012']:.3f}  "
                     f"PBIAS={stats_dict['pbias']:.2f}%  "
                     f"Vol Err={stats_dict['volume_error']:.3f}")

            # Create combined hydrograph plot.
            # Use the merged DataFrame so plot covers exactly the same
            # period used for statistics.
            df_sim_aligned = df_merged[['date', 'Discharge_sim']].rename(
                columns={'Discharge_sim': 'Discharge'})
            df_obs_aligned = df_merged[['date', 'Discharge_obs']].rename(
                columns={'Discharge_obs': 'Discharge'})

            hydrograph_combined(df_sim_aligned, df_obs_aligned,
                                catchment_id, stats_dict, _dir)

        except Exception as e:
            log.error(f" ✗ {_dir.name}: {e}")
            lst_errors.append(_dir.name)

    # -- Save combined stats CSV --------------------------------------------
    if all_stats_rows:
        df_all_stats = pd.concat(all_stats_rows, ignore_index=True)

        # Round all numeric columns to 4 decimal places for readability.
        numeric_cols = df_all_stats.select_dtypes(include=[np.number]).columns
        df_all_stats[numeric_cols] = df_all_stats[numeric_cols].round(4)

        combined_csv = _dir_catchmt / 'all_catchments_performance_stats.csv'
        df_all_stats.to_csv(combined_csv, index=False)
        log.info(f"\n Combined stats saved: {combined_csv}")
        log.info(f"\n{df_all_stats.to_string(index=False)}\n")

    # -- Summary --------------------------------------------------------------
    n_ok = len(_lst_dir) - len(lst_errors)
    log.info(f"\n --- \n Completed: {n_ok}/{len(_lst_dir)} catchments OK")
    if lst_errors:
        log.error(f" Failed: {lst_errors}\n --- \n")
    else:
        log.info(" All catchments processed successfully\n --- \n")


#############################################################
# PROCESS
#############################################################
if __name__ == "__main__":
    shetran_analysis()

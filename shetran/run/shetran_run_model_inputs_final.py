# -*- coding: utf-8 -*-
"""==============================================================================
Title          :shetran_run_model_inputs_final.py
Description    :Runs SHETRAN for every prepared catchment, in parallel:
               copies the SHETRAN executables into the catchment's
               model_input folder, runs SHETRAN-Prepare on the
               LibraryFile.xml and then SHETRAN. On Linux the Windows
               executables are run through Wine. Catchments whose discharge
               output already reaches 2020-12-31 are skipped, so an
               interrupted batch can be restarted.
Author         :Luis FP Velasquez
Date           :2023-09
Version        :2.0
Outputs        :SHETRAN output files in each <unique_field>_<id>/model_input/,
               and run_progress.log per catchment
Usage          :python shetran_run_model_inputs_final.py
                --ctchmnt_path=<folder with one folder per catchment>
                --shetran_path=<folder with SHETRAN.exe, SHETRAN-Prepare.exe,
                the DLLs and helpmessages/>
                --unique_field=SZH --workers=8
=============================================================================="""
# =============================================================================
# Packages - Libraries
# =============================================================================
import os
import re
import subprocess
from pathlib import Path
import shutil
import logging
import click
import time
import platform
from concurrent.futures import ThreadPoolExecutor, as_completed


#############################################################
# FUNCTIONS
#############################################################
def setup_logging(level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger(__name__)
    console = logging.StreamHandler()
    log.addHandler(console)
    log.setLevel(level)
    return log


def _patch_ocd_file(work_dir: Path, uid_field: str, catchmt_id: str) -> None:
    """SHETRAN-Prepare.exe has a formatting bug: when a channel link's bed
    elevation formats to scientific notation with a negative sign (e.g.
    -3.9E-3), the minus sign gets concatenated directly onto the previous
    field with no separating space (e.g. "434-3.9E-3" instead of
    "434 -3.9E-3"). This breaks the fixed-format read for every subsequent
    line in the OCD file, causing SHETRAN.exe to fail with errors 1019/1049.

    This runs after every SHETRAN-Prepare.exe call and inserts the missing
    space, since Prepare regenerates the OCD file fresh every time (a manual
    one-off sed fix gets wiped out on the next run).
    """
    ocd_path = work_dir / f'input_{uid_field}_{catchmt_id}_ocd.txt'
    if not ocd_path.exists():
        return

    text = ocd_path.read_text()
    # Match a digit immediately followed by a minus sign and a number in
    # scientific notation (e.g. "434-3.9E-3") with no space between them.
    patched_text, n_subs = re.subn(r'(\d)(-\d+\.\d+E-\d+)', r'\1 \2', text)

    if n_subs:
        ocd_path.write_text(patched_text)
        log.warning(
            f"Patched {n_subs} scientific-notation formatting issue(s) "
            f"in {ocd_path.name} for catchment {catchmt_id}"
        )


def _copy_executables(shetran_dir: Path, dest_dir: Path) -> None:
    for src_file in shetran_dir.glob('*.*'):
        shutil.copy(src_file, dest_dir)
    # shetran-prepare has no extension on Linux — copy explicitly
    prepare_bin = shetran_dir / 'shetran-prepare'
    if prepare_bin.exists():
        shutil.copy(prepare_bin, dest_dir)
    # helpmessages/ is a directory, so the glob('*.*') above never picks it
    # up. SHETRAN.exe looks for "helpmessages/<error_number>" relative to
    # its own working directory, so every catchment needs its own copy.
    help_src = shetran_dir / 'helpmessages'
    if help_src.exists():
        shutil.copytree(help_src, dest_dir / 'helpmessages', dirs_exist_ok=True)


def shetran_prl(shetran_dir: Path, uid_field: str, catchmt_path: Path) -> None:
    work_dir = catchmt_path / 'model_input'
    _copy_executables(shetran_dir, work_dir)

    catchmt_id = catchmt_path.name.split('_')[-1]

    # Each catchment gets its own progress log instead of everything
    # interleaving into the single shared shetran_run_log.txt. This lets
    # the latest "% Compl." line be checked for any catchment
    # independently, even while others are still running in parallel.
    progress_log_path = work_dir / 'run_progress.log'

    with open(progress_log_path, 'w') as progress_log:
        if platform.system() == "Windows":
            shutil.copy(shetran_dir / 'SHETRAN.exe', work_dir)
            subprocess.check_call(
                [str(work_dir / 'SHETRAN-Prepare.exe'), f'{uid_field}_{catchmt_id}_LibraryFile.xml'],
                cwd=str(work_dir),
                stdin=subprocess.DEVNULL,
                stdout=progress_log,
                stderr=subprocess.STDOUT,
            )
            _patch_ocd_file(work_dir, uid_field, catchmt_id)
            # SHETRAN.exe takes its working folder from the path given with -f, not
            # from the current directory. With a bare file name it writes its
            # temporary.txt file at the drive root (C:\), which fails without
            # administrator rights, so the full path is passed.
            rundata_path = work_dir / f'rundata_{uid_field}_{catchmt_id}.txt'
            subprocess.check_call(
                [str(work_dir / 'SHETRAN.exe'), '-f', str(rundata_path)],
                cwd=str(work_dir),
                stdin=subprocess.DEVNULL,
                stdout=progress_log,
                stderr=subprocess.STDOUT,
            )
        elif platform.system() == "Linux":
            shutil.copy(shetran_dir / 'SHETRAN.exe', work_dir)
            subprocess.check_call(
                ['wine', str(work_dir / 'SHETRAN-Prepare.exe'), f'{uid_field}_{catchmt_id}_LibraryFile.xml'],
                cwd=str(work_dir),
                stdin=subprocess.DEVNULL,
                stdout=progress_log,
                stderr=subprocess.STDOUT,
            )
            _patch_ocd_file(work_dir, uid_field, catchmt_id)
            rundata_path = work_dir / f'rundata_{uid_field}_{catchmt_id}.txt'
            subprocess.check_call(
                ['wine', str(work_dir / 'SHETRAN.exe'), '-f', str(rundata_path)],
                cwd=str(work_dir),
                stdin=subprocess.DEVNULL,
                stdout=progress_log,
                stderr=subprocess.STDOUT,
            )


#############################################################
# Logging to console
#############################################################
log = setup_logging()
log.info("\n --- \n Running SHETRAN\n --- \n")


#############################################################
# COMMAND LINE UTILITIES
#############################################################
def _catchment_is_complete(catchmt_dir: Path, uid_field: str) -> bool:
    """Check whether a catchment's simulation genuinely finished, rather
    than just checking if output_<ID>_shegraph.h5 exists. The .h5 file can
    be created early and left in a partial state if the run is killed
    part-way (e.g. power loss, manual kill) — it is not a reliable
    "finished" signal on its own.

    Instead, check the last row of the discharge time series CSV and
    confirm it actually reaches the final day of the simulation period
    (2020-12-31, per this project's rundata). If the run stopped early,
    the last timestamp will fall short of that date.
    """
    catchmt_id = catchmt_dir.name
    discharge_csv = (
        catchmt_dir / 'model_input'
        / f'output_{catchmt_id}_discharge_sim_everytimestep.csv'
    )
    if not discharge_csv.exists():
        return False
    try:
        with open(discharge_csv, 'r') as f:
            lines = f.readlines()
        if not lines:
            return False
        last_line = lines[-1].strip()
        return last_line.startswith('2020-12-31')
    except (OSError, IndexError):
        return False


@click.command("Running shetran")
@click.option("--ctchmnt_path",
              default=None,
              help="Complete path to the folder containing model inputs for all catchments")
@click.option("--shetran_path",
              default=None,
              help="Complete path to the folder containing SHETRAN executables")
@click.option("--unique_field",
              default=None,
              help="Field used as unique catchment IDs (default for HydroSHEDS: HYBAS_ID)")
@click.option("--workers",
              default=None,
              type=int,
              help="Number of parallel workers (default: CPU count)")


def shetran_run(ctchmnt_path, shetran_path, unique_field, workers):

    _dir_catchmt = Path(ctchmnt_path)
    _dir_shetran = Path(shetran_path)

    # Only queue catchments that have not already genuinely completed —
    # see _catchment_is_complete() for why this checks the discharge CSV's
    # last date rather than just whether output_<ID>_shegraph.h5 exists.
    _lst_dir = []
    for p in _dir_catchmt.iterdir():
        if not p.is_dir():
            continue
        catchmt_id = p.name.split('_')[-1]
        if _catchment_is_complete(p, unique_field):
            log.info(f"Skipping {p.name} — already completed (discharge series reaches 2020-12-31)")
        else:
            _lst_dir.append(p)
    n_workers = workers or os.cpu_count()

    log.info(f"\n --- \n Running {len(_lst_dir)} catchments on {n_workers} workers\n --- \n")

    start = time.time()
    failed = []

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(shetran_prl, _dir_shetran, unique_field, p): p
            for p in _lst_dir
        }
        for future in as_completed(futures):
            catchmt = futures[future]
            try:
                future.result()
                log.info(f"Done: {catchmt.name}")
            except Exception as e:
                log.error(f"Failed: {catchmt.name} — {e}")
                failed.append(catchmt.name)

    elapsed = time.time() - start
    log.info(f"\nCompleted in {elapsed:.1f}s — {len(_lst_dir) - len(failed)}/{len(_lst_dir)} succeeded")
    if failed:
        log.error(f"Failed catchments: {failed}")


#############################################################
# PROCESS
#############################################################
if __name__ == "__main__":
    shetran_run()

# -*- coding: utf-8 -*-
"""==============================================================================
Title          :build_sensitivity_runs.py
Description    :Builds one SHETRAN run folder per parameter perturbation for
               the sensitivity test in Section 4.5. The folders are
               independent and can be run in parallel. This script only
               prepares the folders; it does not run SHETRAN.
Author         :Luis FP Velasquez
Outputs        :one run folder per perturbation, sensitivity_run_manifest.csv
Usage          :python build_sensitivity_runs.py
                --source_path='/path/to/catchments'
                --output_path='/path/to/sensitivity_runs'
                --catchments='18003'
                --parameters='ksat,lai,canopy,manning'

Runs used in the thesis (12):
  Tier A: 18003, four parameters, +30% and -30%           = 8 runs
  Tier B: Ksat only, +30% and -30%, on 27041 and 12001    = 4 runs
Tier B is generated in a second call, once the Tier A results are in.

Where each parameter is changed:
  ksat    <SoilProperty> field 5 (SaturatedConductivity) in LibraryFile.xml,
          one row per soil column (28,568 rows for 18003, 80,900 for 27041)
  lai     <VegetationDetail> field 4 (LeafAreaIndex) in LibraryFile.xml
  canopy  <VegetationDetail> field 3 (CanopyStorageCapacity) in LibraryFile.xml
  manning channel roughness, which is not in LibraryFile.xml but in the
          input_*_ocd.txt written by SHETRAN-Prepare (block :OC35, field 4
          of each channel-link header line)

For ksat, lai and canopy the edited LibraryFile.xml goes through
SHETRAN-Prepare again before SHETRAN runs. The baseline input_*.txt files
are not copied, so a failed Prepare stops the run instead of silently
reproducing the baseline. For manning the baseline input files are copied,
ocd.txt is edited directly and Prepare is skipped.

SHETRAN uses the Strickler coefficient, the reciprocal of Manning's n, so a
+30% change in n is applied as a -23.08% change in the Strickler value.
=============================================================================="""
import logging
import shutil
import click
from pathlib import Path
import pandas as pd

from shetran_performance_analysis_new import setup_logging

log = setup_logging()

# Field index (0-based) of each perturbable quantity within its row.
VEG_FIELDS = {'canopy': 2, 'lai': 3}
SOIL_FIELD_KSAT = 4
PARAMETERS = ('ksat', 'lai', 'canopy', 'manning')
DIRECTIONS = {'p': 1, 'm': -1}

# Outputs and logs from the original baseline run. Never copied into a run
# folder -- stale results in an isolated run folder are a trap, not a help.
STALE_PREFIXES = ('output_', 'info_', 'run_progress')
# Prepare-generated inputs. Copied only for `manning` (see module docstring).
GENERATED_PREFIX = 'input_'


#############################################################
# FUNCTIONS
#############################################################
def _scale_token(token, factor, min_decimals=4):
    """Scale one comma-separated numeric token, preserving leading whitespace.

    `min_decimals` guards a real precision trap. Writing the result back at
    the *original* value's decimal count silently distorts the perturbation
    wherever the baseline is coarsely specified: Grass canopy storage 1.5
    scaled by 1.3 is 1.95, which at one decimal becomes 1.9 -- a +26.7%
    perturbation, not the +30% intended. Urban LAI 0.3 becomes 0.4, +33%.
    Those are the dominant land-cover classes, so the error is not academic.
    The LibraryFile is free-format comma-separated text, so extra decimals
    cost nothing; column alignment here is cosmetic.
    """
    stripped = token.strip()
    if not stripped:
        return token
    value = float(stripped)
    if value == 0.0:
        return token  # e.g. BareGround's LAI/canopy -- 0 scales to 0
    decimals = len(stripped.split('.')[1]) if '.' in stripped else 0
    new = f"{value * factor:.{max(decimals, min_decimals)}f}"
    pad = len(token) - len(token.lstrip())
    return ' ' * pad + new


def scale_xml_rows(lines, tag, field_idx, factor, header_marker):
    """Scale `field_idx` of every <tag>…</tag> row by `factor`, skipping the
    row that carries the column-name header. Returns (new_lines, n_changed)."""
    open_tag, close_tag = f'<{tag}>', f'</{tag}>'
    out, n = [], 0
    for line in lines:
        if open_tag not in line or header_marker in line:
            out.append(line)
            continue
        head, _, rest = line.partition(open_tag)
        body, _, tail = rest.partition(close_tag)
        fields = body.split(',')
        if len(fields) <= field_idx:
            out.append(line)
            continue
        fields[field_idx] = _scale_token(fields[field_idx], factor)
        out.append(f"{head}{open_tag}{','.join(fields)}{close_tag}{tail}")
        n += 1
    return out, n


def patch_library_file(path, parameter, factor):
    """Apply a ksat/lai/canopy perturbation to a LibraryFile.xml in place."""
    lines = path.read_text().splitlines(keepends=True)
    if parameter == 'ksat':
        lines, n = scale_xml_rows(lines, 'SoilProperty', SOIL_FIELD_KSAT,
                                  factor, 'SoilNumber')
    else:
        lines, n = scale_xml_rows(lines, 'VegetationDetail',
                                  VEG_FIELDS[parameter], factor,
                                  'VegetationTypeNumber')
    if n == 0:
        raise ValueError(f"No rows perturbed in {path.name} for '{parameter}' "
                         f"-- the file layout is not what was expected.")
    path.write_text(''.join(lines))
    return n


ETD_LAI_COLS = (7, 14)   # 0-indexed slice of the LAI field in an :ET7 data row


def patch_etd_lai(path, factor):
    """Scale leaf area index directly in the Prepare-generated etd.txt.

    SHETRAN-Prepare cannot be trusted to carry an LAI perturbation through
    from LibraryFile.xml. Verified against real output (2026-10-07): when the
    scaled LAI is **>= 1.0**, Prepare writes it into the *seventh* field of
    the :ET7 data row -- which sits under an :ET9 "time varying parameters"
    block whose enable flag is F -- and leaves the actual LAI field at its
    baseline value. The perturbation is silently discarded and the run
    reproduces the baseline bit-for-bit. Values < 1.0 are written correctly,
    which is why the -30% run was valid and the +30% run was not, and why
    the failure is invisible unless outputs are compared byte-wise.

    Canopy storage capacity does not suffer this (its field is written
    correctly at 1.95 and 6.50), so only LAI is rerouted here.

    Each vegetation type's data row is the second line after its
    ':ET7 - VEGETATION TYPE' header. Fields are fixed-width, 7 characters,
    with no separator -- so the replacement must preserve width exactly.
    """
    lines = path.read_text().splitlines(keepends=True)
    out, n, countdown = [], 0, None
    lo, hi = ETD_LAI_COLS
    for line in lines:
        if ':ET7' in line and 'VEGETATION TYPE' in line:
            countdown = 2          # header, flags line, then the data row
            out.append(line)
            continue
        if countdown is not None:
            countdown -= 1
            if countdown == 0:
                countdown = None
                field = line[lo:hi]
                value = float(field)
                if value != 0.0:   # BareGround's LAI is 0 and stays 0
                    new = f"{value * factor:.4f}".rjust(hi - lo)
                    if len(new) != hi - lo:
                        raise ValueError(
                            f"Scaled LAI {value * factor} will not fit the "
                            f"{hi - lo}-character field in {path.name}")
                    line = line[:lo] + new + line[hi:]
                    n += 1
        out.append(line)

    if n == 0:
        raise ValueError(f"No :ET7 vegetation rows patched in {path.name} — "
                         f"layout not as expected.")
    path.write_text(''.join(out))
    return n


def patch_ocd_channel_roughness(path, manning_factor):
    """Scale the channel Strickler coefficient (:OC35 field 4) by the
    RECIPROCAL of `manning_factor`, since Strickler = 1 / Manning's n.

    Channel-link header lines are identified structurally rather than by
    value: 5 whitespace-separated fields, of which the 1st (link number) and
    5th (cross-section id) are integers, and the link number is sequential
    from 1. This matters -- the literal string '50.000' also appears in the
    cross-section rows that follow each header, so a naive find/replace would
    silently corrupt the channel geometry.
    """
    strickler_factor = 1.0 / manning_factor
    lines = path.read_text().splitlines(keepends=True)

    out, n, in_block, expected_link = [], 0, False, 1
    seen_values = set()
    for line in lines:
        if line.lstrip().startswith(':OC35'):
            in_block, out = True, out + [line]
            continue
        if in_block and line.lstrip().startswith(':'):
            in_block = False  # a later block started
        if not in_block:
            out.append(line)
            continue

        fields = line.split()
        is_header = (len(fields) == 5
                     and '.' not in fields[0] and '.' not in fields[4]
                     and fields[0].isdigit() and fields[4].isdigit()
                     and int(fields[0]) == expected_link)
        if not is_header:
            out.append(line)
            continue

        old = fields[3]
        seen_values.add(old)
        new = f"{float(old) * strickler_factor:.{len(old.split('.')[1])}f}"
        # Replace only the 4th field, preserving the original column width.
        idx = line.index(old, line.index(fields[2]) + len(fields[2]))
        out.append(line[:idx] + new.rjust(len(old)) + line[idx + len(old):])
        n += 1
        expected_link += 1

    if n == 0:
        raise ValueError(f"No :OC35 channel-link header lines found in "
                         f"{path.name} -- layout not as expected.")
    path.write_text(''.join(out))
    return n, sorted(seen_values)


def build_run_folder(src_model_input, dest_root, catchment, parameter,
                     direction, magnitude, copy_met, lean_output):
    """Create one isolated run folder and return a manifest row."""
    sign = DIRECTIONS[direction]
    manning_factor = 1.0 + sign * magnitude / 100.0
    run_id = f"ID_STRING_{catchment}_{parameter}_{direction}{magnitude:g}"
    dest = dest_root / run_id / 'model_input'
    dest.mkdir(parents=True, exist_ok=True)

    # `lai` joins `manning` on the post-Prepare route: Prepare silently
    # discards LAI perturbations >= 1.0 (see patch_etd_lai).
    needs_prepare = parameter not in ('manning', 'lai')
    for item in sorted(src_model_input.iterdir()):
        if not item.is_file():
            continue
        name = item.name
        if name.startswith(STALE_PREFIXES) or name in ('.DS_Store',):
            continue
        if needs_prepare and name.startswith(GENERATED_PREFIX):
            continue  # Prepare will regenerate; see module docstring
        target = dest / name
        is_met = name.endswith('.csv') and 'LibraryFile' not in name
        if is_met and not copy_met:
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(item.resolve())
        else:
            shutil.copy2(item, target)

    # Apply the perturbation.
    if needs_prepare:
        n_rows = patch_library_file(
            dest / f'ID_STRING_{catchment}_LibraryFile.xml',
            parameter, manning_factor)
        detail = f"{n_rows} LibraryFile rows"
    elif parameter == 'lai':
        n_rows = patch_etd_lai(
            dest / f'input_ID_STRING_{catchment}_etd.txt', manning_factor)
        detail = f"{n_rows} :ET7 vegetation rows in etd.txt (Prepare bypassed)"
    else:
        n_rows, seen = patch_ocd_channel_roughness(
            dest / f'input_ID_STRING_{catchment}_ocd.txt', manning_factor)
        detail = (f"{n_rows} channel links, Strickler "
                  f"{','.join(seen)} -> x{1/manning_factor:.4f}")

    if lean_output:
        _strip_heavy_output(dest / f'rundata_ID_STRING_{catchment}.txt')

    _write_run_bat(dest, catchment, needs_prepare, run_id, parameter)

    log.info(f" {run_id}: {detail}")
    return {
        'run_id': run_id, 'catchment_id': catchment, 'parameter': parameter,
        'direction': direction, 'magnitude_pct': sign * magnitude,
        'applied_factor': manning_factor,
        'strickler_factor': (1.0 / manning_factor if parameter == 'manning'
                             else ''),
        'needs_prepare': needs_prepare, 'rows_changed': n_rows,
        'folder': str(dest.parent),
    }


def _strip_heavy_output(rundata_path):
    """Blank the HDF (50) and water-flow-print (23) output entries -- ~1 GB
    per run that nothing downstream reads. Opt-in only."""
    lines = rundata_path.read_text().splitlines(keepends=True)
    out, blank_next = [], False
    for line in lines:
        if blank_next:
            out.append('  \n')
            blank_next = False
            continue
        out.append(line)
        if line.lstrip().startswith(('50:', '23:')):
            blank_next = True
    rundata_path.write_text(''.join(out))


def _write_run_bat(dest, catchment, needs_prepare, run_id, parameter):
    """Convenience launcher. VERIFY THIS MATCHES how the baseline 18 runs
    were actually invoked before relying on it -- the baseline logs show the
    folder and rundata name being echoed, which may mean SHETRAN.exe prompts
    for them rather than taking them as arguments."""
    if needs_prepare:
        prepare = (f"SHETRAN-Prepare.exe ID_STRING_{catchment}_LibraryFile.xml\n"
                   "if errorlevel 1 exit /b 1\n")
    else:
        patched = 'etd.txt' if parameter == 'lai' else 'ocd.txt'
        prepare = (f":: no Prepare -- {patched} was patched directly.\n"
                   f":: DO NOT run SHETRAN-Prepare here: it would regenerate\n"
                   f":: {patched} and silently discard the perturbation.\n")
    (dest / 'run.bat').write_text(
        "@echo off\n"
        f":: {run_id}\n"
        'cd /d "%~dp0"\n'
        f"{prepare}"
        f"SHETRAN.exe rundata_ID_STRING_{catchment}.txt\n"
    )


#############################################################
# COMMAND LINE UTILITIES
#############################################################
@click.command("build sensitivity runs")
@click.option("--source_path", default=None, required=True,
              help="Folder containing the baseline ID_STRING_* catchment folders")
@click.option("--output_path", default=None, required=True,
              help="Folder to write the generated run folders into")
@click.option("--catchments", default='18003',
              help="Comma-separated catchment ids (default: 18003, i.e. Tier A)")
@click.option("--parameters", default='ksat,lai,canopy,manning',
              help="Comma-separated from: ksat, lai, canopy, manning")
@click.option("--magnitude", default=30.0, help="Perturbation %% (default 30)")
@click.option("--directions", default='p,m',
              help="Which directions to build: 'p' (increase), 'm' (decrease) "
                   "or both (default). Use a single direction to rebuild one "
                   "run without disturbing a completed one in the same folder.")
@click.option("--copy_met/--symlink_met", default=True,
              help="Copy the large met CSVs (portable, default) or symlink "
                   "them (saves ~3 GB/run, macOS-local only -- symlinks will "
                   "NOT survive transfer to a Windows VM)")
@click.option("--lean_output", is_flag=True, default=False,
              help="Blank the HDF and print-output entries in rundata "
                   "(~1 GB/run saved; nothing downstream reads them)")
@click.option("--dry_run", is_flag=True, default=False,
              help="List what would be generated, write nothing")
def build_sensitivity_runs(source_path, output_path, catchments, parameters,
                           magnitude, directions, copy_met, lean_output, dry_run):

    log.info("\n --- \n Build SHETRAN sensitivity run folders\n --- \n")

    src_root = Path(source_path)
    dest_root = Path(output_path)
    ids = [c.strip() for c in catchments.split(',') if c.strip()]
    params = [p.strip() for p in parameters.split(',') if p.strip()]

    bad = [p for p in params if p not in PARAMETERS]
    if bad:
        raise click.BadParameter(f"Unknown parameter(s) {bad}; "
                                 f"choose from {list(PARAMETERS)}")

    dirs = [d.strip() for d in directions.split(',') if d.strip()]
    bad_d = [d for d in dirs if d not in DIRECTIONS]
    if bad_d:
        raise click.BadParameter(f"Unknown direction(s) {bad_d}; "
                                 f"choose from {list(DIRECTIONS)}")

    n_runs = len(ids) * len(params) * len(dirs)
    log.info(f" Catchments : {ids}")
    log.info(f" Parameters : {params}")
    log.info(f" Magnitude  : +/-{magnitude:g}% (on Manning's n for 'manning')")
    log.info(f" Directions : {dirs}")
    log.info(f" Met files  : {'copied' if copy_met else 'SYMLINKED'}")
    log.info(f" Runs       : {n_runs}\n")

    if dry_run:
        for c in ids:
            for p in params:
                for d in dirs:
                    log.info(f"  would build ID_STRING_{c}_{p}_{d}{magnitude:g}")
        log.info("\n Dry run -- nothing written.")
        return

    rows, errors = [], []
    for catchment in ids:
        src = src_root / f'ID_STRING_{catchment}' / 'model_input'
        if not src.is_dir():
            log.error(f" ✗ {catchment}: no model_input at {src}")
            errors.append(catchment)
            continue
        for parameter in params:
            for direction in dirs:
                try:
                    rows.append(build_run_folder(
                        src, dest_root, catchment, parameter, direction,
                        magnitude, copy_met, lean_output))
                except Exception as e:
                    log.error(f" ✗ {catchment}/{parameter}/{direction}: {e}")
                    errors.append(f"{catchment}_{parameter}_{direction}")

    if not rows:
        log.error(" No run folders built.")
        return

    manifest = dest_root / 'sensitivity_run_manifest.csv'
    df = pd.DataFrame(rows)
    if manifest.exists():  # second wave (Tier B) appends to the first
        df = pd.concat([pd.read_csv(manifest), df], ignore_index=True) \
               .drop_duplicates(subset='run_id', keep='last')
    df.to_csv(manifest, index=False)

    log.info(f"\n Manifest: {manifest}")
    log.info(f"\n --- \n Built {len(rows)}/{n_runs} run folders")
    log.info(" Each folder is independent -- run them in parallel.")
    log.info(" ⚠ Check run.bat matches how the baseline runs were invoked "
             "before launching the batch.")
    if errors:
        log.error(f" Failed: {errors}\n --- \n")


if __name__ == "__main__":
    build_sensitivity_runs()

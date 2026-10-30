# -*- coding: utf-8 -*-
"""==============================================================================
Title          :apply_gauge_factors.py
Description    :Applies a band x month correction-factor table to an
               existing SHETRAN precipitation input file, replacing the Manz
               et al. (2017) correction, without loading the data from the
               Open Data Cube again. For each cell and day:
                   P_new = P_current * factor(band, month) / manz_factor(band)
               Used with the per-subzone CHIRPS factors. The name comes from
               an earlier, gauge-based version of the correction.
Author         :Luis FP Velasquez
Inputs         :<field>_<value>/model_input/<field>_<value>_<precipvar>_<YYYYMM>_<YYYYMM>.csv,
               the matching _map.txt and dem_mean file, the factor file and
               config.ini ([time_period], [era_land], [bias_correction],
               [res_setting])
Outputs        :the precipitation CSV, corrected in place; the original is
               kept as *.premanz.bak. A summary per band is printed.
Usage          :python apply_gauge_factors.py --unique_field SZH
                --unique_value 2601 --factors factors_SZH_2601.csv
                [--no-manz-divide for a file written without the Manz
                correction]
=============================================================================="""
from configparser import ConfigParser
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import click

BANDS = [(-1, 1000, "0_<1000"), (1000, 2000, "1_1000-2000"),
         (2000, 3500, "2_2000-3500"), (3500, 9999, "3_>3500")]


def band_of(a):
    for lo, hi, lab in BANDS:
        if lo < a <= hi:
            return lab
    return "unknown"


def elevation_to_manz(elev, cfg):
    f1 = cfg.getfloat("bias_correction", "precip_factor_1000_2000m")
    f2 = cfg.getfloat("bias_correction", "precip_factor_2000_3500m")
    f3 = cfg.getfloat("bias_correction", "precip_factor_above_3500m")
    b1 = cfg.getfloat("bias_correction", "elev_band_1_min")
    b1x = cfg.getfloat("bias_correction", "elev_band_1_max")
    b2x = cfg.getfloat("bias_correction", "elev_band_2_max")
    if elev < b1:   return 1.0
    if elev < b1x:  return f1
    if elev < b2x:  return f2
    return f3


def build_uid_elevation(wrk, field, value, precipvar, cfg):
    """{uid_str: elevation_m} by matching dem_mean grid to the precip map grid,
    cell by cell (as in setting_climate_variables_odc.py)."""
    suffix = cfg.get("bias_correction", "dem_mean_suffix")
    nd = cfg.getint("res_setting", "NO_DATA")
    dem = wrk / f"model_input/{field}_{value}{suffix}"
    mp  = wrk / f"model_input/{field}_{value}_{precipvar}_map.txt"
    dg = np.loadtxt(dem, skiprows=6); ug = np.loadtxt(mp, skiprows=6)
    if dg.shape != ug.shape:
        raise SystemExit(f"DEM grid {dg.shape} != map grid {ug.shape}")
    valid = (ug != nd) & (dg != nd)
    return {str(int(round(u))): float(e) for u, e in zip(ug[valid], dg[valid])}


@click.command()
@click.option("--unique_field", required=True)
@click.option("--unique_value", required=True)
@click.option("--factors", default="gauge_precip_factors.csv")
@click.option("--config", "config_path", default="config.ini")
@click.option("--manz-divide/--no-manz-divide", default=True,
              help="Divide out the Manz factor the CSV already carries (default on).")
def main(unique_field, unique_value, factors, config_path, manz_divide):
    cfg = ConfigParser(); cfg.read(config_path)
    start = cfg.get("time_period", "start_date")
    end   = cfg.get("time_period", "end_date")
    variables = cfg.get("era_land", "lst_era_var").split(",")
    precipvar = [v.strip() for v in variables if "precipitation" in v][0]

    wrk = Path(f"{unique_field}_{unique_value}")
    fname = (f"{unique_field}_{unique_value}_{precipvar}"
             f"_{start[:4]}{start[5:7]}_{end[:4]}{end[5:7]}.csv")
    csv_path = wrk / "model_input" / fname
    if not csv_path.exists():
        raise SystemExit(f"Not found: {csv_path}")

    # idempotent re-runs: if a backup already exists, this CSV was corrected
    # before, so restore the pristine original FIRST and correct from that —
    # never correct an already-corrected file.
    bak_path = Path(str(csv_path) + ".premanz.bak")
    if bak_path.exists():
        print(f"Restoring pristine {csv_path.name} from {bak_path.name} "
              f"before (re)applying — keeps re-runs idempotent.")
        shutil.copy(str(bak_path), str(csv_path))

    # factor table -> {band: [12 monthly factors]}
    ft = pd.read_csv(factors)
    fmap = {}
    for band, d in ft.groupby("band"):
        v = d.set_index(d["month"].astype(int))["factor"]
        fmap[band] = np.array([float(v.get(m, 1.0)) for m in range(1, 13)])

    uid_elev = build_uid_elevation(wrk, unique_field, unique_value, precipvar, cfg)

    df = pd.read_csv(csv_path)
    cols = list(df.columns)
    dates = pd.date_range(start, end, freq="D")
    if len(dates) != len(df):
        print(f"WARNING: {len(df)} rows vs {len(dates)} dates — check [time_period].")
    months = np.array([d.month for d in dates])                 # 1..12 per row

    audit = {}
    n_missing = 0
    for c in cols:
        elev = uid_elev.get(str(c))
        if elev is None:
            n_missing += 1
            continue
        band = band_of(elev)
        gfac_month = fmap.get(band, np.ones(12))                 # 12-vector
        col_mult = gfac_month[months - 1]                       # per-row multiplier
        if manz_divide:
            col_mult = col_mult / elevation_to_manz(elev, cfg)  # remove old Manz
        df[c] = df[c].to_numpy() * col_mult
        audit.setdefault(band, []).append(float(np.mean(col_mult)))

    df = df.clip(lower=0)
    if not bak_path.exists():                 # preserve the FIRST (pristine) backup only
        shutil.copy(str(csv_path), str(bak_path))
    df.to_csv(csv_path, index=False)

    print(f"Corrected {csv_path.name}  (backup: {csv_path.name}.premanz.bak)")
    if n_missing:
        print(f"  {n_missing} column(s) had no elevation match — left unchanged.")
    print("  mean net multiplier applied, by band:")
    for band in sorted(audit):
        print(f"    {band:14}: x{np.mean(audit[band]):.3f}  ({len(audit[band])} cells)")


if __name__ == "__main__":
    main()

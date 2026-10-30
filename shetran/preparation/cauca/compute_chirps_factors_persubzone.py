# -*- coding: utf-8 -*-
"""==============================================================================
Title          :compute_chirps_factors_persubzone.py
Description    :Per-subzone CHIRPS correction factors for ERA5-Land
               precipitation, by linear scaling (Teutschbein and Seibert
               2012). For each subzone, elevation band and calendar month:
                   factor = mean CHIRPS / mean ERA5-Land, 1990-2020
               CHIRPS comes from the Google Earth Engine export
               (chirps_bysubzone_gee.js); ERA5-Land from the subzone's own
               model precipitation file, with the Manz et al. (2017) factors
               divided out. Section 3.5 and Appendix A.
Author         :Luis FP Velasquez
Outputs        :factors_SZH_<code>.csv (band, month, factor, chirps_mm,
               era5_model_mm), one per subzone
Usage          :run from the folder holding config.ini and the SZH_<code>/
               catchment folders:
                python compute_chirps_factors_persubzone.py --field SZH
                --gee cauca_chirps_by_subzone_band_monthly.csv
Notes          :The precipitation files are read in chunks (--chunk) to
               limit memory use. Each subzone's mean annual rainfall before
               and after correction is printed.
=============================================================================="""
from configparser import ConfigParser
from pathlib import Path
import glob
import numpy as np
import pandas as pd
import click

BANDS = [(-1, 1000, "0_<1000"), (1000, 2000, "1_1000-2000"),
         (2000, 3500, "2_2000-3500"), (3500, 9999, "3_>3500")]
BAND_LABEL = {0: "0_<1000", 1: "1_1000-2000", 2: "2_2000-3500", 3: "3_>3500"}


def band_of(a):
    if a is None:
        return None
    for lo, hi, lab in BANDS:
        if lo < a <= hi:
            return lab
    return None


def manz(lab, cfg):
    if lab == "0_<1000":
        return 1.0
    if lab == "1_1000-2000":
        return cfg.getfloat("bias_correction", "precip_factor_1000_2000m")
    if lab == "2_2000-3500":
        return cfg.getfloat("bias_correction", "precip_factor_2000_3500m")
    return cfg.getfloat("bias_correction", "precip_factor_above_3500m")


def uid_elev(wrk, f, v, pv, cfg):
    suf = cfg.get("bias_correction", "dem_mean_suffix"); nd = cfg.getint("res_setting", "NO_DATA")
    dem = wrk / f"model_input/{f}_{v}{suf}"; mp = wrk / f"model_input/{f}_{v}_{pv}_map.txt"
    if not dem.exists() or not mp.exists():
        return {}
    dg = np.loadtxt(dem, skiprows=6); ug = np.loadtxt(mp, skiprows=6)
    if dg.shape != ug.shape:
        return {}
    valid = (ug != nd) & (dg != nd)
    return {str(int(round(u))): float(e) for u, e in zip(ug[valid], dg[valid])}


def era5_model_bandmonth(csv, colband, dates, cfg, chunk):
    """Streamed ERA5_model(band,month) mean monthly total for ONE catchment."""
    month_arr = dates.month.to_numpy()
    occ = {m: len(set(dates.year[dates.month == m])) for m in range(1, 13)}
    ncell = {}
    for c, b in colband.items():
        if b:
            ncell[b] = ncell.get(b, 0) + 1
    S = {}
    cols_by_band = {}
    for c, b in colband.items():
        if b:
            cols_by_band.setdefault(b, []).append(c)
    r0 = 0
    for ch in pd.read_csv(csv, chunksize=chunk):
        n = len(ch); mo = month_arr[r0:r0 + n]
        for b, cols in cols_by_band.items():
            rowsum = ch[cols].to_numpy(dtype="float64").sum(axis=1)
            for m in range(1, 13):
                sel = mo == m
                if sel.any():
                    S[(b, m)] = S.get((b, m), 0.0) + float(rowsum[sel].sum())
        r0 += n
    out = {}
    for (b, m), s in S.items():
        out[(b, m)] = (s / manz(b, cfg)) / (ncell[b] * occ[m])   # raw ERA5 mean monthly total
    return out, ncell


@click.command()
@click.option("--field", default="SZH")
@click.option("--gee", default="cauca_chirps_by_subzone_band_monthly.csv")
@click.option("--config", "cfgp", default="config.ini")
@click.option("--chunk", default=500)
def main(field, gee, cfgp, chunk):
    cfg = ConfigParser(); cfg.read(cfgp)
    start = cfg.get("time_period", "start_date"); end = cfg.get("time_period", "end_date")
    pv = [v.strip() for v in cfg.get("era_land", "lst_era_var").split(",") if "precipitation" in v][0]
    dates = pd.date_range(start, end, freq="D")
    fn = f"{{f}}_{{v}}_{pv}_{start[:4]}{start[5:7]}_{end[:4]}{end[5:7]}.csv"

    # CHIRPS per subzone x band x calendar-month (mean over years)
    g = pd.read_csv(gee)
    g["band"] = pd.to_numeric(g["band"], errors="coerce").astype("Int64").map(BAND_LABEL)
    g["chirps_mm"] = pd.to_numeric(g["chirps_mm"], errors="coerce")
    g["month"] = g["ym"].str[5:7].astype(int)
    g["szh"] = g["szh"].astype(str).str.replace(r"\.0$", "", regex=True)
    chirps = (g.groupby(["szh", "band", "month"])["chirps_mm"].mean().reset_index())

    print(f"{'catchment':14} {'current':>9} {'corrected':>10}   (gauge-consistent upper ~1685-2556)")
    for d in sorted(glob.glob(f"{field}_*")):
        code = d.split("_", 1)[1]
        wrk = Path(d)
        csv = wrk / "model_input" / fn.format(f=field, v=code)
        if not csv.exists():
            print(f"  {d}: CSV not found"); continue
        ue = uid_elev(wrk, field, code, pv, cfg)
        if not ue:
            print(f"  {d}: no elevation lookup"); continue
        hdr = pd.read_csv(csv, nrows=0).columns.tolist()
        colband = {c: band_of(ue.get(str(c))) for c in hdr}

        era5, ncell = era5_model_bandmonth(csv, colband, dates, cfg, chunk)
        csub = chirps[chirps["szh"] == str(code)]
        if csub.empty:
            print(f"  {d}: no CHIRPS rows for szh={code} (check SZH_PROP join)"); continue
        cmap = {(r.band, int(r.month)): float(r.chirps_mm) for _, r in csub.iterrows()}

        rows = []
        for (b, m), e in era5.items():
            ch = cmap.get((b, m))
            if ch is None or e <= 0:
                continue
            rows.append({"band": b, "month": m, "factor": ch / e,
                         "chirps_mm": ch, "era5_model_mm": e})
        if not rows:
            print(f"  {d}: no band/month overlap between CHIRPS and model"); continue
        fac = pd.DataFrame(rows).sort_values(["band", "month"])
        fac.to_csv(f"factors_{field}_{code}.csv", index=False)

        # gate print: current vs corrected catchment mean annual (cell-weighted)
        N = sum(ncell.values())
        cur = sum((ncell[b] / N) * sum(era5[(b, m)] * manz(b, cfg) for m in range(1, 13))
                  for b in ncell)
        cor = 0.0
        for b in ncell:
            band_year = sum(cmap.get((b, m), era5[(b, m)]) for m in range(1, 13))
            cor += (ncell[b] / N) * band_year
        print(f"  {field}_{code:8} {cur:9.0f} {cor:10.0f}")

    print("\nWrote factors_<FIELD>_<code>.csv per catchment. Apply each with:")
    print(f'  for d in {field}_*; do c=${{d#{field}_}}; '
          f'python apply_gauge_factors.py --unique_field {field} --unique_value "$c" '
          f'--factors "factors_{field}_$c.csv"; done')


if __name__ == "__main__":
    main()

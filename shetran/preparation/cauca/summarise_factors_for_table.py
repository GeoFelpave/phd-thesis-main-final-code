# -*- coding: utf-8 -*-
"""==============================================================================
Title          :summarise_factors_for_table.py
Description    :Summarises the per-subzone factor files by elevation band
               for the CHIRPS correction table in Section 3.5
               (tab:chirps_factors): number of subzones containing the band,
               mean and range of the annual factor across subzones (annual
               factor = sum of CHIRPS / sum of ERA5-Land over the 12
               months), and range of the basin-mean monthly factor. Prints
               the values and the LaTeX table rows.
Author         :Luis FP Velasquez
Usage          :python summarise_factors_for_table.py
                [--glob "factors_SZH_*.csv"]
=============================================================================="""
import glob as _glob
import numpy as np
import pandas as pd
import click

BAND_ORDER = ["0_<1000", "1_1000-2000", "2_2000-3500", "3_>3500"]
BAND_TEX = {
    "0_<1000":     ("Band 0", "$<$1{,}000"),
    "1_1000-2000": ("Band 1", "1{,}000--2{,}000"),
    "2_2000-3500": ("Band 2", "2{,}000--3{,}500"),
    "3_>3500":     ("Band 3", "$>$3{,}500"),
}


@click.command()
@click.option("--glob", "pattern", default="factors_SZH_*.csv")
def main(pattern):
    files = sorted(_glob.glob(pattern))
    if not files:
        raise SystemExit(f"No files match {pattern} — run compute_chirps_factors_persubzone.py first.")

    # per subzone x band: annual factor = sum(chirps)/sum(era5); plus monthly factors
    ann = {b: [] for b in BAND_ORDER}          # per-subzone annual factors
    mon = {b: {m: [] for m in range(1, 13)} for b in BAND_ORDER}  # monthly factors across subzones
    nsz = {b: 0 for b in BAND_ORDER}

    for f in files:
        d = pd.read_csv(f)
        if not {"band", "month", "factor"}.issubset(d.columns):
            print(f"  skip {f}: unexpected columns {list(d.columns)}"); continue
        for b, db in d.groupby("band"):
            if b not in ann:
                continue
            nsz[b] += 1
            if {"chirps_mm", "era5_model_mm"}.issubset(db.columns):
                e = db["era5_model_mm"].sum()
                if e > 0:
                    ann[b].append(db["chirps_mm"].sum() / e)
            for _, r in db.iterrows():
                mon[b][int(r["month"])].append(float(r["factor"]))

    print(f"{len(files)} subzone factor files\n")
    print(f"{'band':14} {'n':>3} {'ann_mean':>9} {'ann_range':>16} {'mon_range':>16}")
    tex_rows = []
    for b in BAND_ORDER:
        a = np.array(ann[b], dtype=float)
        if a.size == 0:
            print(f"{b:14} {nsz[b]:>3}   (no data)")
            continue
        ann_mean = a.mean()
        ann_lo, ann_hi = a.min(), a.max()
        mon_means = [np.mean(mon[b][m]) for m in range(1, 13) if mon[b][m]]
        mon_lo, mon_hi = min(mon_means), max(mon_means)
        print(f"{b:14} {nsz[b]:>3} {ann_mean:9.2f} "
              f"{ann_lo:6.2f}-{ann_hi:<6.2f}   {mon_lo:6.2f}-{mon_hi:<6.2f}")
        tag, rng = BAND_TEX[b]
        tex_rows.append(
            f"            {tag} & {rng} & {nsz[b]} & {ann_mean:.2f} & "
            f"{ann_lo:.2f}--{ann_hi:.2f} & {mon_lo:.2f}--{mon_hi:.2f} \\\\")

    print("\n% ---- paste these four rows into tab:chirps_factors ----")
    print("\n".join(tex_rows))


if __name__ == "__main__":
    main()

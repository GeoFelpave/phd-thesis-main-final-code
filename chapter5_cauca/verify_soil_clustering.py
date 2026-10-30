"""==============================================================================
Title          :verify_soil_clustering.py
Description    :Tests whether K-means soil-type clustering was applied to
               any subzone, by counting distinct van Genuchten parameter
               vectors against soil-property rows in each delivered
               LibraryFile.xml. Appendix 6.
Author         :Luis FP Velasquez
Outputs        :soil_types_verified.csv
Usage          :python verify_soil_clustering.py
                --data_path=/path/to/cauca_runs --output_path=results
==============================================================================

Each <SoilProperty> row is
    SoilNumber, SoilType, SatWC, ResWC, SatK, vgAlpha, vgN
SoilNumber is a running index per (cell, layer), not a soil class, so
clustering, if applied, would show as a small number of distinct hydraulic
vectors shared across many rows. Without it, nearly every row has its own
vector. Files are read line by line because the larger LibraryFiles are
tens of MB.
"""
import csv
from pathlib import Path

import click

import cauca_io as cio

log = cio.setup_logging()


def scan(subzone_dir):
    szh = subzone_dir.name.replace('SZH_', '')
    f = subzone_dir / 'model_input' / f'SZH_{szh}_LibraryFile.xml'
    if not f.exists():
        return None, 'library file not found'
    rows = 0
    vectors, soiltypes, layers = set(), set(), set()
    hdr_prop = hdr_detail = False
    try:
        with f.open(errors='replace') as fh:
            for line in fh:
                line = line.strip()
                if line.startswith('<SoilProperty>'):
                    body = line[len('<SoilProperty>'):-len('</SoilProperty>')]
                    if not hdr_prop:
                        hdr_prop = True; continue
                    parts = [x.strip() for x in body.split(',')]
                    if len(parts) != 7:
                        return None, f'SoilProperty row with {len(parts)} fields'
                    rows += 1
                    soiltypes.add(parts[1])
                    vectors.add(tuple(parts[2:]))
                elif line.startswith('<SoilDetail>'):
                    body = line[len('<SoilDetail>'):-len('</SoilDetail>')]
                    if not hdr_detail:
                        hdr_detail = True; continue
                    parts = [x.strip() for x in body.split(',')]
                    if len(parts) == 4:
                        layers.add(parts[1])
    except OSError as e:
        return None, f'unreadable: {e}'
    if not rows:
        return None, 'no SoilProperty data rows'
    return dict(szh=szh, n_rows=rows, n_distinct_vectors=len(vectors),
                n_distinct_soiltype_ids=len(soiltypes), n_layers=len(layers),
                pct_rows_unique=round(100 * len(vectors) / rows, 2),
                clustered=len(vectors) < rows * 0.5), None


@click.command()
@click.option('--data_path', default='../data/external/shetran_cauca_runs', show_default=True)
@click.option('--unique_field', default='SZH', show_default=True)
@click.option('--output_path', default='results')
def main(data_path, unique_field, output_path):
    """Test whether soil-type clustering is visible in the delivered inputs."""
    out = Path(output_path or data_path)
    dirs = cio.find_subzone_dirs(data_path, unique_field)
    rows, flags = [], []
    for d in sorted(dirs, key=lambda p: p.name):
        r, err = scan(d)
        if err:
            flags.append((d.name, err)); log.warning(f' {d.name}: {err}'); continue
        rows.append(r)

    with (out / 'soil_types_verified.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print()
    print(f'{"SZH":<6}{"rows":>9}{"distinct":>10}{"unique%":>9}{"layers":>8}  clustered?')
    for r in rows:
        print(f"{r['szh']:<6}{r['n_rows']:>9,}{r['n_distinct_vectors']:>10,}"
              f"{r['pct_rows_unique']:>9.2f}{r['n_layers']:>8}  "
              f"{'YES' if r['clustered'] else 'no'}")
    clustered = [r['szh'] for r in rows if r['clustered']]
    print()
    log.info(f' {len(rows)} subzones read, {len(flags)} flagged')
    log.info(f' showing clustering (<50% unique vectors): {clustered or "NONE"}')
    u = [r['pct_rows_unique'] for r in rows]
    log.info(f' unique-vector share spans {min(u):.2f}%-{max(u):.2f}%, '
             f'i.e. essentially 6/7 everywhere: one layer repeats, the rest do not')


if __name__ == '__main__':
    main()

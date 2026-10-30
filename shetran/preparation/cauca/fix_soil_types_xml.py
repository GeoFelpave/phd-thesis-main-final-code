# -*- coding: utf-8 -*-
"""==============================================================================
Title          :fix_soil_types_xml.py
Description    :Reduces the number of distinct soil types in an existing
               SHETRAN LibraryFile.xml by clustering grid cells with similar
               soil properties (MiniBatchKMeans), without re-running the
               input preparation. Used for catchments where SHETRAN failed
               with error "1001 E OCCHK0 - array-size parameter too small".
Author         :Luis FP Velasquez
Outputs        :<original name>_fixed.xml next to the original
               (--overwrite replaces the original instead)
Usage          :python fix_soil_types_xml.py --xml_path=<LibraryFile.xml>
                --max_soil_types=15000
Notes          :SHETRAN's soil-type arrays have a fixed size (NSEE=160000 in
               this build). Because soil_type_layer_ID =
               (soil_type_ID - 1) * 7 + layer, the usable limit is
               NSEE / 7 = 22,857 soil profiles. HiHydroSoil gave nearly one
               soil type per cell, which exceeded the limit in the larger UK
               catchments (15006, 55023, 76007, 8006, 21009).
=============================================================================="""
import re
import shutil
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import click
import xml.etree.ElementTree as ET
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger(__name__)
    console = logging.StreamHandler()
    log.addHandler(console)
    log.setLevel(level)
    return log


log = setup_logging()

N_LAYERS = 7
NSEE_CEILING = 160000


def _parse_csv_rows(elements, expected_numeric_cols):
    """Parse a list of <SoilProperty>/<SoilDetail> elements (each a
    comma-separated text string) into a DataFrame, automatically skipping
    the header row (detected by failing to parse as numeric) rather than
    relying on knowing the exact header text.
    """
    rows = []
    header = None
    for el in elements:
        parts = [p.strip() for p in el.text.split(',')]
        try:
            numeric_parts = [float(p) for p in parts]
            rows.append(numeric_parts)
        except ValueError:
            # This is the header row (text labels, not numbers) — keep
            # it so we can preserve the exact same header text later.
            header = el.text
    df = pd.DataFrame(rows, columns=expected_numeric_cols)
    return df, header


def fix_soil_types(xml_path, max_soil_types=15000):
    """Read an existing LibraryFile.xml, re-group its soil types via
    clustering to guarantee the result fits under SHETRAN's NSEE limit,
    and return the modified XML tree ready to write out.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    soil_properties_el = root.find('SoilProperties')
    soil_details_el = root.find('SoilDetails')

    if soil_properties_el is None or soil_details_el is None:
        raise ValueError(
            f"Could not find <SoilProperties>/<SoilDetails> in {xml_path} — "
            f"is this a valid SHETRAN LibraryFile.xml?"
        )

    property_elements = soil_properties_el.findall('SoilProperty')
    detail_elements = soil_details_el.findall('SoilDetail')

    # Column order matches setting_soil_properties_odc.py's
    # lst_soil_properties / lst_soil_details exactly.
    prop_cols = ['soil_number', 'soil_type_layer_ID', 'WCsat', 'WCres', 'Ksat', 'ALFA', 'N']
    detail_cols = ['soil_category_ID', 'soil_layer', 'soil_type_layer_ID', 'soil_depth_meters']

    df_prop, prop_header = _parse_csv_rows(property_elements, prop_cols)
    df_detail, detail_header = _parse_csv_rows(detail_elements, detail_cols)

    log.info(f" Parsed {len(df_prop)} SoilProperty row(s), {len(df_detail)} SoilDetail row(s)")

    n_old_types = df_prop['soil_type_layer_ID'].nunique()
    log.info(f" Current unique soil_type_layer_ID count: {n_old_types} "
             f"(NSEE={NSEE_CEILING}, {'EXCEEDS' if n_old_types > NSEE_CEILING else 'within'} limit)")

    # The SoilProperty table can contain duplicate soil_type_layer_ID values
    # (two soil_number entries with the same ID and identical properties).
    # Merging SoilDetail on that ID without removing them doubles the layer
    # count of the affected cells (7 -> 14), which made SHETRAN-Prepare fail
    # (error VS08a). The duplicates are identical, so one is kept.
    n_dupes = len(df_prop) - df_prop['soil_type_layer_ID'].nunique()
    if n_dupes > 0:
        log.warning(
            f" Found {n_dupes} duplicate soil_type_layer_ID value(s) in "
            f"the ORIGINAL SoilProperty table (pre-existing pipeline "
            f"quirk, not introduced by this script) — removing duplicates "
            f"before merging to prevent row-doubling in the output."
        )
        df_prop = df_prop.drop_duplicates(subset='soil_type_layer_ID', keep='first')

    # --- Reconstruct each grid cell's full 7-layer profile ---
    # Join SoilDetail -> SoilProperty via the OLD soil_type_layer_ID to
    # recover each (soil_category_ID, soil_layer)'s property values.
    df_merged = df_detail.merge(
        df_prop[['soil_type_layer_ID', 'WCsat', 'WCres', 'Ksat', 'ALFA', 'N']],
        on='soil_type_layer_ID',
        how='left'
    )

    # Safety net: the merge above must be one-to-one — row count must be
    # unchanged. If this ever fires, something is still producing
    # duplicate soil_type_layer_ID values that weren't caught above.
    if len(df_merged) != len(df_detail):
        raise ValueError(
            f"Merge changed row count ({len(df_detail)} -> {len(df_merged)}) "
            f"— SoilProperty still has duplicate soil_type_layer_ID values "
            f"after deduplication. This should not happen; investigate "
            f"before trusting the output."
        )

    n_missing = df_merged['WCsat'].isna().sum()
    if n_missing:
        raise ValueError(
            f"{n_missing} SoilDetail row(s) reference a soil_type_layer_ID "
            f"not found in SoilProperty — XML may be malformed or truncated."
        )

    lst_cols_charact = ['ALFA', 'Ksat', 'N', 'WCres', 'WCsat']

    df_clustering = df_merged.copy()
    df_clustering['Ksat'] = np.log10(df_clustering['Ksat'].clip(lower=1e-6))

    # Pivot to ONE ROW PER GRID CELL (soil_category_ID), one column per
    # (property, layer) combination — the full 35-dimension feature vector.
    df_wide = df_clustering.pivot_table(
        index='soil_category_ID',
        columns='soil_layer',
        values=lst_cols_charact
    )
    df_wide.columns = [f'{prop}_L{layer}' for prop, layer in df_wide.columns]
    df_wide = df_wide.reset_index()

    feature_cols = [c for c in df_wide.columns if c != 'soil_category_ID']

    n_nan = df_wide[feature_cols].isna().sum().sum()
    if n_nan > 0:
        log.warning(f" {n_nan} NaN value(s) in soil feature matrix — filling with column mean.")
        df_wide[feature_cols] = df_wide[feature_cols].fillna(df_wide[feature_cols].mean())

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(df_wide[feature_cols])

    n_cells = len(df_wide)
    k = min(max_soil_types, n_cells)

    # Fit on a sample for speed on large catchments, predict for all cells.
    sample_size = min(20000, n_cells)
    if sample_size < n_cells:
        sample_idx = np.random.RandomState(42).choice(n_cells, sample_size, replace=False)
        fit_data = features_scaled[sample_idx]
    else:
        fit_data = features_scaled

    kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=1, batch_size=1024)
    kmeans.fit(fit_data)
    df_wide['new_soil_type_ID'] = kmeans.predict(features_scaled) + 1

    # Map new_soil_type_ID back onto every (cell, layer) row.
    df_merged = df_merged.merge(
        df_wide[['soil_category_ID', 'new_soil_type_ID']],
        on='soil_category_ID',
        how='left'
    )
    df_merged['new_soil_type_layer_ID'] = (
        (df_merged['new_soil_type_ID'] - 1) * N_LAYERS + df_merged['soil_layer']
    ).astype(int)

    # Physical consistency: every row sharing a new_soil_type_layer_ID
    # gets that group's MEAN property values (not each cell's own raw
    # value under a shared, ambiguous ID).
    group_keys = ['new_soil_type_ID', 'soil_layer']
    for col in lst_cols_charact:
        df_merged[col] = df_merged.groupby(group_keys)[col].transform('mean').round(4)

    n_new_types = df_merged['new_soil_type_ID'].nunique()
    max_new_type_layer_id = n_new_types * N_LAYERS
    log.info(f" New unique soil type count: {n_new_types} "
             f"(max_soil_types requested: {max_soil_types})")
    log.info(f" New max soil_type_layer_ID: {max_new_type_layer_id} "
             f"(NSEE={NSEE_CEILING}) — "
             f"{'OK, within limit' if max_new_type_layer_id <= NSEE_CEILING else 'STILL EXCEEDS LIMIT — reduce --max_soil_types'}")

    # --- Rebuild SoilProperty table: one row per unique new type+layer ---
    df_new_prop = (
        df_merged[['new_soil_type_layer_ID'] + lst_cols_charact]
        .drop_duplicates(subset='new_soil_type_layer_ID')
        .sort_values('new_soil_type_layer_ID')
        .reset_index(drop=True)
    )
    df_new_prop = df_new_prop.rename(columns={'new_soil_type_layer_ID': 'soil_type_layer_ID'})
    df_new_prop['soil_number'] = range(1, len(df_new_prop) + 1)
    df_new_prop = df_new_prop[prop_cols]  # restore original column order

    # --- Rebuild SoilDetail table: same row count as before, updated ID ---
    df_new_detail = df_merged[['soil_category_ID', 'soil_layer', 'new_soil_type_layer_ID', 'soil_depth_meters']].copy()
    df_new_detail = df_new_detail.rename(columns={'new_soil_type_layer_ID': 'soil_type_layer_ID'})
    df_new_detail = df_new_detail.sort_values(['soil_category_ID', 'soil_layer']).reset_index(drop=True)
    df_new_detail = df_new_detail[detail_cols]

    # --- Write back into the XML tree ---
    for el in list(soil_properties_el):
        soil_properties_el.remove(el)
    for el in list(soil_details_el):
        soil_details_el.remove(el)

    def _add_row(parent, tag, header_text, rows_df):
        header_el = ET.SubElement(parent, tag)
        header_el.text = header_text
        for _, row in rows_df.iterrows():
            el = ET.SubElement(parent, tag)
            # Match the ORIGINAL file's exact convention: every value,
            # including ID-like columns (SoilNumber, soil_type_layer_ID,
            # soil_category_ID, soil_layer), is written as a float with a
            # trailing ".0" where applicable — e.g. "1.0" not "1". This
            # happens in the original pipeline because pandas upcasts a
            # row containing mixed int/float columns to a single float64
            # array before converting to text. We replicate that exactly
            # here (zero deviation) rather than "cleaning up" to plain
            # integers.
            formatted = [str(float(val)) for val in row.values]
            el.text = ", ".join(formatted)

    _add_row(soil_properties_el, 'SoilProperty', prop_header, df_new_prop)
    _add_row(soil_details_el, 'SoilDetail', detail_header, df_new_detail)

    return tree, n_old_types, n_new_types, max_new_type_layer_id


@click.command("Fix SHETRAN LibraryFile.xml soil type count")
@click.option("--xml_path", required=True, help="Path to the LibraryFile.xml to fix")
@click.option("--max_soil_types", default=15000, type=int,
              help="Hard cap on unique soil types after fixing. Must satisfy "
                   "max_soil_types * 7 <= 160000 (NSEE for this SHETRAN build). "
                   "Default 15,000 gives a comfortable safety margin.")
@click.option("--overwrite", is_flag=True, default=False,
              help="Overwrite the original XML directly instead of writing "
                   "a new '<name>_fixed.xml' file. A .bak backup of the "
                   "original is always kept either way.")
def main(xml_path, max_soil_types, overwrite):
    xml_path = Path(xml_path)
    if not xml_path.exists():
        raise FileNotFoundError(f"XML file not found: {xml_path}")

    # Always keep a backup before touching anything.
    backup_path = xml_path.with_suffix(xml_path.suffix + '.bak')
    if not backup_path.exists():
        shutil.copy(xml_path, backup_path)
        log.info(f" Backup saved: {backup_path}")

    tree, n_old, n_new, max_id = fix_soil_types(xml_path, max_soil_types=max_soil_types)

    root = tree.getroot()
    ET.indent(tree, space="")
    treestring = "<?xml version='1.0'?>" + ET.tostring(root, encoding='unicode', method='xml')

    if overwrite:
        out_path = xml_path
    else:
        out_path = xml_path.with_name(xml_path.stem + '_fixed' + xml_path.suffix)

    with open(out_path, 'w') as f:
        f.write(treestring)

    log.info(f"\n --- \n Done: {n_old} -> {n_new} soil types "
             f"(max soil_type_layer_ID: {max_id}, NSEE={NSEE_CEILING})\n"
             f" Written to: {out_path}\n --- \n")


if __name__ == "__main__":
    main()

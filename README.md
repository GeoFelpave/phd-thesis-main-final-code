# Assessing Water Security and Human Vulnerability in Data-Scarce Catchments

Code for the PhD thesis *Assessing Water Security and Human Vulnerability
in Data-Scarce Catchments* (Luis FP Velasquez, Newcastle University).

The thesis develops an uncalibrated hydrological modelling framework built
from open Earth-observation data. SHETRAN is set up for 20 UK catchments
with gauged records, where its errors are measured (Chapter 4), and then
transferred to the Cauca basin in Colombia (Chapter 5), where its output
feeds IDEAM's water indices and a combined water-security and social
vulnerability index (Chapter 6).

This repository holds the final, curated code used to produce the results
in the thesis. It was assembled from the working project at submission, so
it does not include the development history. Its purpose is
reproducibility: for every reported table and figure,
[`RESULTS_MAP.md`](RESULTS_MAP.md) gives the script and output file it
comes from.

## Repository structure

| Folder | Thesis | Contents |
|---|---|---|
| [`odc/`](odc) | Chapter 3 | Building the Open Data Cube of Earth-observation inputs (ERA5-Land, hPET, CHIRPS, GLO-30 DEM, WorldCover, HiHydroSoil, GLHYMPS) |
| [`shetran/`](shetran) | Chapters 3, 4, 5; Appendix A | SHETRAN input preparation for the UK and Cauca models, the CHIRPS precipitation correction, and the model runs |
| [`catchment_selection/`](catchment_selection) | Chapter 4 (Section 4.1) | Selection of the 20 UK catchments as analogues of the three Cauca zones |
| [`chapter4_uk_benchmark/`](chapter4_uk_benchmark) | Chapter 4; Appendix B | Performance of uncalibrated SHETRAN against NRFA observations, flow signatures, ranking test, sensitivity |
| [`chapter5_cauca/`](chapter5_cauca) | Chapter 5; Appendices C to F | Water balance, ENSO, spatial patterns, trends and plausibility of the Cauca model |
| [`chapter6_water_security_vulnerability/`](chapter6_water_security_vulnerability) | Chapter 6; Chapter 3 study area | IDEAM water indices, comparison with ENA 2022, social vulnerability and the Combined Vulnerability Index |

Each folder has its own README with what each script does, how to run it
and what it writes. Chapters 1, 2 and 7 have no code.

## How the parts connect

```
odc/  ->  shetran/  ->  chapter4_uk_benchmark/  ->  chapter5_cauca/  ->  chapter6_water_security_vulnerability/
                ^                 ^
catchment_selection/  ------------+
```

- Chapter 5 reads the zone uncertainty intervals from
  `chapter4_uk_benchmark/results/`.
- Chapter 6 imports the Chapter 5 loaders (`chapter5_cauca/cauca_io.py`,
  `uncertainty_bounds.py`) and reads Chapter 4 results.

## Reproducing the results

There are two levels.

**From the stored results (no model runs needed).** Each chapter folder has
a `results/` folder with the CSV files behind the thesis. The summary and
index steps can be re-run from these alone, for example:

```bash
cd chapter6_water_security_vulnerability
uv sync
for s in calculate_ia calculate_iua calculate_irh calculate_ivh compare_ideam cvi; do
    uv run python $s.py --skip_figures
done
```

The chapter READMEs list which steps can be re-run this way.

**From the original data.** Rebuilding everything requires the input data
listed in [`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md), an Open Data Cube
(`odc/`), and the SHETRAN executables (`shetran/`). A full set of SHETRAN
runs takes several days per catchment.

## Environments

Chapters 4, 5 and 6 each have a `pyproject.toml` and `uv.lock` recording
the exact environment used (Python 3.13); install with
[uv](https://docs.astral.sh/uv/) using `uv sync` inside the chapter folder.
Figures are exported with Bokeh and need Firefox and geckodriver. The
catchment-selection notebook, the ODC code and the SHETRAN preparation ran
in separate Python environments; their requirements are given in their
READMEs.

## Data

No raw input data are included. The repository contains only derived
results: per-catchment and per-subzone statistics, model-derived summaries,
the CHIRPS correction factors, and the catchment-selection tables. Sources
and access for every dataset are listed in
[`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md). By default the scripts read
inputs from a `data/external/` folder at the top of the repository, which
is not tracked by git.

## Citation

If you use this code, please cite the thesis; citation details are in
[`CITATION.cff`](CITATION.cff).

## Licence

The code is released under the MIT licence ([`LICENSE`](LICENSE)). The
upload scripts in `odc/` are adapted from Digital Earth Africa's
[deafrica-scripts](https://github.com/digitalearthafrica/deafrica-scripts),
released under the Apache License 2.0. The thesis text and figures are not
covered by this licence. The input datasets remain under their providers'
terms (see `DATA_AVAILABILITY.md`).

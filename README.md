# Mental wellbeing and the sound of public spaces

Code for data analysis for the paper “The same public spaces sound worse to visitors with lower mental wellbeing”.

## Requirements

We tested the analyses with Python 3.13.7 and R 4.5.3. Make sure `Rscript` is on the system path. In a Python virtual environment, install the packages from the repository root.

```sh
python -m pip install -r requirements.txt
Rscript -e 'install.packages(c("dplyr","ggplot2","tidyr","readr","forcats","patchwork","ggrepel","quantreg","ordinal","purrr"), repos="https://cloud.r-project.org")'
```

We used dplyr 1.2.0, ggplot2 4.0.2, tidyr 1.3.2, readr 2.2.0, forcats 1.0.1, patchwork 1.3.2, ggrepel 0.9.8, quantreg 6.1, ordinal 2025.12.29 and purrr 1.2.1. The figures use Helvetica. Font substitution and graphics devices can affect their appearance.

## Usage

```sh
python run_all.py
```

The first run downloads the three public inputs below into `data/`. The program checks their SHA-256 digests on each run. To work offline, place the three files in `data/` and use `python run_all.py --offline`. Add `--serial` to run one analysis at a time.

The survey analyses include 3,950 respondents at 30 sites. The seven acoustic indicators are available for 3,742 respondents at 29 sites. All eight responses from Noorderplantsoen contribute to the survey sample only (Supplementary Methods S1.1).

## Data

1. [Chinese soundscape survey, Mendeley Data](https://doi.org/10.17632/wr5hrbpjbs), version 4. The program extracts `SSID_China_urban_soundscape_survey_2018_2025.xlsx` from the [archive](https://data.mendeley.com/public-api/zip/wr5hrbpjbs/download/4).
2. [Chinese sample identifiers](https://github.com/SJZU-Acoustics/soundscape-approp-place/blob/365e2ff68c00c671464de99a1279e7b418969eba/data/china_scaffold.csv) (`china_scaffold.csv`). These select 2,373 respondents from the workbook and supply the survey language and numerical ages for 15 free-text answers.
3. [European survey and acoustic indicators](https://github.com/SJZU-Acoustics/soundscape-approp-place/blob/365e2ff68c00c671464de99a1279e7b418969eba/data/europe_rows.csv) (`europe_rows.csv`). This file combines the questionnaire fields for 1,577 respondents from the [International Soundscape Database, Mitchell et al.](https://doi.org/10.5281/zenodo.10672568) with acoustic indicators that the authors calculated in BK Connect from the European recordings.

## File structure

- `fetch_data.py` retrieves the inputs. The field mapping in `analysis/01_prepare.py` adapts the [survey preparation code](https://github.com/SJZU-Acoustics/soundscape-approp-place/blob/365e2ff68c00c671464de99a1279e7b418969eba/build/build_core.py).
- `analysis/` contains the 22 analysis scripts and the site classifications. The scripts write intermediate results to `work/`.
- `display/` prepares the estimates, figures and tables. Site labels are in `display/site_labels.csv`.
- `output/` contains `estimates.csv`, Figures 1–4 and S1–S11 as PNG files, and Tables S1–S20 as LaTeX fragments. The fragments for S3 and S9 contain rows for multipage tables.

## Licence

The code is available under the [MIT licence](LICENSE). The public data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please credit the original survey deposits and the authors of the derived files when reusing them.

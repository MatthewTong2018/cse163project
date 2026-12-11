# The Aging Endurance Athlete: Competitive Peak Age & Performance Decline in Road Races

**Authors:** Matthew Tong & Thomas Astier  
**Course:** CSE 163 (Autumn 2026) — Intermediate Data Programming  
**Repository:** https://github.com/MatthewTong2018/cse163project

## Project Overview

This repository contains the data-processing, analysis, unit testing, datasets, and visualizations for our CSE 163 final project looking at competitive General Classification (GC) performance across rider ages in the **Tour de France** (Men, 2016–2026) and **Tour de France Femmes** (Women, 2022–2026).

## Repository File Descriptions

### Primary Final Project Python Modules
* **`data_processing.py`** *(Non-Testing Module 1)* — Loads the raw CSV tables from `data/`, parses ASO duration strings (e.g., `"82h 05' 45''"` and `"+ 00h 06' 26''"`) into seconds and minutes, handles `DNF`/`OTL` non-finishers, joins GC rankings with rider biographical records and edition elevation profiles, calculates the Top-20 contender and multi-Tour survivorship cohort flags, and totals the independent rider-level post-peak career slopes (RQ2), and collapses rider rows to the edition level (N = 16) for RQ3.
* **`analysis.py`** *(Non-Testing Module 2 — Main Runnable Program)* — Imports `data_processing.py` to get all final statistical analyses and sensitivity checks: competitive peak-age estimation with bootstrap 95% confidence intervals, Top-20 vs. peloton and survivorship cohort checks, rider-level Wilcoxon signed-rank and t-tests (RQ2), exploratory edition-level elevation correlations (RQ3), effect sizes in minutes / η² / ε² / Cliff's δ, and generates all four publication plots in `plots/`.
* **`test_project.py`** *(Testing Module)* — Unit testing using `assert` and deterministic toy datasets to check for `data_processing.py` and `analysis.py` (string-to-seconds parsing, age bracket boundaries, relational joins, DNF preservation, rider-level slope aggregation, edition-level RQ3 collapsing, Cliff's delta, and bootstrap confidence intervals).

### Supporting & Part 2 EDA Scripts
* **`scrape_data.py`** — Scrapes ASO rankings tables from `letour.fr` and `letourfemmes.fr` using `requests` and `BeautifulSoup`, and builds the multi-year CSV datasets inside `data/`.
* **`eda.py`** — Part 2 Exploratory Data Analysis script deals with missingness diagnostics, seven-number summaries, categorical counts, and initial EDA plots.
* **`test_eda.py`** — Part 2 unit testing script for `eda.py`.

### Data, Plots, and Environment Files
* **`data/`** — Contains unprocessed CSV datasets (`raw_gc_rankings.csv`, `rider_bio_ages.csv`, `stage_elevation_profiles.csv`, `joined_gc_riders.csv`, `joined_gc_elevation.csv`, `rider_post_peak_slopes.csv`, and `edition_elevation_summary.csv`).
* **`plots/`** — Output directory where `analysis.py` writes all generated PNG figures (`fig1_peak_age_by_gender.png`, `fig2_sensitivity_top20_and_cohort.png`, `fig3_career_decline_rider_level.png`, `fig4_rq3_edition_elevation_exploratory.png`).
* **`requirements.txt`** — Python dependency list for reproducing the virtual environment.

## Setup & Installation

Python 3.10+ is recommended. Clone the repository and create a virtual environment from the repository root directory:

### Windows (PowerShell in VS Code)
```powershell
git clone [https://github.com/MatthewTong2018/cse163project.git](https://github.com/MatthewTong2018/cse163project.git)
cd cse163project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux (Bash/Zsh)
```bash
git clone [https://github.com/MatthewTong2018/cse163project.git](https://github.com/MatthewTong2018/cse163project.git)
cd cse163project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to reproduce the results

Ensure your terminal is in the **root directory of the repository** (where `data_processing.py`, `analysis.py`, `test_project.py`, and `data/` reside) with your virtual environment activated:

1. **Run the Unit Test Suite:**
   ```bash
   python test_project.py
   ```
   Expected output: `All final project unit tests passed!`

2. **Run Data Processing (Optional — refreshes processed CSVs in `data/`):**
   ```bash
   python data_processing.py
   ```

3. **Run the Main Final Analysis & Generate All Visualizations:**
   ```bash
   python analysis.py
   ```
   This prints all RQ1, RQ2, and RQ3 statistical summaries, bootstrap 95% confidence intervals, and effect sizes to the console, and saves all four updated PNG figures into the `plots/` folder.

4. **Verify Code Quality (`flake8`):**
   ```bash
   flake8 data_processing.py analysis.py test_project.py
   ```
   Expected output: zero warnings or errors (exit code `0`).
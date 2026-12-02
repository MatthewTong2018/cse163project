"""
Matthew Tong & Thomas Astier
CSE 163 Final Project: The Aging Endurance Athlete
Module: data_processing.py

Loads, cleans, and integrates Tour de France (Men, 2016-2026) and Tour de
France Femmes (Women, 2022-2026) General Classification rankings, rider
biographical birth-year records, and edition-level elevation profiles.
Constructs rider-level longitudinal career slopes (RQ2) and edition-level
elevation summaries (RQ3) to support statistically valid modeling.
"""

import os
import re
import numpy as np
import pandas as pd


BRACKET_ORDER = [
    "U23 (19-22)",
    "Prime-Early (23-26)",
    "Prime-Late (27-30)",
    "Veteran (31+)",
]


def parse_time_to_seconds(time_str):
    """
    Converts an ASO-formatted duration string (e.g., "82h 05' 45''",
    "+ 00h 06' 26''", or "-") into floating-point seconds. Returns np.nan
    for missing values or non-finisher codes ("DNF", "OTL", "DNS", "DSQ").

    Parameters:
        time_str (str or float): Raw time or gap string from rankings table.

    Returns:
        float: Duration in seconds, or np.nan if missing/non-finisher.
    """
    if pd.isna(time_str):
        return np.nan
    cleaned = str(time_str).strip()
    if cleaned in ("-", "0", "+ 00h 00' 00''"):
        return 0.0
    if any(flag in cleaned.upper() for flag in ("DNF", "OTL", "DNS", "DSQ")):
        return np.nan

    matches = re.findall(r"\d+", cleaned)
    if len(matches) == 3:
        hrs, mins, secs = int(matches[0]), int(matches[1]), int(matches[2])
        return float(hrs * 3600 + mins * 60 + secs)
    if len(matches) == 2:
        mins, secs = int(matches[0]), int(matches[1])
        return float(mins * 60 + secs)
    return np.nan


def assign_age_bracket(age):
    """
    Assigns a cyclist's chronological age during a race edition to one of
    four competitive career-stage brackets.

    Parameters:
        age (float or int): Rider age in years during the race edition.

    Returns:
        str: Age bracket label or 'Unknown' if age is missing.
    """
    if pd.isna(age):
        return "Unknown"
    if age <= 22:
        return "U23 (19-22)"
    if age <= 26:
        return "Prime-Early (23-26)"
    if age <= 30:
        return "Prime-Late (27-30)"
    return "Veteran (31+)"


def load_raw_datasets(data_dir="data"):
    """
    Loads the three raw CSV tables from disk. If the raw files do not yet
    exist, runs scrape_data.main() to generate them.

    Parameters:
        data_dir (str): Directory containing the raw CSV files.

    Returns:
        tuple: (gc_df, riders_df, elev_df) as pandas DataFrames.
    """
    gc_path = os.path.join(data_dir, "raw_gc_rankings.csv")
    riders_path = os.path.join(data_dir, "rider_bio_ages.csv")
    elev_path = os.path.join(data_dir, "stage_elevation_profiles.csv")

    if not os.path.exists(gc_path):
        from scrape_data import main as run_scraper
        run_scraper()

    gc_df = pd.read_csv(gc_path)
    riders_df = pd.read_csv(riders_path)
    elev_df = pd.read_csv(elev_path)
    return gc_df, riders_df, elev_df


def clean_and_join_datasets(gc_df, riders_df, elev_df):
    """
    Cleans raw GC rankings, joins with rider biographical records (Join 1),
    and joins with edition elevation profiles (Join 2). Adds derived metrics
    including Gap_Minutes, Top20_Contender flag, and Rider_Appearances count
    to support team-role and survivorship sensitivity analyses.

    Parameters:
        gc_df (pd.DataFrame): Raw GC rankings table.
        riders_df (pd.DataFrame): Rider biographical lookup table.
        elev_df (pd.DataFrame): Edition-level elevation and weather table.

    Returns:
        tuple: (joined_riders, joined_elev)
    """
    gc_clean = gc_df.copy()
    gc_clean["Total_Seconds"] = gc_clean["Times_Raw"].apply(
        parse_time_to_seconds
    )
    gc_clean["Gap_Seconds"] = gc_clean["Gap_Raw"].apply(parse_time_to_seconds)
    gc_clean["Gap_Minutes"] = gc_clean["Gap_Seconds"] / 60.0
    gc_clean["GC_Rank"] = pd.to_numeric(
        gc_clean["GC_Rank_Raw"], errors="coerce"
    )
    gc_clean["Top20_Contender"] = gc_clean["GC_Rank"] <= 20

    # Join 1: GC Rankings + Rider Biographical Dataset
    joined_riders = pd.merge(
        gc_clean,
        riders_df,
        on=["Rider_Name", "Gender"],
        how="left",
    )
    joined_riders["Rider_Age"] = (
        joined_riders["Race_Year"] - joined_riders["Birth_Year"]
    )
    joined_riders["Age_Bracket"] = joined_riders["Rider_Age"].apply(
        assign_age_bracket
    )

    # Count total Tour finishes per rider for survivorship/composition checks
    fin_counts = (
        joined_riders.dropna(subset=["GC_Rank"])
        .groupby("Rider_Name")["Race_Year"]
        .nunique()
        .rename("Total_Finishes")
    )
    joined_riders = joined_riders.merge(
        fin_counts, on="Rider_Name", how="left"
    )
    joined_riders["Total_Finishes"] = (
        joined_riders["Total_Finishes"].fillna(0).astype(int)
    )
    joined_riders["Cohort_Group"] = np.where(
        joined_riders["Total_Finishes"] >= 3,
        "Multi-Tour Cohort (>=3 Finishes)",
        "Short-Tenure Cohort (1-2 Finishes)",
    )

    # Join 2: Rider-GC + Edition Elevation Profiles
    joined_elev = pd.merge(
        joined_riders,
        elev_df,
        on=["Race_Year", "Gender"],
        how="left",
    )
    med_elev = joined_elev.groupby("Gender")["Total_Elevation_m"].transform(
        "median"
    )
    joined_elev["Elevation_Tier"] = np.where(
        joined_elev["Total_Elevation_m"] >= med_elev,
        "High Elevation",
        "Moderate Elevation",
    )
    return joined_riders, joined_elev


def compute_career_transitions(joined_df):
    """
    Computes consecutive-edition GC rank and time-gap transitions for riders
    who completed multiple Tour editions (RQ2 transition table).

    Parameters:
        joined_df (pd.DataFrame): Cleaned and joined rider-GC DataFrame.

    Returns:
        pd.DataFrame: Longitudinal transitions with annual rank/gap changes.
    """
    finishers = joined_df.dropna(subset=["GC_Rank", "Gap_Seconds"]).copy()
    finishers = finishers.sort_values(["Rider_Name", "Race_Year"])

    finishers["Prev_Rank"] = finishers.groupby("Rider_Name")["GC_Rank"].shift(
        1
    )
    finishers["Prev_Year"] = finishers.groupby("Rider_Name")[
        "Race_Year"
    ].shift(1)
    finishers["Prev_Gap_Min"] = finishers.groupby("Rider_Name")[
        "Gap_Minutes"
    ].shift(1)

    multi = finishers.dropna(subset=["Prev_Rank", "Prev_Year"]).copy()
    multi["Years_Elapsed"] = multi["Race_Year"] - multi["Prev_Year"]
    multi = multi[multi["Years_Elapsed"] > 0].copy()

    multi["Annual_Rank_Change"] = (
        (multi["GC_Rank"] - multi["Prev_Rank"]) / multi["Years_Elapsed"]
    )
    multi["Annual_Gap_Change_Min"] = (
        (multi["Gap_Minutes"] - multi["Prev_Gap_Min"]) / multi["Years_Elapsed"]
    )
    return multi


def aggregate_rider_post_peak_slopes(transitions_df, min_age=27):
    """
    Collapses longitudinal transitions to one independent summary row per
    unique rider for transitions occurring at or after min_age. Eliminates
    repeated-measures pseudoreplication when testing RQ2 career decline.

    Parameters:
        transitions_df (pd.DataFrame): Output of compute_career_transitions().
        min_age (int): Age threshold defining post-peak transitions.

    Returns:
        pd.DataFrame: One row per unique rider with mean annual changes.
    """
    post_peak = transitions_df[transitions_df["Rider_Age"] >= min_age].copy()
    rider_slopes = (
        post_peak.groupby(["Rider_Name", "Gender"], as_index=False)
        .agg(
            Num_Transitions=("Race_Year", "count"),
            Mean_Age=("Rider_Age", "mean"),
            Mean_Annual_Rank_Change=("Annual_Rank_Change", "mean"),
            Mean_Annual_Gap_Change_Min=("Annual_Gap_Change_Min", "mean"),
        )
    )
    return rider_slopes


def build_edition_level_elevation_table(joined_elev_df):
    """
    Collapses rider-level records to the true independent unit of analysis
    for RQ3: one row per race edition (N = 16: 11 Men's, 5 Women's).
    Computes the within-edition Veteran (31+) minus Prime (23-30) median
    and mean GC time gap difference in minutes.

    Parameters:
        joined_elev_df (pd.DataFrame): Joined GC + Rider + Elevation table.

    Returns:
        pd.DataFrame: Edition-level summary table (16 rows).
    """
    finishers = joined_elev_df.dropna(
        subset=["Gap_Minutes", "Rider_Age"]
    ).copy()
    prime_brackets = ["Prime-Early (23-26)", "Prime-Late (27-30)"]

    rows = []
    grouped = finishers.groupby(
        [
            "Race_Year",
            "Gender",
            "Total_Elevation_m",
            "Total_Distance_km",
            "Mountain_Stages",
            "Avg_Temp_C",
            "Elevation_Tier",
        ]
    )
    for keys, grp in grouped:
        year, gender, elev, dist, mtn, temp, tier = keys
        vet = grp[grp["Age_Bracket"] == "Veteran (31+)"]["Gap_Minutes"]
        prime = grp[grp["Age_Bracket"].isin(prime_brackets)]["Gap_Minutes"]
        if len(vet) > 0 and len(prime) > 0:
            rows.append({
                "Race_Year": year,
                "Gender": gender,
                "Total_Elevation_m": elev,
                "Total_Distance_km": dist,
                "Mountain_Stages": mtn,
                "Avg_Temp_C": temp,
                "Elevation_Tier": tier,
                "N_Veteran": int(len(vet)),
                "N_Prime": int(len(prime)),
                "Vet_Median_Gap_Min": float(vet.median()),
                "Prime_Median_Gap_Min": float(prime.median()),
                "Delta_Median_Min": float(vet.median() - prime.median()),
                "Vet_Mean_Gap_Min": float(vet.mean()),
                "Prime_Mean_Gap_Min": float(prime.mean()),
                "Delta_Mean_Min": float(vet.mean() - prime.mean()),
            })
    return pd.DataFrame(rows).sort_values(["Gender", "Race_Year"])


def main():
    """
    Runs the full data processing pipeline and writes cleaned/aggregated
    tables to the data/ directory.
    """
    gc_df, riders_df, elev_df = load_raw_datasets("data")
    joined_riders, joined_elev = clean_and_join_datasets(
        gc_df, riders_df, elev_df
    )
    transitions = compute_career_transitions(joined_riders)
    rider_slopes = aggregate_rider_post_peak_slopes(transitions, min_age=27)
    edition_summary = build_edition_level_elevation_table(joined_elev)

    os.makedirs("data", exist_ok=True)
    joined_riders.to_csv("data/joined_gc_riders.csv", index=False)
    joined_elev.to_csv("data/joined_gc_elevation.csv", index=False)
    rider_slopes.to_csv("data/rider_post_peak_slopes.csv", index=False)
    edition_summary.to_csv("data/edition_elevation_summary.csv", index=False)

    print("Data processing complete:")
    print(f"  - data/joined_gc_riders.csv: {joined_riders.shape}")
    print(f"  - data/joined_gc_elevation.csv: {joined_elev.shape}")
    print(f"  - data/rider_post_peak_slopes.csv: {rider_slopes.shape}")
    print(f"  - data/edition_elevation_summary.csv: {edition_summary.shape}")


if __name__ == "__main__":
    main()

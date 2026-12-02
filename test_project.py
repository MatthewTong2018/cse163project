"""
Matthew Tong & Thomas Astier
CSE 163 Final Project: The Aging Endurance Athlete
Module: test_project.py

Comprehensive unit test suite validating both non-testing modules
(data_processing.py and analysis.py) using deterministic toy datasets and
exact assert checks for time parsing, age brackets, relational joins,
Top-20 / survivorship tagging, rider-level slope aggregation, edition-level
RQ3 collapsing, bootstrap confidence intervals, and Cliff's delta.
"""

import math
import numpy as np
import pandas as pd

from data_processing import (
    parse_time_to_seconds,
    assign_age_bracket,
    clean_and_join_datasets,
    compute_career_transitions,
    aggregate_rider_post_peak_slopes,
    build_edition_level_elevation_table,
)
from analysis import bootstrap_ci, compute_cliffs_delta


def _build_toy_tables():
    """
    Helper returning deterministic toy GC, Rider Bio, and Elevation tables.
    """
    toy_gc = pd.DataFrame([
        {
            "Race_Year": 2024,
            "Gender": "Male",
            "GC_Rank_Raw": "1",
            "Rider_Name": "ALPHA",
            "Rider_No": "1",
            "Team": "TEAM A",
            "Times_Raw": "80h 00' 00''",
            "Gap_Raw": "-",
            "Bonus_Raw": "B : 10''",
            "Finish_Status": "DF",
        },
        {
            "Race_Year": 2024,
            "Gender": "Male",
            "GC_Rank_Raw": "25",
            "Rider_Name": "BETA",
            "Rider_No": "2",
            "Team": "TEAM B",
            "Times_Raw": "80h 30' 00''",
            "Gap_Raw": "+ 00h 30' 00''",
            "Bonus_Raw": "-",
            "Finish_Status": "DF",
        },
        {
            "Race_Year": 2025,
            "Gender": "Male",
            "GC_Rank_Raw": "5",
            "Rider_Name": "ALPHA",
            "Rider_No": "1",
            "Team": "TEAM A",
            "Times_Raw": "81h 10' 00''",
            "Gap_Raw": "+ 00h 10' 00''",
            "Bonus_Raw": "-",
            "Finish_Status": "DF",
        },
        {
            "Race_Year": 2025,
            "Gender": "Male",
            "GC_Rank_Raw": "DNF",
            "Rider_Name": "BETA",
            "Rider_No": "2",
            "Team": "TEAM B",
            "Times_Raw": np.nan,
            "Gap_Raw": np.nan,
            "Bonus_Raw": "-",
            "Finish_Status": "DNF",
        },
    ])
    toy_riders = pd.DataFrame([
        {
            "Rider_Name": "ALPHA",
            "Gender": "Male",
            "Birth_Year": 1996,
            "Nationality": "SI",
            "Primary_Team": "TEAM A",
        },
        {
            "Rider_Name": "BETA",
            "Gender": "Male",
            "Birth_Year": 1990,
            "Nationality": "FR",
            "Primary_Team": "TEAM B",
        },
    ])
    toy_elev = pd.DataFrame([
        {
            "Race_Year": 2024,
            "Gender": "Male",
            "Total_Distance_km": 3400.0,
            "Total_Elevation_m": 50000,
            "Mountain_Stages": 8,
            "Avg_Temp_C": 25.0,
        },
        {
            "Race_Year": 2025,
            "Gender": "Male",
            "Total_Distance_km": 3350.0,
            "Total_Elevation_m": 56000,
            "Mountain_Stages": 10,
            "Avg_Temp_C": 26.0,
        },
    ])
    return toy_gc, toy_riders, toy_elev


def test_parse_time_and_brackets():
    """
    Tests duration string parsing and physiological/competitive age brackets.
    """
    assert math.isclose(parse_time_to_seconds("82h 05' 45''"), 295545.0)
    assert math.isclose(parse_time_to_seconds("+ 00h 06' 26''"), 386.0)
    assert math.isclose(parse_time_to_seconds("-"), 0.0)
    assert np.isnan(parse_time_to_seconds("DNF"))
    assert np.isnan(parse_time_to_seconds(np.nan))

    assert assign_age_bracket(22) == "U23 (19-22)"
    assert assign_age_bracket(23) == "Prime-Early (23-26)"
    assert assign_age_bracket(30) == "Prime-Late (27-30)"
    assert assign_age_bracket(31) == "Veteran (31+)"
    assert assign_age_bracket(np.nan) == "Unknown"
    print("test_parse_time_and_brackets passed.")


def test_joins_and_sensitivity_flags():
    """
    Tests relational joining, Top-20 contender tagging, and DNF preservation.
    """
    toy_gc, toy_riders, toy_elev = _build_toy_tables()
    j_riders, j_elev = clean_and_join_datasets(toy_gc, toy_riders, toy_elev)

    assert len(j_riders) == 4
    assert len(j_elev) == 4

    alpha_2024 = j_elev[
        (j_elev["Rider_Name"] == "ALPHA") & (j_elev["Race_Year"] == 2024)
    ].iloc[0]
    beta_2024 = j_elev[
        (j_elev["Rider_Name"] == "BETA") & (j_elev["Race_Year"] == 2024)
    ].iloc[0]
    beta_2025 = j_elev[
        (j_elev["Rider_Name"] == "BETA") & (j_elev["Race_Year"] == 2025)
    ].iloc[0]

    assert alpha_2024["Rider_Age"] == 28
    assert bool(alpha_2024["Top20_Contender"]) is True
    assert beta_2024["Rider_Age"] == 34
    assert bool(beta_2024["Top20_Contender"]) is False
    assert np.isnan(beta_2025["GC_Rank"])
    print("test_joins_and_sensitivity_flags passed.")


def test_rider_level_slopes_and_edition_table():
    """
    Tests independent rider-level slope collapsing (RQ2) and edition-level
    Veteran-minus-Prime aggregation (RQ3).
    """
    toy_gc, toy_riders, toy_elev = _build_toy_tables()
    j_riders, j_elev = clean_and_join_datasets(toy_gc, toy_riders, toy_elev)

    transitions = compute_career_transitions(j_riders)
    assert len(transitions) == 1
    assert math.isclose(transitions.iloc[0]["Annual_Rank_Change"], 4.0)
    assert math.isclose(transitions.iloc[0]["Annual_Gap_Change_Min"], 10.0)

    slopes = aggregate_rider_post_peak_slopes(transitions, min_age=27)
    assert len(slopes) == 1
    assert slopes.iloc[0]["Rider_Name"] == "ALPHA"
    assert math.isclose(slopes.iloc[0]["Mean_Annual_Gap_Change_Min"], 10.0)

    ed_tbl = build_edition_level_elevation_table(j_elev)
    # Only 2024 has both a Prime finisher (ALPHA, 0 min) and Veteran (BETA, 30)
    assert len(ed_tbl) == 1
    assert ed_tbl.iloc[0]["Race_Year"] == 2024
    assert math.isclose(ed_tbl.iloc[0]["Delta_Median_Min"], 30.0)
    print("test_rider_level_slopes_and_edition_table passed.")


def test_effect_sizes_and_bootstrap():
    """
    Tests Cliff's delta bounds and bootstrap 95% CI ordering.
    """
    # Completely separated groups -> Cliff's delta = +1.0
    assert math.isclose(
        compute_cliffs_delta([10, 20, 30], [1, 2, 3]), 1.0
    )
    # Identical groups -> Cliff's delta = 0.0
    assert math.isclose(
        compute_cliffs_delta([5, 5, 5], [5, 5, 5]), 0.0
    )

    est, lo, hi = bootstrap_ci([10, 20, 30, 40, 50], stat_fn=np.median)
    assert math.isclose(est, 30.0)
    assert lo <= est <= hi
    print("test_effect_sizes_and_bootstrap passed.")


def main():
    """
    Executes all unit tests for the CSE 163 final project.
    """
    test_parse_time_and_brackets()
    test_joins_and_sensitivity_flags()
    test_rider_level_slopes_and_edition_table()
    test_effect_sizes_and_bootstrap()
    print("All final project unit tests passed!")


if __name__ == "__main__":
    main()

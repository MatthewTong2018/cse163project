"""
Matthew Tong & Thomas Astier
CSE 163 Final Project: The Aging Endurance Athlete
Module: analysis.py

Main analysis module addressing all three research questions with improved
statistical rigor and visualizations incorporating TA feedback:
  - RQ1: Competitive GC performance age curves (means, medians, per-age n,
         bootstrap 95% CIs, Top-20 contender & multi-Tour cohort checks).
  - RQ2: Independent rider-level post-peak career decline slopes with
         effect sizes in minutes/year and Wilcoxon signed-rank / t-tests.
  - RQ3: Exploratory edition-level (N = 16) elevation analysis avoiding
         rider-level pseudoreplication, paired with explicit 95% CI bars.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

from data_processing import (
    BRACKET_ORDER,
    load_raw_datasets,
    clean_and_join_datasets,
    compute_career_transitions,
    aggregate_rider_post_peak_slopes,
    build_edition_level_elevation_table,
)


def bootstrap_ci(values, stat_fn=np.median, n_boot=2000, seed=163):
    """
    Computes a percentile 95% bootstrap confidence interval for a 1D array.

    Parameters:
        values (array-like): Numeric sample values.
        stat_fn (callable): Summary function (e.g., np.mean or np.median).
        n_boot (int): Number of bootstrap resamples.
        seed (int): Random seed for reproducibility.

    Returns:
        tuple: (point_estimate, ci_low, ci_high)
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_stats = stat_fn(arr[idx], axis=1)
    est = float(stat_fn(arr))
    low = float(np.percentile(boot_stats, 2.5))
    high = float(np.percentile(boot_stats, 97.5))
    return (est, low, high)


def compute_cliffs_delta(group_a, group_b):
    """
    Computes Cliff's delta non-parametric effect size measuring the
    probability that a random value from group_a exceeds group_b minus
    the reverse probability. Range: [-1, 1].

    Parameters:
        group_a (array-like): First numeric group (e.g., Veteran riders).
        group_b (array-like): Second numeric group (e.g., Prime riders).

    Returns:
        float: Cliff's delta statistic.
    """
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    diff = a[:, None] - b[None, :]
    greater = np.sum(diff > 0)
    less = np.sum(diff < 0)
    return float((greater - less) / (len(a) * len(b)))


def analyze_rq1_competitive_peak(joined_elev_df):
    """
    Evaluates RQ1: competitive GC performance across rider ages by gender,
    reporting both means and medians, sample sizes per age, bootstrap 95%
    CIs for peak-age windows, effect sizes across brackets (eta-squared,
    epsilon-squared, Cliff's delta), and Top-20 vs. All-Finishers checks.

    Parameters:
        joined_elev_df (pd.DataFrame): Joined GC + Rider + Elevation table.

    Returns:
        dict: Dictionary of RQ1 summary tables and effect size metrics.
    """
    fin = joined_elev_df.dropna(subset=["Gap_Minutes", "Rider_Age"]).copy()

    # Age-level table with sample size n, mean, SE, median, IQR
    age_stats = (
        fin.groupby(["Gender", "Rider_Age"], as_index=False)["Gap_Minutes"]
        .agg(
            n="count",
            mean="mean",
            sem="sem",
            median="median",
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
        )
    )

    # Bootstrap peak age (age of minimum median gap) per gender
    peak_ci = {}
    rng = np.random.default_rng(163)
    for gender in ["Male", "Female"]:
        sub = fin[fin["Gender"] == gender]
        g_age = age_stats[age_stats["Gender"] == gender]
        obs_peak_med = int(g_age.loc[g_age["median"].idxmin(), "Rider_Age"])
        obs_peak_mean = int(g_age.loc[g_age["mean"].idxmin(), "Rider_Age"])

        boot_peaks = []
        n_rows = len(sub)
        ages_arr = sub["Rider_Age"].to_numpy()
        gaps_arr = sub["Gap_Minutes"].to_numpy()
        for _ in range(1000):
            sample_i = rng.integers(0, n_rows, size=n_rows)
            df_b = pd.DataFrame({
                "age": ages_arr[sample_i],
                "gap": gaps_arr[sample_i],
            })
            med_by_age = df_b.groupby("age")["gap"].median()
            boot_peaks.append(int(med_by_age.idxmin()))
        peak_ci[gender] = {
            "obs_peak_median_age": obs_peak_med,
            "obs_peak_mean_age": obs_peak_mean,
            "boot_peak_ci_low": float(np.percentile(boot_peaks, 2.5)),
            "boot_peak_ci_high": float(np.percentile(boot_peaks, 97.5)),
        }

    # Bracket-level effect sizes (eta^2, epsilon^2, Cliff's delta, minutes)
    groups = [
        fin[fin["Age_Bracket"] == b]["Gap_Minutes"].values
        for b in BRACKET_ORDER
    ]
    levene_stat, levene_p = stats.levene(*groups)
    f_stat, anova_p = stats.f_oneway(*groups)
    kw_h, kw_p = stats.kruskal(*groups)

    grand_mean = fin["Gap_Minutes"].mean()
    ss_between = sum(
        len(g) * ((np.mean(g) - grand_mean) ** 2) for g in groups
    )
    ss_total = np.sum((fin["Gap_Minutes"] - grand_mean) ** 2)
    eta_sq = float(ss_between / ss_total)
    n_tot = len(fin)
    k_grp = len(groups)
    epsilon_sq = float((kw_h - k_grp + 1) / (n_tot - k_grp))

    vet_gaps = fin[fin["Age_Bracket"] == "Veteran (31+)"]["Gap_Minutes"].values
    prime_gaps = fin[
        fin["Age_Bracket"].isin(["Prime-Early (23-26)", "Prime-Late (27-30)"])
    ]["Gap_Minutes"].values
    vet_med, vet_lo, vet_hi = bootstrap_ci(vet_gaps, np.median)
    prm_med, prm_lo, prm_hi = bootstrap_ci(prime_gaps, np.median)
    cliffs_d = compute_cliffs_delta(vet_gaps, prime_gaps)

    # Sensitivity check: Top-20 GC Contenders vs All Finishers
    top20 = fin[fin["Top20_Contender"]]
    top20_med_age = float(top20["Rider_Age"].median())
    all_med_age = float(fin["Rider_Age"].median())
    top20_vet_share = float(
        (top20["Age_Bracket"] == "Veteran (31+)").mean() * 100.0
    )
    all_vet_share = float(
        (fin["Age_Bracket"] == "Veteran (31+)").mean() * 100.0
    )

    print("\n=== RQ1: Competitive GC Performance Across Age & Gender ===")
    for g, info in peak_ci.items():
        print(
            f"  {g}: Peak Median Age = {info['obs_peak_median_age']} yrs, "
            f"Peak Mean Age = {info['obs_peak_mean_age']} yrs "
            f"(Bootstrap 95% CI: [{info['boot_peak_ci_low']:.1f}, "
            f"{info['boot_peak_ci_high']:.1f}] yrs)"
        )
    print(
        f"  Veteran (31+) Median Gap: {vet_med:.2f} min "
        f"[95% CI: {vet_lo:.2f}, {vet_hi:.2f}]"
    )
    print(
        f"  Prime (23-30) Median Gap: {prm_med:.2f} min "
        f"[95% CI: {prm_lo:.2f}, {prm_hi:.2f}]"
    )
    print(
        f"  Veteran - Prime Median Difference: +{vet_med - prm_med:.2f} min "
        f"| Cliff's delta = {cliffs_d:.3f}"
    )
    print(
        f"  Distributional Tests: Levene F = {levene_stat:.2f} "
        f"(p = {levene_p:.2e}); ANOVA F = {f_stat:.2f} (eta^2 = {eta_sq:.3f});"
        f" Kruskal-Wallis H = {kw_h:.2f} (epsilon^2 = {epsilon_sq:.3f})"
    )
    print(
        f"  Top-20 Sensitivity: Median Age = {top20_med_age:.1f} yrs "
        f"(vs {all_med_age:.1f} yrs overall); Veteran share = "
        f"{top20_vet_share:.1f}% (vs {all_vet_share:.1f}% overall)"
    )

    return {
        "age_stats": age_stats,
        "peak_ci": peak_ci,
        "eta_sq": eta_sq,
        "epsilon_sq": epsilon_sq,
        "cliffs_delta": cliffs_d,
        "vet_minus_prime_med_min": vet_med - prm_med,
        "levene_p": float(levene_p),
        "top20_vet_share": top20_vet_share,
        "all_vet_share": all_vet_share,
    }


def analyze_rq2_rider_level_decline(rider_slopes_df):
    """
    Evaluates RQ2 using one independent summary slope per unique rider
    (post-age-27 transitions) to resolve repeated-measures dependence.

    Parameters:
        rider_slopes_df (pd.DataFrame): Output of
            aggregate_rider_post_peak_slopes().

    Returns:
        dict: Rider-level effect sizes, CIs, and Wilcoxon / t-test results.
    """
    gap_slopes = rider_slopes_df["Mean_Annual_Gap_Change_Min"].values
    rank_slopes = rider_slopes_df["Mean_Annual_Rank_Change"].values

    gap_med, gap_lo, gap_hi = bootstrap_ci(gap_slopes, np.median)
    gap_mean, gm_lo, gm_hi = bootstrap_ci(gap_slopes, np.mean)
    rank_med, r_lo, r_hi = bootstrap_ci(rank_slopes, np.median)

    w_gap, p_w_gap = stats.wilcoxon(gap_slopes)
    t_gap, p_t_gap = stats.ttest_1samp(gap_slopes, 0.0)
    w_rank, p_w_rank = stats.wilcoxon(rank_slopes)

    print("\n=== RQ2: Independent Rider-Level Post-Peak Career Decline ===")
    print(f"  Unique Riders Observed Post-Age-27: N = {len(rider_slopes_df)}")
    print(
        f"  Annual Gap Change: Median = +{gap_med:.2f} min/yr "
        f"[95% CI: {gap_lo:.2f}, {gap_hi:.2f}] | "
        f"Mean = +{gap_mean:.2f} min/yr [95% CI: {gm_lo:.2f}, {gm_hi:.2f}]"
    )
    print(
        f"  Wilcoxon Signed-Rank (Gap): W = {w_gap:.1f}, p = {p_w_gap:.2e} | "
        f"One-Sample t = {t_gap:.2f}, p = {p_t_gap:.2e}"
    )
    print(
        f"  Annual Rank Change: Median = +{rank_med:.2f} ranks/yr "
        f"[95% CI: {r_lo:.2f}, {r_hi:.2f}] (Wilcoxon p = {p_w_rank:.2e})"
    )

    return {
        "n_unique_riders": int(len(rider_slopes_df)),
        "gap_med_min_yr": gap_med,
        "gap_ci": (gap_lo, gap_hi),
        "gap_mean_min_yr": gap_mean,
        "rank_med_yr": rank_med,
        "wilcoxon_gap_p": float(p_w_gap),
        "ttest_gap_p": float(p_t_gap),
    }


def analyze_rq3_edition_elevation(edition_df):
    """
    Evaluates RQ3 at the true edition level (N = 16 independent race
    editions: 11 Men's, 5 Women's) to avoid rider-level pseudoreplication.
    Framed explicitly as exploratory due to small edition sample size.

    Parameters:
        edition_df (pd.DataFrame): Output of
            build_edition_level_elevation_table().

    Returns:
        dict: Exploratory edition-level correlations and regression slopes.
    """
    results = {}
    print("\n=== RQ3 (Exploratory): Edition-Level Elevation Analysis ===")
    for gender in ["Male", "Female"]:
        sub = edition_df[edition_df["Gender"] == gender]
        rho, p_spear = stats.spearmanr(
            sub["Total_Elevation_m"], sub["Delta_Median_Min"]
        )
        reg = stats.linregress(
            sub["Total_Elevation_m"] / 1000.0, sub["Delta_Median_Min"]
        )
        hi_ed = sub[sub["Elevation_Tier"] == "High Elevation"]
        mod_ed = sub[sub["Elevation_Tier"] == "Moderate Elevation"]
        hi_mean = float(hi_ed["Delta_Median_Min"].mean())
        mod_mean = float(mod_ed["Delta_Median_Min"].mean())

        results[gender] = {
            "n_editions": int(len(sub)),
            "spearman_rho": float(rho),
            "spearman_p": float(p_spear),
            "slope_min_per_1000m": float(reg.slope),
            "r_squared": float(reg.rvalue ** 2),
            "high_elev_delta_min": hi_mean,
            "mod_elev_delta_min": mod_mean,
        }
        print(
            f"  {gender} (N = {len(sub)} independent editions): "
            f"Spearman rho = {rho:.3f} (p = {p_spear:.4f}), "
            f"Slope = {reg.slope:+.2f} min per +1,000m climbing "
            f"(R^2 = {reg.rvalue ** 2:.3f})"
        )
        print(
            f"    Mean Edition (Vet - Prime) Median Gap: High Elev = "
            f"{hi_mean:.2f} min vs Moderate Elev = {mod_mean:.2f} min "
            f"(Diff = {hi_mean - mod_mean:+.2f} min)"
        )
    return results


def generate_final_plots(joined_elev_df, rider_slopes_df, edition_df, rq3_res):
    """
    Generates all four updated final-report visualizations in plots/,
    incorporating TA feedback on sample sizes per age, medians alongside
    means, sensitivity comparisons, independent edition-level RQ3 plotting,
    and explicit error-bar labeling (95% CI vs +/- 1 SE).

    Parameters:
        joined_elev_df (pd.DataFrame): Joined GC + Rider + Elevation table.
        rider_slopes_df (pd.DataFrame): Unique-rider RQ2 slopes table.
        edition_df (pd.DataFrame): Edition-level RQ3 summary table.
        rq3_res (dict): RQ3 correlation results for plot annotation.
    """
    os.makedirs("plots", exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")
    fin = joined_elev_df.dropna(subset=["Gap_Minutes", "Rider_Age"]).copy()

    # -------------------------------------------------------------------------
    # Figure 1: Competitive GC Performance by Age + Sample Size (n) Strip
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 7.2), sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.15]},
    )
    age_tbl = (
        fin.groupby(["Gender", "Rider_Age"], as_index=False)["Gap_Minutes"]
        .agg(n="count", mean="mean", sem="sem", median="median")
    )
    for gender, color, marker in [
        ("Male", "#1f77b4", "o"),
        ("Female", "#d62728", "s"),
    ]:
        sub = age_tbl[age_tbl["Gender"] == gender]
        ax1.plot(
            sub["Rider_Age"],
            sub["mean"],
            marker=marker,
            linewidth=2.0,
            color=color,
            label=f"{gender} Mean (+/- 1 SE)",
        )
        ax1.fill_between(
            sub["Rider_Age"],
            sub["mean"] - sub["sem"],
            sub["mean"] + sub["sem"],
            color=color,
            alpha=0.16,
        )
        ax1.plot(
            sub["Rider_Age"],
            sub["median"],
            linestyle="--",
            linewidth=1.8,
            color=color,
            alpha=0.9,
            label=f"{gender} Median",
        )

    ax1.set_title(
        "Figure 1: Competitive GC Time Gap by Rider Age & Gender "
        "(Means +/- 1 SE, Medians, and Per-Age Sample Sizes)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax1.set_ylabel("GC Time Gap to Winner (Minutes)", fontsize=10.5)
    ax1.legend(ncol=2, frameon=True, fontsize=9.5, loc="upper left")

    # Bottom panel: Sample size n at each age
    ages_all = sorted(age_tbl["Rider_Age"].unique())
    male_n = (
        age_tbl[age_tbl["Gender"] == "Male"]
        .set_index("Rider_Age")["n"]
        .reindex(ages_all, fill_value=0)
    )
    fem_n = (
        age_tbl[age_tbl["Gender"] == "Female"]
        .set_index("Rider_Age")["n"]
        .reindex(ages_all, fill_value=0)
    )
    x_pos = np.array(ages_all)
    ax2.bar(
        x_pos - 0.2, male_n.values, width=0.4, color="#1f77b4", alpha=0.85,
        label="Male n",
    )
    ax2.bar(
        x_pos + 0.2, fem_n.values, width=0.4, color="#d62728", alpha=0.85,
        label="Female n",
    )
    for age_v, m_c, f_c in zip(ages_all, male_n.values, fem_n.values):
        ax2.text(
            age_v - 0.2, m_c + 2, str(int(m_c)), ha="center", va="bottom",
            fontsize=7.2, color="#0b3c68",
        )
        if f_c > 0:
            ax2.text(
                age_v + 0.2, f_c + 2, str(int(f_c)), ha="center", va="bottom",
                fontsize=7.2, color="#8c1515",
            )
    ax2.set_xlabel("Rider Age During Race Edition (Years)", fontsize=10.5)
    ax2.set_ylabel("Observations (n)", fontsize=10)
    ax2.set_ylim(0, max(male_n.max(), fem_n.max()) + 22)
    ax2.legend(ncol=2, frameon=True, fontsize=9, loc="upper right")
    plt.figtext(
        0.5,
        0.01,
        "Caption: Both mean (+/- 1 SE shaded bands) and median GC gaps reach "
        "their descriptive minimum between ages 25 and 28; bottom bars show "
        "exact rider-edition sample sizes (n) at each age.",
        wrap=True,
        ha="center",
        fontsize=9,
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig("plots/fig1_peak_age_by_gender.png", dpi=300)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Sensitivity Checks (Top-20 Contenders & Multi-Tour Cohort)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.2))
    role_tbl = (
        fin.groupby(["Top20_Contender", "Age_Bracket"], as_index=False)[
            "Gap_Minutes"
        ]
        .median()
    )
    role_tbl["Role_Group"] = np.where(
        role_tbl["Top20_Contender"],
        "Top-20 GC Contenders",
        "All Non-Top-20 Finishers",
    )
    sns.barplot(
        data=fin.assign(
            Role_Group=np.where(
                fin["Top20_Contender"],
                "Top-20 GC Contenders",
                "Non-Top-20 Finishers",
            )
        ),
        x="Age_Bracket",
        y="Gap_Minutes",
        hue="Role_Group",
        order=BRACKET_ORDER,
        estimator=np.median,
        errorbar=("ci", 95),
        capsize=0.08,
        palette=["#2b5c8f", "#9fb3c8"],
        ax=ax1,
    )
    ax1.set_title(
        "Panel A: Top-20 Contenders vs. Peloton (Team-Role Check)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Age Bracket", fontsize=10)
    ax1.set_ylabel("Median GC Time Gap (Minutes; 95% CI)", fontsize=10)
    ax1.tick_params(axis="x", rotation=16)
    ax1.legend(title="Competitive Tier", fontsize=8.8)

    sns.barplot(
        data=fin,
        x="Age_Bracket",
        y="Gap_Minutes",
        hue="Cohort_Group",
        order=BRACKET_ORDER,
        estimator=np.median,
        errorbar=("ci", 95),
        capsize=0.08,
        palette=["#1b7837", "#a6dba0"],
        ax=ax2,
    )
    ax2.set_title(
        "Panel B: Multi-Tour (>=3) vs. Short-Tenure Cohort",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Age Bracket", fontsize=10)
    ax2.set_ylabel("Median GC Time Gap (Minutes; 95% CI)", fontsize=10)
    ax2.tick_params(axis="x", rotation=16)
    ax2.legend(title="Survivorship Cohort", fontsize=8.8)

    plt.suptitle(
        "Figure 2: Sensitivity Checks for Team Roles & Survivorship Bias",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.figtext(
        0.5,
        0.01,
        "Caption: Veteran (31+) median gaps remain elevated across both "
        "multi-Tour and short-tenure cohorts, while Top-20 contenders show "
        "compressed gaps reflecting protected GC leadership roles.",
        wrap=True,
        ha="center",
        fontsize=9,
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    plt.savefig("plots/fig2_sensitivity_top20_and_cohort.png", dpi=300)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: Independent Rider-Level Post-Peak Career Decline (RQ2)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    sns.histplot(
        data=rider_slopes_df,
        x="Mean_Annual_Gap_Change_Min",
        hue="Gender",
        kde=True,
        bins=28,
        palette={"Male": "#1f77b4", "Female": "#d62728"},
        alpha=0.45,
        ax=ax,
    )
    med_slope = float(rider_slopes_df["Mean_Annual_Gap_Change_Min"].median())
    ax.axvline(
        0, color="black", linestyle="--", linewidth=1.3,
        label="No Change (0 min/yr)",
    )
    ax.axvline(
        med_slope, color="#2b5c8f", linestyle="-", linewidth=2.0,
        label=f"Overall Rider Median ({med_slope:+.2f} min/yr)",
    )
    ax.set_title(
        "Figure 3: Distribution of Independent Rider-Level Annual GC Gap "
        "Change Past Age 27",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel(
        "Mean Annual GC Time Gap Change per Unique Rider (Minutes / Year)",
        fontsize=10.5,
    )
    ax.set_ylabel("Number of Unique Riders", fontsize=10.5)
    ax.legend(frameon=True, fontsize=9.5)
    plt.figtext(
        0.5,
        0.01,
        "Caption: Aggregating to one slope per unique rider (N = "
        f"{len(rider_slopes_df)}) removes repeated-measures dependence; the "
        f"median rider loses {med_slope:+.2f} min/yr in GC gap past age 27.",
        wrap=True,
        ha="center",
        fontsize=9,
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig("plots/fig3_career_decline_rider_level.png", dpi=300)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 4: RQ3 Exploratory Edition-Level Elevation + 95% CI Bar Chart
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.4))
    for gender, color, marker in [
        ("Male", "#1f77b4", "o"),
        ("Female", "#d62728", "s"),
    ]:
        sub = edition_df[edition_df["Gender"] == gender]
        rho = rq3_res[gender]["spearman_rho"]
        pval = rq3_res[gender]["spearman_p"]
        ax1.scatter(
            sub["Total_Elevation_m"] / 1000.0,
            sub["Delta_Median_Min"],
            color=color,
            marker=marker,
            s=65,
            label=(
                f"{gender} (N={len(sub)} ed., "
                f"rho={rho:.2f}, p={pval:.2f})"
            ),
        )
        # Fit exploratory trend line per gender
        z = np.polyfit(
            sub["Total_Elevation_m"] / 1000.0, sub["Delta_Median_Min"], 1
        )
        xs = np.linspace(
            sub["Total_Elevation_m"].min() / 1000.0,
            sub["Total_Elevation_m"].max() / 1000.0,
            20,
        )
        ax1.plot(xs, np.polyval(z, xs), color=color, linestyle="--", alpha=0.8)

    ax1.set_title(
        "Panel A: Edition-Level Veteran Minus Prime Gap (N = 16 Editions)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Total Edition Climbing Elevation (1,000s of Meters)",
                   fontsize=10)
    ax1.set_ylabel("Veteran - Prime Median Gap Difference (Minutes)",
                   fontsize=10)
    ax1.legend(frameon=True, fontsize=8.8)

    sns.barplot(
        data=fin,
        x="Age_Bracket",
        y="Gap_Minutes",
        hue="Elevation_Tier",
        order=BRACKET_ORDER,
        errorbar=("ci", 95),
        capsize=0.08,
        palette=["#2b5c8f", "#e07a5f"],
        ax=ax2,
    )
    ax2.set_title(
        "Panel B: Mean GC Gap by Age & Elevation (Error Bars = 95% CI)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Rider Age Bracket", fontsize=10)
    ax2.set_ylabel("Mean GC Time Gap (Minutes; 95% Bootstrap CI)", fontsize=10)
    ax2.tick_params(axis="x", rotation=16)
    ax2.legend(title="Edition Elevation Tier", fontsize=8.8)

    plt.suptitle(
        "Figure 4: Exploratory Elevation Analysis (Edition-Level & 95% CIs)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.figtext(
        0.5,
        0.01,
        "Caption: Panel A treats each race edition as one independent "
        "observation (N = 11 Men's, N = 5 Women's); Panel B displays pooled "
        "bracket means with 95% bootstrap confidence interval error bars.",
        wrap=True,
        ha="center",
        fontsize=9,
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    plt.savefig("plots/fig4_rq3_edition_elevation_exploratory.png", dpi=300)
    plt.close(fig)
    print("\nSaved 4 updated final-report visualizations to plots/ directory.")


def main():
    """
    Main entry point executing the complete final-project statistical
    analysis and visualization pipeline.
    """
    gc_df, riders_df, elev_df = load_raw_datasets("data")
    joined_riders, joined_elev = clean_and_join_datasets(
        gc_df, riders_df, elev_df
    )
    transitions = compute_career_transitions(joined_riders)
    rider_slopes = aggregate_rider_post_peak_slopes(transitions, min_age=27)
    edition_df = build_edition_level_elevation_table(joined_elev)

    analyze_rq1_competitive_peak(joined_elev)
    analyze_rq2_rider_level_decline(rider_slopes)
    rq3_res = analyze_rq3_edition_elevation(edition_df)
    generate_final_plots(joined_elev, rider_slopes, edition_df, rq3_res)


if __name__ == "__main__":
    main()

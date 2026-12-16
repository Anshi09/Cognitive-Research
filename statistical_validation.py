import pandas as pd
import numpy as np

from scipy.stats import shapiro
from scipy.stats import spearmanr
from scipy.stats import levene

import pingouin as pg
from sklearn.cluster import KMeans


def run_all_tests(file_path):
    """
    Run all statistical tests required for thesis validation.
    """

    print("=" * 80)
    print("STATISTICAL VALIDATION OF CMI-P FRAMEWORK")
    print("=" * 80)

    # Load dataset
    if file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    required_cols = [
        "CUI",
        "CDI",
        "CCI",
        "PSI",
        "EI",
        "LTMI",
        "TI",
        "NTI",
        "CMI_P"
    ]

    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        print("Missing columns:", missing)
        return

    print(f"\nParticipants: {len(df)}")

    # ==================================================
    # TEST 1 : SHAPIRO WILK
    # ==================================================

    print("\n")
    print("=" * 80)
    print("1. SHAPIRO-WILK NORMALITY TEST")
    print("=" * 80)

    for col in ["TI", "NTI", "CMI_P"]:

        stat, p = shapiro(df[col])

        print(
            f"{col}: "
            f"W={stat:.4f}, "
            f"p={p:.4f}"
        )

        if p > 0.05:
            print("  -> Normal Distribution")
        else:
            print("  -> Non-Normal Distribution")

    # ==================================================
    # TEST 2 : TI VS NTI CORRELATION
    # ==================================================

    print("\n")
    print("=" * 80)
    print("2. TI - NTI CORRELATION")
    print("=" * 80)

    corr, p = spearmanr(
        df["TI"],
        df["NTI"]
    )

    print(f"Correlation = {corr:.4f}")
    print(f"P-value     = {p:.4f}")

    if abs(corr) < 0.3:
        print("Interpretation: Weak correlation")
    elif abs(corr) < 0.7:
        print("Interpretation: Moderate correlation")
    else:
        print("Interpretation: Strong correlation")

    # ==================================================
    # TEST 3 : CRONBACH ALPHA
    # ==================================================

    print("\n")
    print("=" * 80)
    print("3. CRONBACH ALPHA")
    print("=" * 80)

    alpha_ti = pg.cronbach_alpha(
        data=df[
            ["CUI", "CDI", "CCI"]
        ]
    )[0]

    alpha_nti = pg.cronbach_alpha(
        data=df[
            ["PSI", "EI", "LTMI"]
        ]
    )[0]

    print(f"Technical Alpha     = {alpha_ti:.4f}")
    print(f"Non-Technical Alpha = {alpha_nti:.4f}")

    # ==================================================
    # TEST 4 : LEVENE TEST
    # ==================================================

    print("\n")
    print("=" * 80)
    print("4. LEVENE TEST")
    print("=" * 80)

    stat, p = levene(
        df["TI"],
        df["NTI"]
    )

    print(f"Statistic = {stat:.4f}")
    print(f"P-value   = {p:.4f}")

    if p < 0.05:
        print("Variances differ significantly")
    else:
        print("Variances are similar")

    # ==================================================
    # TEST 5 : SENSITIVITY ANALYSIS
    # ==================================================

    print("\n")
    print("=" * 80)
    print("5. SENSITIVITY ANALYSIS")
    print("=" * 80)

    ti_original = (
        0.6 * df["CUI"]
        + 0.2 * df["CDI"]
        + 0.2 * df["CCI"]
    )

    ti_alt = (
        0.5 * df["CUI"]
        + 0.25 * df["CDI"]
        + 0.25 * df["CCI"]
    )

    rank_corr, p = spearmanr(
        ti_original.rank(),
        ti_alt.rank()
    )

    print(
        f"Ranking Correlation = "
        f"{rank_corr:.4f}"
    )

    if rank_corr > 0.90:
        print("Weighting scheme is robust")
    else:
        print("Weighting scheme is sensitive")

    # ==================================================
    # TEST 6 : QUARTILE THRESHOLDS
    # ==================================================

    print("\n")
    print("=" * 80)
    print("6. QUARTILE THRESHOLDS")
    print("=" * 80)

    q1 = df["CMI_P"].quantile(0.25)
    q2 = df["CMI_P"].quantile(0.50)
    q3 = df["CMI_P"].quantile(0.75)

    print(f"Q1 = {q1:.4f}")
    print(f"Q2 = {q2:.4f}")
    print(f"Q3 = {q3:.4f}")

    # ==================================================
    # TEST 7 : K-MEANS CLUSTERING
    # ==================================================

    print("\n")
    print("=" * 80)
    print("7. K-MEANS CLUSTERING")
    print("=" * 80)

    km = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    clusters = km.fit_predict(
        df[["CMI_P"]]
    )

    df["Cluster"] = clusters

    print(
        df["Cluster"]
        .value_counts()
        .sort_index()
    )

    print("\n")
    print("=" * 80)
    print("ALL TESTS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":

    run_all_tests(
        "enriched_dataset.xlsx"
    )
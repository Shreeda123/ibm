"""SciPy statistical hypothesis testing functions for Page 3."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05


def run_welch_t_test(df: pd.DataFrame, alpha: float = ALPHA) -> Dict[str, Any]:
    """
    Test 1: Welch's Independent Samples T-Test comparing Units_Sold
    between Promotion = Yes (1) and Promotion = No (0).
    """
    valid = df.dropna(subset=["Units_Sold", "Promotion_Label"]).copy()
    group_yes = pd.to_numeric(
        valid.loc[valid["Promotion_Label"] == "Yes", "Units_Sold"], errors="coerce"
    ).dropna()
    group_no = pd.to_numeric(
        valid.loc[valid["Promotion_Label"] == "No", "Units_Sold"], errors="coerce"
    ).dropna()

    n_yes, n_no = int(len(group_yes)), int(len(group_no))
    if n_yes < 2 or n_no < 2:
        return {
            "valid": False,
            "error": (
                f"Cannot perform Welch's T-Test: both groups need at least 2 valid observations "
                f"(Promotion=Yes has {n_yes}, Promotion=No has {n_no})."
            ),
        }

    t_stat, p_val = stats.ttest_ind(group_yes, group_no, equal_var=False)
    significant = bool(p_val < alpha)

    mean_yes = float(group_yes.mean())
    mean_no = float(group_no.mean())
    std_yes = float(group_yes.std(ddof=1))
    std_no = float(group_no.std(ddof=1))

    if significant:
        direction = "higher" if mean_yes > mean_no else "lower"
        interpretation = (
            f"Since p = {p_val:.4f} < {alpha:.2f}, we reject H0. There is a statistically "
            f"significant difference in average Units_Sold between promoted records "
            f"(mean = {mean_yes:.2f}) and non-promoted records (mean = {mean_no:.2f}), with "
            f"promoted records averaging {direction} sales. Note: observational significance "
            f"indicates an association, not proof that promotions alone caused the difference."
        )
    else:
        interpretation = (
            f"Since p = {p_val:.4f} >= {alpha:.2f}, we fail to reject H0. There is not enough "
            f"statistical evidence of a difference in average Units_Sold between promoted "
            f"(mean = {mean_yes:.2f}) and non-promoted (mean = {mean_no:.2f}) records."
        )

    return {
        "valid": True,
        "n_yes": n_yes,
        "n_no": n_no,
        "mean_yes": mean_yes,
        "mean_no": mean_no,
        "std_yes": std_yes,
        "std_no": std_no,
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "significant": significant,
        "result_label": "Significant" if significant else "Not Significant",
        "decision": "Reject H0" if significant else "Fail to reject H0",
        "interpretation": interpretation,
    }


def run_one_way_anova(df: pd.DataFrame, alpha: float = ALPHA) -> Dict[str, Any]:
    """
    Test 2: One-Way ANOVA comparing mean Units_Sold across Product Categories.
    Computes 95% confidence intervals for each category mean.
    """
    valid = df.dropna(subset=["Units_Sold", "Category"]).copy()
    valid["Units_Sold"] = pd.to_numeric(valid["Units_Sold"], errors="coerce")
    valid = valid.dropna(subset=["Units_Sold"])

    categories = sorted(valid["Category"].unique().tolist())
    if len(categories) < 2:
        return {
            "valid": False,
            "error": (
                "Cannot perform One-Way ANOVA: at least 2 distinct Product Categories are "
                f"required in the filtered data (currently {len(categories)})."
            ),
        }

    groups: List[np.ndarray] = []
    summary_rows: List[Dict[str, Any]] = []

    for cat in categories:
        vals = valid.loc[valid["Category"] == cat, "Units_Sold"].to_numpy(dtype=float)
        n = len(vals)
        if n < 2:
            return {
                "valid": False,
                "error": (
                    f"Cannot perform One-Way ANOVA: category '{cat}' has only {n} valid "
                    "observation(s); at least 2 per category are required."
                ),
            }
        groups.append(vals)
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals, ddof=1))
        sem_val = std_val / np.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_half = t_crit * sem_val

        summary_rows.append(
            {
                "Category": cat,
                "Sample_Size": int(n),
                "Mean_Units_Sold": mean_val,
                "Std_Dev": std_val,
                "CI_95": ci_half,
            }
        )

    f_stat, p_val = stats.f_oneway(*groups)
    significant = bool(p_val < alpha)

    cat_df = pd.DataFrame(summary_rows).sort_values("Mean_Units_Sold", ascending=False)

    if significant:
        top_cat = str(cat_df.iloc[0]["Category"])
        top_mean = float(cat_df.iloc[0]["Mean_Units_Sold"])
        low_cat = str(cat_df.iloc[-1]["Category"])
        low_mean = float(cat_df.iloc[-1]["Mean_Units_Sold"])
        interpretation = (
            f"Since p = {p_val:.4f} < {alpha:.2f}, we reject H0. Average Units_Sold differs "
            f"significantly across product categories (highest sample mean: {top_cat} at "
            f"{top_mean:.2f} units; lowest: {low_cat} at {low_mean:.2f} units). Important: "
            f"ANOVA is an omnibus test and does not show which specific category pairs differ — "
            f"a post-hoc test (such as Tukey's HSD) is required for pairwise comparisons."
        )
    else:
        interpretation = (
            f"Since p = {p_val:.4f} >= {alpha:.2f}, we fail to reject H0. The data does not "
            f"show a statistically significant difference in mean Units_Sold across the "
            f"selected product categories."
        )

    return {
        "valid": True,
        "f_stat": float(f_stat),
        "p_value": float(p_val),
        "significant": significant,
        "result_label": "Significant" if significant else "Not Significant",
        "decision": "Reject H0" if significant else "Fail to reject H0",
        "category_summary": cat_df.reset_index(drop=True),
        "interpretation": interpretation,
    }


def run_pearson_correlation(df: pd.DataFrame, alpha: float = ALPHA) -> Dict[str, Any]:
    """
    Test 3: Pearson Correlation between Discount_Percent and Units_Sold.
    """
    valid = df[["Discount_Percent", "Units_Sold"]].apply(pd.to_numeric, errors="coerce").dropna()
    n_obs = int(len(valid))

    if n_obs < 3:
        return {
            "valid": False,
            "error": (
                f"Cannot compute Pearson Correlation: at least 3 valid pairs are required "
                f"(currently {n_obs})."
            ),
        }

    x = valid["Discount_Percent"].to_numpy(dtype=float)
    y = valid["Units_Sold"].to_numpy(dtype=float)

    if np.std(x) == 0 or np.std(y) == 0:
        return {
            "valid": False,
            "error": (
                "Cannot compute Pearson Correlation: Discount_Percent or Units_Sold has zero "
                "variance in the filtered selection."
            ),
        }

    r_val, p_val = stats.pearsonr(x, y)
    slope, intercept, _, _, _ = stats.linregress(x, y)
    significant = bool(p_val < alpha)

    abs_r = abs(float(r_val))
    if abs_r >= 0.7:
        strength = "strong"
    elif abs_r >= 0.4:
        strength = "moderate"
    elif abs_r >= 0.2:
        strength = "weak"
    else:
        strength = "very weak or negligible"

    direction = "positive" if r_val > 0 else "negative" if r_val < 0 else "zero"

    if significant:
        conclusion = (
            f"There is a statistically significant {strength} {direction} linear relationship "
            f"between Discount_Percent and Units_Sold (r = {r_val:.4f}, p = {p_val:.4f} < {alpha:.2f}). "
            f"Higher discounts tend to coincide with {'higher' if r_val > 0 else 'lower'} unit sales, "
            f"though correlation alone does not prove causation."
        )
    else:
        conclusion = (
            f"No statistically significant linear relationship was detected between "
            f"Discount_Percent and Units_Sold (r = {r_val:.4f}, p = {p_val:.4f} >= {alpha:.2f}). "
            f"Remember that correlation does not prove causation."
        )

    return {
        "valid": True,
        "r": float(r_val),
        "p_value": float(p_val),
        "n": n_obs,
        "slope": float(slope),
        "intercept": float(intercept),
        "significant": significant,
        "result_label": "Significant" if significant else "Not Significant",
        "decision": "Reject H0" if significant else "Fail to reject H0",
        "conclusion": conclusion,
        "valid_df": valid,
    }


def build_test_summary_table(
    t_res: Dict[str, Any],
    anova_res: Dict[str, Any],
    corr_res: Dict[str, Any],
) -> pd.DataFrame:
    """Assemble the Overall Statistical Test Summary table for Page 3."""
    rows: List[Dict[str, str]] = []

    if t_res.get("valid"):
        rows.append(
            {
                "Test Name": "Welch's T-Test",
                "Variables Compared": "Promotion (Yes vs No) vs Units_Sold",
                "Test Statistic": f"t = {t_res['t_stat']:.4f}",
                "P-value": f"{t_res['p_value']:.4f}",
                "Significance": t_res["result_label"],
                "Conclusion": (
                    f"{t_res['decision']}: Promoted mean ({t_res['mean_yes']:.2f}) "
                    f"vs Non-promoted mean ({t_res['mean_no']:.2f})."
                ),
            }
        )
    else:
        rows.append(
            {
                "Test Name": "Welch's T-Test",
                "Variables Compared": "Promotion (Yes vs No) vs Units_Sold",
                "Test Statistic": "N/A",
                "P-value": "N/A",
                "Significance": "Not Run",
                "Conclusion": t_res.get("error", "Insufficient data."),
            }
        )

    if anova_res.get("valid"):
        rows.append(
            {
                "Test Name": "One-Way ANOVA",
                "Variables Compared": "Category vs Units_Sold",
                "Test Statistic": f"F = {anova_res['f_stat']:.4f}",
                "P-value": f"{anova_res['p_value']:.4f}",
                "Significance": anova_res["result_label"],
                "Conclusion": (
                    f"{anova_res['decision']}: Category demand means "
                    f"{'differ significantly' if anova_res['significant'] else 'do not differ significantly'}."
                ),
            }
        )
    else:
        rows.append(
            {
                "Test Name": "One-Way ANOVA",
                "Variables Compared": "Category vs Units_Sold",
                "Test Statistic": "N/A",
                "P-value": "N/A",
                "Significance": "Not Run",
                "Conclusion": anova_res.get("error", "Insufficient data."),
            }
        )

    if corr_res.get("valid"):
        rows.append(
            {
                "Test Name": "Pearson Correlation",
                "Variables Compared": "Discount_Percent vs Units_Sold",
                "Test Statistic": f"r = {corr_res['r']:.4f}",
                "P-value": f"{corr_res['p_value']:.4f}",
                "Significance": corr_res["result_label"],
                "Conclusion": (
                    f"{corr_res['decision']}: {'Linear association detected' if corr_res['significant'] else 'No significant linear association'} "
                    f"(n = {corr_res['n']:,})."
                ),
            }
        )
    else:
        rows.append(
            {
                "Test Name": "Pearson Correlation",
                "Variables Compared": "Discount_Percent vs Units_Sold",
                "Test Statistic": "N/A",
                "P-value": "N/A",
                "Significance": "Not Run",
                "Conclusion": corr_res.get("error", "Insufficient data."),
            }
        )

    return pd.DataFrame(rows)

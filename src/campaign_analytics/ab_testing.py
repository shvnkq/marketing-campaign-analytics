from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def srm_test(user_group_counts: pd.Series) -> dict:
    counts = user_group_counts.reindex(["A", "B"], fill_value=0).astype(int)
    total = int(counts.sum())
    if total == 0:
        return {
            "is_valid": False,
            "p_value": np.nan,
            "counts": {"A": 0, "B": 0},
            "message": "SRM невозможно вычислить: в данных нет пользователей.",
        }

    expected = np.array([total / 2, total / 2], dtype=float)
    chi2, p_value = stats.chisquare(f_obs=counts.values.astype(float), f_exp=expected)
    is_valid = bool(p_value >= 0.01)
    return {
        "is_valid": is_valid,
        "chi2_stat": float(chi2),
        "p_value": float(p_value),
        "counts": {"A": int(counts["A"]), "B": int(counts["B"])},
        "message": "SRM не обнаружен." if is_valid else "Обнаружен SRM: распределение групп подозрительно.",
    }


def proportion_z_test(
    success_a: int,
    n_a: int,
    success_b: int,
    n_b: int,
    alpha: float = 0.05,
) -> dict:
    if min(n_a, n_b) == 0:
        return {
            "p_a": np.nan,
            "p_b": np.nan,
            "uplift": np.nan,
            "z_stat": np.nan,
            "p_value": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "is_significant": False,
        }

    p_a = success_a / n_a
    p_b = success_b / n_b
    uplift = p_b - p_a

    pooled = (success_a + success_b) / (n_a + n_b)
    se = np.sqrt(max(pooled * (1 - pooled) * (1 / n_a + 1 / n_b), 1e-12))
    z_stat = uplift / se
    p_value = 2 * (1 - stats.norm.cdf(np.abs(z_stat)))

    se_unpooled = np.sqrt(max(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b, 1e-12))
    z_critical = stats.norm.ppf(1 - alpha / 2)
    ci_low = uplift - z_critical * se_unpooled
    ci_high = uplift + z_critical * se_unpooled

    return {
        "p_a": float(p_a),
        "p_b": float(p_b),
        "uplift": float(uplift),
        "z_stat": float(z_stat),
        "p_value": float(p_value),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "is_significant": bool(p_value < alpha),
    }


def welch_t_test(sample_a: pd.Series, sample_b: pd.Series, alpha: float = 0.05) -> dict:
    arr_a = sample_a.dropna().astype(float).to_numpy()
    arr_b = sample_b.dropna().astype(float).to_numpy()

    if len(arr_a) < 2 or len(arr_b) < 2:
        return {
            "mean_a": float(np.mean(arr_a)) if len(arr_a) else np.nan,
            "mean_b": float(np.mean(arr_b)) if len(arr_b) else np.nan,
            "uplift": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "is_significant": False,
        }

    t_stat, p_value = stats.ttest_ind(arr_b, arr_a, equal_var=False, nan_policy="omit")
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "uplift": float(mean_b - mean_a),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "is_significant": bool(p_value < alpha),
    }


def bootstrap_mean_diff(
    sample_a: pd.Series,
    sample_b: pd.Series,
    iterations: int = 4000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    arr_a = sample_a.dropna().astype(float).to_numpy()
    arr_b = sample_b.dropna().astype(float).to_numpy()

    if len(arr_a) == 0 or len(arr_b) == 0:
        return {
            "observed_diff": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p_value": np.nan,
            "is_significant": False,
        }

    rng = np.random.default_rng(seed)
    n_a = len(arr_a)
    n_b = len(arr_b)
    observed = float(arr_b.mean() - arr_a.mean())

    diffs = np.empty(iterations, dtype=float)
    for i in range(iterations):
        boot_a = rng.choice(arr_a, size=n_a, replace=True)
        boot_b = rng.choice(arr_b, size=n_b, replace=True)
        diffs[i] = boot_b.mean() - boot_a.mean()

    low_q = alpha / 2
    high_q = 1 - alpha / 2
    ci_low, ci_high = np.quantile(diffs, [low_q, high_q])

    p_left = np.mean(diffs <= 0)
    p_right = np.mean(diffs >= 0)
    p_value = 2 * min(p_left, p_right)

    return {
        "observed_diff": observed,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(p_value),
        "is_significant": bool((ci_low > 0) or (ci_high < 0)),
    }


def _build_user_level_ab_table(users: pd.DataFrame, product_events: pd.DataFrame) -> pd.DataFrame:
    user_groups = (
        product_events.groupby("user_id")["ab_group"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "A")
        .reset_index()
    )
    purchases = product_events.loc[product_events["event_type"] == "purchase"]
    purchase_summary = (
        purchases.groupby("user_id", as_index=False)
        .agg(
            user_revenue=("amount", "sum"),
            user_orders=("event_id", "count"),
        )
    )

    table = users[["user_id"]].merge(user_groups, on="user_id", how="left")
    table["ab_group"] = table["ab_group"].fillna("A")
    table = table.merge(purchase_summary, on="user_id", how="left")
    table[["user_revenue", "user_orders"]] = table[["user_revenue", "user_orders"]].fillna(0.0)
    table["is_converted"] = table["user_orders"] > 0
    return table


def _decision_text(
    srm_result: dict,
    conversion_test: dict,
    aov_bootstrap: dict,
    min_effect: float,
) -> str:
    if not srm_result["is_valid"]:
        return (
            "Тест нельзя интерпретировать: обнаружен SRM. "
            "Нужно проверить рандомизацию и только потом пересчитать метрики."
        )

    if not conversion_test["is_significant"]:
        return (
            "Статистически значимого эффекта по конверсии не найдено. "
            "Внедрение варианта B пока не рекомендуется."
        )

    if conversion_test["ci_low"] < min_effect:
        return (
            "Эффект по конверсии статистически значим, но нижняя граница CI ниже бизнес-порога. "
            "Нужно собрать больше данных или уточнить MDE."
        )

    if not aov_bootstrap["is_significant"] and aov_bootstrap["observed_diff"] < 0:
        return (
            "Конверсия в B выросла, но есть риск просадки среднего чека. "
            "Рекомендуется дополнительный прогон перед полным запуском."
        )

    return (
        "Вариант B можно рекомендовать к запуску: эффект по конверсии статистически значим "
        "и превышает минимально полезный порог."
    )


def evaluate_ab_test(
    users: pd.DataFrame,
    product_events: pd.DataFrame,
    alpha: float = 0.05,
    min_effect: float = 0.005,
    seed: int = 42,
) -> dict[str, Any]:
    ab_user = _build_user_level_ab_table(users, product_events)
    counts = ab_user["ab_group"].value_counts()
    srm_result = srm_test(counts)

    group_a = ab_user[ab_user["ab_group"] == "A"]
    group_b = ab_user[ab_user["ab_group"] == "B"]

    conversion_test = proportion_z_test(
        success_a=int(group_a["is_converted"].sum()),
        n_a=int(len(group_a)),
        success_b=int(group_b["is_converted"].sum()),
        n_b=int(len(group_b)),
        alpha=alpha,
    )

    purchases = product_events.loc[product_events["event_type"] == "purchase"].copy()
    purchase_a = purchases.loc[purchases["ab_group"] == "A", "amount"]
    purchase_b = purchases.loc[purchases["ab_group"] == "B", "amount"]

    ttest_result = welch_t_test(purchase_a, purchase_b, alpha=alpha)
    aov_bootstrap = bootstrap_mean_diff(
        purchase_a,
        purchase_b,
        iterations=4000,
        alpha=alpha,
        seed=seed,
    )

    decision = _decision_text(
        srm_result=srm_result,
        conversion_test=conversion_test,
        aov_bootstrap=aov_bootstrap,
        min_effect=min_effect,
    )

    return {
        "alpha": alpha,
        "mde": min_effect,
        "srm": srm_result,
        "conversion_test": conversion_test,
        "aov_ttest": ttest_result,
        "aov_bootstrap": aov_bootstrap,
        "decision": decision,
    }

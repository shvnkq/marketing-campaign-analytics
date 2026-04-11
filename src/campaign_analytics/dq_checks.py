from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import pandas as pd
from scipy import stats


@dataclass
class DQCheck:
    name: str
    status: str
    severity: str
    details: str

    def to_dict(self) -> dict:
        return asdict(self)


def _status_from_count(count: int, fail_threshold: int = 0) -> str:
    return "pass" if count <= fail_threshold else "fail"


def _check_not_null(df: pd.DataFrame, columns: Iterable[str], table: str) -> DQCheck:
    null_total = int(df[list(columns)].isna().sum().sum())
    status = _status_from_count(null_total)
    details = f"{table}: найдено null-значений в ключевых полях = {null_total}."
    return DQCheck(name=f"{table}_not_null", status=status, severity="critical", details=details)


def _check_unique(df: pd.DataFrame, keys: list[str], table: str) -> DQCheck:
    duplicate_count = int(df.duplicated(subset=keys).sum())
    status = _status_from_count(duplicate_count)
    details = f"{table}: дубликатов по ключу {keys} = {duplicate_count}."
    return DQCheck(name=f"{table}_unique_key", status=status, severity="critical", details=details)


def _check_fk(child: pd.DataFrame, parent: pd.DataFrame, key: str, name: str) -> DQCheck:
    missing_fk = int((~child[key].isin(parent[key])).sum())
    status = _status_from_count(missing_fk)
    details = f"{name}: записей без родителя = {missing_fk}."
    return DQCheck(name=f"{name}_fk", status=status, severity="critical", details=details)


def _check_purchase_time(users: pd.DataFrame, product_events: pd.DataFrame) -> DQCheck:
    merged = product_events.merge(users[["user_id", "registration_date"]], on="user_id", how="left")
    invalid = int(
        (
            (merged["event_type"] == "purchase")
            & (merged["event_time"] < merged["registration_date"])
        ).sum()
    )
    status = _status_from_count(invalid)
    details = f"Покупок раньше даты регистрации = {invalid}."
    return DQCheck(name="purchase_after_registration", status=status, severity="critical", details=details)


def _check_ab_contamination(product_events: pd.DataFrame) -> DQCheck:
    groups_per_user = product_events.groupby("user_id")["ab_group"].nunique()
    mixed_users = int((groups_per_user > 1).sum())
    status = _status_from_count(mixed_users)
    details = f"Пользователей с перемешанными группами A/B = {mixed_users}."
    return DQCheck(name="ab_contamination", status=status, severity="critical", details=details)


def _check_negative_purchase_amount(product_events: pd.DataFrame) -> DQCheck:
    invalid = int(
        ((product_events["event_type"] == "purchase") & (product_events["amount"] < 0)).sum()
    )
    status = _status_from_count(invalid)
    details = f"Покупок с отрицательной суммой = {invalid}."
    return DQCheck(name="purchase_amount_non_negative", status=status, severity="critical", details=details)


def _check_srm(product_events: pd.DataFrame) -> DQCheck:
    user_groups = (
        product_events.groupby("user_id")["ab_group"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "A")
        .value_counts()
        .reindex(["A", "B"], fill_value=0)
    )
    observed = user_groups.values
    total = observed.sum()
    if total == 0:
        return DQCheck(
            name="srm_test",
            status="fail",
            severity="critical",
            details="SRM невозможно вычислить: нет пользователей в продуктовых событиях.",
        )

    expected = [total / 2, total / 2]
    _, p_value = stats.chisquare(observed, f_exp=expected)
    status = "pass" if p_value >= 0.01 else "fail"
    details = (
        f"SRM check: A={int(observed[0])}, B={int(observed[1])}, "
        f"p-value={p_value:.4f} (порог 0.01)."
    )
    return DQCheck(name="srm_test", status=status, severity="critical", details=details)


def _check_funnel_monotonic(product_events: pd.DataFrame) -> DQCheck:
    view_users = set(product_events.loc[product_events["event_type"] == "view", "user_id"].unique())
    cart_users = set(product_events.loc[product_events["event_type"] == "add_to_cart", "user_id"].unique())
    buy_users = set(product_events.loc[product_events["event_type"] == "purchase", "user_id"].unique())

    cart_without_view = len(cart_users - view_users)
    buy_without_cart = len(buy_users - cart_users)
    violations = cart_without_view + buy_without_cart

    status = _status_from_count(violations)
    details = (
        f"Нарушения воронки: add_to_cart без view = {cart_without_view}, "
        f"purchase без add_to_cart = {buy_without_cart}."
    )
    return DQCheck(name="funnel_consistency", status=status, severity="warning", details=details)


def run_dq_checks(
    users: pd.DataFrame,
    marketing_events: pd.DataFrame,
    product_events: pd.DataFrame,
) -> dict:
    checks = [
        _check_not_null(users, ["user_id", "registration_date", "country", "device"], "users"),
        _check_not_null(marketing_events, ["event_id", "user_id", "event_time", "campaign_id", "source", "cost"], "marketing_events"),
        _check_not_null(product_events, ["event_id", "event_time", "user_id", "event_type", "amount", "ab_group"], "product_events"),
        _check_unique(users, ["user_id"], "users"),
        _check_unique(marketing_events, ["event_id"], "marketing_events"),
        _check_unique(product_events, ["event_id"], "product_events"),
        _check_fk(marketing_events, users, "user_id", "marketing_user_link"),
        _check_fk(product_events, users, "user_id", "product_user_link"),
        _check_purchase_time(users, product_events),
        _check_ab_contamination(product_events),
        _check_negative_purchase_amount(product_events),
        _check_srm(product_events),
        _check_funnel_monotonic(product_events),
    ]

    checks_dict = [check.to_dict() for check in checks]
    failed_checks = [check for check in checks if check.status == "fail"]
    critical_failed = [check for check in failed_checks if check.severity == "critical"]

    summary = {
        "total_checks": len(checks),
        "failed_checks": len(failed_checks),
        "failed_critical_checks": len(critical_failed),
        "overall_status": "pass" if len(failed_checks) == 0 else "fail",
    }

    return {"summary": summary, "checks": checks_dict}


def dq_report_to_markdown(report: dict) -> str:
    summary = report["summary"]
    status_map = {"pass": "пройдено", "fail": "ошибка"}
    severity_map = {"critical": "критичный", "warning": "предупреждение"}
    lines = [
        "# Отчет по качеству данных",
        "",
        f"- Общий статус: **{status_map.get(summary['overall_status'], summary['overall_status'])}**",
        f"- Всего проверок: {summary['total_checks']}",
        f"- Проваленных проверок: {summary['failed_checks']}",
        f"- Проваленных критичных проверок: {summary['failed_critical_checks']}",
        "",
        "## Проверки",
        "",
    ]

    for check in report["checks"]:
        status_label = "ПРОЙДЕНО" if check["status"] == "pass" else "ОШИБКА"
        severity_label = severity_map.get(check["severity"], check["severity"])
        lines.append(
            f"- [{status_label}] `{check['name']}` ({severity_label}): {check['details']}"
        )

    return "\n".join(lines)

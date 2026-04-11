from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .ab_testing import evaluate_ab_test
from .cleaning import clean_all
from .config import GenerationConfig, ProjectPaths
from .data_generation import generate_synthetic_data, generation_config_to_dict
from .dq_checks import dq_report_to_markdown, run_dq_checks
from .marts import build_ab_results_mart, build_marketing_efficiency_mart
from .metrics import calculate_day_n_retention, calculate_funnel, calculate_global_kpis
from .sqlite_marts import export_to_sqlite


LOGGER = logging.getLogger("campaign_analytics.pipeline")


def _setup_logger() -> None:
    if LOGGER.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def run_pipeline(
    project_root: str | Path = ".",
    n_users: int = 12000,
    seed: int = 42,
    start_date: str = "2025-01-01",
    end_date: str = "2025-03-31",
) -> dict:
    _setup_logger()
    paths = ProjectPaths.from_root(project_root)
    config = GenerationConfig(
        n_users=n_users,
        seed=seed,
        start_date=start_date,
        end_date=end_date,
    )

    LOGGER.info("1/6 Генерация синтетических сырых данных: %s", generation_config_to_dict(config))
    users_raw, marketing_raw, product_raw = generate_synthetic_data(config)

    _write_csv(paths.raw / "users.csv", users_raw)
    _write_csv(paths.raw / "marketing_events.csv", marketing_raw)
    _write_csv(paths.raw / "product_events.csv", product_raw)

    LOGGER.info("2/6 Очистка данных и исправление типовых проблем")
    users_clean, marketing_clean, product_clean, cleaning_stats = clean_all(
        users_raw,
        marketing_raw,
        product_raw,
    )
    _write_csv(paths.processed / "users_clean.csv", users_clean)
    _write_csv(paths.processed / "marketing_events_clean.csv", marketing_clean)
    _write_csv(paths.processed / "product_events_clean.csv", product_clean)
    _write_json(paths.reports / "cleaning_stats.json", cleaning_stats)

    LOGGER.info("3/6 Проверки качества данных")
    dq_report = run_dq_checks(users_clean, marketing_clean, product_clean)
    _write_json(paths.reports / "dq_report.json", dq_report)
    (paths.reports / "dq_report.md").write_text(
        dq_report_to_markdown(dq_report),
        encoding="utf-8",
    )

    LOGGER.info("4/6 Построение витрин")
    mart_marketing = build_marketing_efficiency_mart(users_clean, marketing_clean, product_clean)
    mart_ab = build_ab_results_mart(users_clean, product_clean)
    mart_funnel = calculate_funnel(product_clean)
    mart_retention = calculate_day_n_retention(users_clean, product_clean, n_day=7, by_group=True)

    _write_csv(paths.marts / "mart_marketing_efficiency.csv", mart_marketing)
    _write_csv(paths.marts / "mart_ab_test_results.csv", mart_ab)
    _write_csv(paths.marts / "mart_funnel.csv", mart_funnel)
    _write_csv(paths.marts / "mart_retention_7d.csv", mart_retention)
    export_to_sqlite(
        db_path=paths.marts / "analytics.db",
        users=users_clean,
        marketing_events=marketing_clean,
        product_events=product_clean,
        mart_marketing=mart_marketing,
        mart_ab=mart_ab,
        mart_funnel=mart_funnel,
        mart_retention=mart_retention,
    )

    LOGGER.info("5/6 Статистика A/B-теста и сводные метрики")
    kpis = calculate_global_kpis(users_clean, product_clean)
    ab_results = evaluate_ab_test(users_clean, product_clean, alpha=0.05, min_effect=0.005, seed=seed)

    _write_json(paths.reports / "global_kpis.json", kpis)
    _write_json(paths.reports / "ab_test_report.json", ab_results)

    summary = {
        "config": generation_config_to_dict(config),
        "rows_raw": {
            "users": int(len(users_raw)),
            "marketing_events": int(len(marketing_raw)),
            "product_events": int(len(product_raw)),
        },
        "rows_processed": {
            "users": int(len(users_clean)),
            "marketing_events": int(len(marketing_clean)),
            "product_events": int(len(product_clean)),
        },
        "kpis": kpis,
        "dq_overall_status": dq_report["summary"]["overall_status"],
        "ab_decision": ab_results["decision"],
    }
    _write_json(paths.reports / "pipeline_summary.json", summary)

    LOGGER.info("6/6 Пайплайн завершен успешно")
    return summary

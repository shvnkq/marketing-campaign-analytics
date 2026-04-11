import sqlite3
from pathlib import Path

from campaign_analytics.pipeline import run_pipeline


def test_pipeline_creates_sqlite_artifact(tmp_path: Path) -> None:
    run_pipeline(project_root=tmp_path, n_users=800, seed=17)

    db_path = tmp_path / "data" / "marts" / "analytics.db"
    assert db_path.exists()

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }

    assert "mart_marketing_efficiency" in tables
    assert "mart_ab_test_results" in tables
    assert "vw_first_touch" in tables
    assert "vw_purchase_events" in tables

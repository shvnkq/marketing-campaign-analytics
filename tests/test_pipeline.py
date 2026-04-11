from pathlib import Path

from campaign_analytics.pipeline import run_pipeline


def test_run_pipeline_creates_artifacts(tmp_path: Path) -> None:
    summary = run_pipeline(project_root=tmp_path, n_users=1200, seed=21)

    assert "kpis" in summary
    assert "ab_decision" in summary
    assert (tmp_path / "data" / "raw" / "users.csv").exists()
    assert (tmp_path / "data" / "processed" / "product_events_clean.csv").exists()
    assert (tmp_path / "data" / "marts" / "mart_marketing_efficiency.csv").exists()
    assert (tmp_path / "data" / "reports" / "dq_report.json").exists()

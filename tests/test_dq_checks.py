import pandas as pd

from campaign_analytics.cleaning import clean_all
from campaign_analytics.config import GenerationConfig
from campaign_analytics.data_generation import generate_synthetic_data
from campaign_analytics.dq_checks import run_dq_checks


def test_run_dq_checks_returns_expected_structure() -> None:
    config = GenerationConfig(n_users=900, seed=17)
    users, marketing, product = generate_synthetic_data(config)
    users_c, marketing_c, product_c, _ = clean_all(users, marketing, product)
    report = run_dq_checks(users_c, marketing_c, product_c)

    assert "summary" in report
    assert "checks" in report
    assert report["summary"]["total_checks"] >= 10
    assert isinstance(report["checks"], list)


def test_run_dq_checks_detects_contamination() -> None:
    users = pd.DataFrame(
        [
            {"user_id": 1, "registration_date": "2025-01-01", "country": "RU", "device": "mobile"},
            {"user_id": 2, "registration_date": "2025-01-01", "country": "RU", "device": "mobile"},
        ]
    )
    marketing = pd.DataFrame(
        [
            {"event_id": 1, "user_id": 1, "event_time": "2024-12-31", "campaign_id": "C1", "source": "google", "cost": 1.0},
            {"event_id": 2, "user_id": 2, "event_time": "2024-12-31", "campaign_id": "C1", "source": "google", "cost": 1.0},
        ]
    )
    product = pd.DataFrame(
        [
            {"event_id": 1, "event_time": "2025-01-01", "user_id": 1, "event_type": "view", "amount": 0.0, "ab_group": "A"},
            {"event_id": 2, "event_time": "2025-01-01", "user_id": 1, "event_type": "purchase", "amount": 100.0, "ab_group": "B"},
            {"event_id": 3, "event_time": "2025-01-01", "user_id": 2, "event_type": "view", "amount": 0.0, "ab_group": "A"},
        ]
    )

    report = run_dq_checks(users, marketing, product)
    contamination = [c for c in report["checks"] if c["name"] == "ab_contamination"][0]
    assert contamination["status"] == "fail"

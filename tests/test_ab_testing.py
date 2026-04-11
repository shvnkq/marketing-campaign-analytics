import pandas as pd

from campaign_analytics.ab_testing import evaluate_ab_test, proportion_z_test, srm_test


def test_proportion_z_test_significant_uplift() -> None:
    result = proportion_z_test(success_a=120, n_a=1000, success_b=180, n_b=1000)
    assert result["uplift"] > 0
    assert result["p_value"] < 0.05
    assert result["is_significant"] is True


def test_srm_detects_imbalance() -> None:
    counts = pd.Series({"A": 900, "B": 100})
    result = srm_test(counts)
    assert result["is_valid"] is False
    assert result["p_value"] < 0.01


def test_evaluate_ab_test_has_required_sections() -> None:
    users = pd.DataFrame(
        [{"user_id": i, "registration_date": "2025-01-01", "country": "RU", "device": "mobile"} for i in range(1, 11)]
    )
    product = pd.DataFrame(
        [
            {"event_id": 1, "event_time": "2025-01-01", "user_id": 1, "event_type": "view", "amount": 0.0, "ab_group": "A"},
            {"event_id": 2, "event_time": "2025-01-01", "user_id": 1, "event_type": "purchase", "amount": 100.0, "ab_group": "A"},
            {"event_id": 3, "event_time": "2025-01-01", "user_id": 2, "event_type": "view", "amount": 0.0, "ab_group": "A"},
            {"event_id": 4, "event_time": "2025-01-01", "user_id": 6, "event_type": "view", "amount": 0.0, "ab_group": "B"},
            {"event_id": 5, "event_time": "2025-01-01", "user_id": 6, "event_type": "purchase", "amount": 210.0, "ab_group": "B"},
            {"event_id": 6, "event_time": "2025-01-01", "user_id": 7, "event_type": "view", "amount": 0.0, "ab_group": "B"},
            {"event_id": 7, "event_time": "2025-01-01", "user_id": 7, "event_type": "purchase", "amount": 220.0, "ab_group": "B"},
        ]
    )
    product["event_time"] = pd.to_datetime(product["event_time"])
    users["registration_date"] = pd.to_datetime(users["registration_date"])

    report = evaluate_ab_test(users, product, seed=123)

    assert "srm" in report
    assert "conversion_test" in report
    assert "aov_bootstrap" in report
    assert "decision" in report

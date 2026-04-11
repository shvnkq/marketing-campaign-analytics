from campaign_analytics.config import GenerationConfig
from campaign_analytics.data_generation import generate_synthetic_data


def test_generate_synthetic_data_schema() -> None:
    config = GenerationConfig(n_users=800, seed=7, start_date="2025-01-01", end_date="2025-02-01")
    users, marketing, product = generate_synthetic_data(config)

    assert set(users.columns) == {"user_id", "registration_date", "country", "device"}
    assert set(marketing.columns) == {"event_id", "user_id", "event_time", "campaign_id", "source", "cost"}
    assert set(product.columns) == {"event_id", "event_time", "user_id", "event_type", "amount", "ab_group"}

    assert users["user_id"].nunique() == len(users)
    assert len(marketing) > 0
    assert len(product) > 0
    assert set(product["ab_group"].unique()).issubset({"A", "B"})


def test_generate_synthetic_data_has_purchase_events() -> None:
    config = GenerationConfig(n_users=1200, seed=11, start_date="2025-01-01", end_date="2025-03-01")
    _, _, product = generate_synthetic_data(config)
    purchases = product[product["event_type"] == "purchase"]
    assert len(purchases) > 50

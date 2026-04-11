import pandas as pd

from campaign_analytics.cleaning import clean_all


def test_clean_all_removes_duplicates_and_fixes_values() -> None:
    users = pd.DataFrame(
        [
            {"user_id": 1, "registration_date": "2025-01-01", "country": "RU", "device": "mobile"},
            {"user_id": 1, "registration_date": "2025-01-01", "country": "RU", "device": "mobile"},
            {"user_id": 2, "registration_date": "2025-01-02", "country": "KZ", "device": "desktop"},
        ]
    )

    marketing = pd.DataFrame(
        [
            {"event_id": 1, "user_id": 1, "event_time": "2024-12-31", "campaign_id": "C1", "source": "google", "cost": None},
            {"event_id": 1, "user_id": 1, "event_time": "2024-12-31", "campaign_id": "C1", "source": "google", "cost": None},
        ]
    )

    product = pd.DataFrame(
        [
            {"event_id": 1, "event_time": "2024-12-31 23:00:00", "user_id": 1, "event_type": "purchase", "amount": -100, "ab_group": "A"},
            {"event_id": 2, "event_time": "2025-01-02", "user_id": 1, "event_type": "view", "amount": 50, "ab_group": "B"},
            {"event_id": 2, "event_time": "2025-01-02", "user_id": 1, "event_type": "view", "amount": 50, "ab_group": "B"},
        ]
    )

    users_c, marketing_c, product_c, stats = clean_all(users, marketing, product)

    assert len(users_c) == 2
    assert len(marketing_c) == 1
    assert len(product_c) == 2
    assert float(product_c.loc[product_c["event_type"] == "view", "amount"].iloc[0]) == 0.0
    assert float(product_c.loc[product_c["event_type"] == "purchase", "amount"].iloc[0]) == 0.0
    assert product_c["ab_group"].nunique() == 1
    assert stats["users_duplicates_removed"] >= 1
    assert stats["product_duplicates_removed"] >= 1

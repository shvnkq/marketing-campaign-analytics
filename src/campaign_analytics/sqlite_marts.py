from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def export_to_sqlite(
    db_path: str | Path,
    users: pd.DataFrame,
    marketing_events: pd.DataFrame,
    product_events: pd.DataFrame,
    mart_marketing: pd.DataFrame,
    mart_ab: pd.DataFrame,
    mart_funnel: pd.DataFrame,
    mart_retention: pd.DataFrame,
) -> Path:
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(target) as conn:
        users.to_sql("users_clean", conn, if_exists="replace", index=False)
        marketing_events.to_sql("marketing_events_clean", conn, if_exists="replace", index=False)
        product_events.to_sql("product_events_clean", conn, if_exists="replace", index=False)
        mart_marketing.to_sql("mart_marketing_efficiency", conn, if_exists="replace", index=False)
        mart_ab.to_sql("mart_ab_test_results", conn, if_exists="replace", index=False)
        mart_funnel.to_sql("mart_funnel", conn, if_exists="replace", index=False)
        mart_retention.to_sql("mart_retention_7d", conn, if_exists="replace", index=False)
        _create_views(conn)

    return target


def _create_views(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP VIEW IF EXISTS vw_first_touch;
        DROP VIEW IF EXISTS vw_purchase_events;
        DROP VIEW IF EXISTS vw_campaign_summary;

        CREATE VIEW vw_first_touch AS
        WITH ranked AS (
            SELECT
                user_id,
                campaign_id,
                source,
                event_time,
                ROW_NUMBER() OVER (
                    PARTITION BY user_id
                    ORDER BY event_time
                ) AS rn
            FROM marketing_events_clean
        )
        SELECT
            user_id,
            campaign_id,
            source,
            event_time
        FROM ranked
        WHERE rn = 1;

        CREATE VIEW vw_purchase_events AS
        SELECT
            user_id,
            ab_group,
            amount,
            event_time
        FROM product_events_clean
        WHERE event_type = 'purchase';

        CREATE VIEW vw_campaign_summary AS
        SELECT
            m.campaign_id,
            m.source,
            m.attributed_users,
            m.buyers,
            m.attributed_revenue,
            m.total_spend,
            m.romi
        FROM mart_marketing_efficiency AS m;
        """
    )

from __future__ import annotations

import numpy as np
import pandas as pd


def build_user_attribution(users: pd.DataFrame, marketing_events: pd.DataFrame) -> pd.DataFrame:
    touch_cols = ["user_id", "campaign_id", "source", "event_time"]
    if marketing_events.empty:
        return pd.DataFrame(
            {
                "user_id": users["user_id"],
                "campaign_id": "ORGANIC",
                "source": "organic",
            }
        )

    first_touch = (
        marketing_events.loc[:, touch_cols]
        .sort_values(["user_id", "event_time"], kind="stable")
        .drop_duplicates(subset=["user_id"], keep="first")
        .drop(columns=["event_time"])
    )

    attribution = users[["user_id"]].merge(first_touch, on="user_id", how="left")
    attribution["campaign_id"] = attribution["campaign_id"].fillna("ORGANIC")
    attribution["source"] = attribution["source"].fillna("organic")
    return attribution


def build_marketing_efficiency_mart(
    users: pd.DataFrame,
    marketing_events: pd.DataFrame,
    product_events: pd.DataFrame,
) -> pd.DataFrame:
    attribution = build_user_attribution(users, marketing_events)
    purchases = product_events.loc[product_events["event_type"] == "purchase"].copy()

    spend = (
        marketing_events.groupby(["campaign_id", "source"], as_index=False)["cost"]
        .sum()
        .rename(columns={"cost": "total_spend"})
    )

    user_revenue = (
        purchases.groupby("user_id", as_index=False)
        .agg(
            total_revenue=("amount", "sum"),
            orders=("event_id", "count"),
            avg_order_value=("amount", "mean"),
        )
    )

    user_level = attribution.merge(user_revenue, on="user_id", how="left")
    user_level[["total_revenue", "orders", "avg_order_value"]] = user_level[
        ["total_revenue", "orders", "avg_order_value"]
    ].fillna(0.0)

    campaign_perf = (
        user_level.groupby(["campaign_id", "source"], as_index=False)
        .agg(
            attributed_users=("user_id", "nunique"),
            buyers=("orders", lambda x: int((x > 0).sum())),
            attributed_revenue=("total_revenue", "sum"),
            attributed_orders=("orders", "sum"),
        )
    )

    mart = campaign_perf.merge(spend, on=["campaign_id", "source"], how="left")
    mart["total_spend"] = mart["total_spend"].fillna(0.0)

    mart["conversion_rate"] = np.where(
        mart["attributed_users"] > 0,
        mart["buyers"] / mart["attributed_users"],
        0.0,
    )
    mart["cpa"] = np.where(mart["buyers"] > 0, mart["total_spend"] / mart["buyers"], np.nan)
    mart["romi"] = np.where(
        mart["total_spend"] > 0,
        (mart["attributed_revenue"] - mart["total_spend"]) / mart["total_spend"],
        np.nan,
    )

    numeric_cols = [
        "attributed_revenue",
        "total_spend",
        "conversion_rate",
        "cpa",
        "romi",
    ]
    mart[numeric_cols] = mart[numeric_cols].round(4)

    return mart.sort_values("attributed_revenue", ascending=False, kind="stable").reset_index(drop=True)


def build_ab_results_mart(users: pd.DataFrame, product_events: pd.DataFrame) -> pd.DataFrame:
    user_groups = (
        product_events.groupby("user_id")["ab_group"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "A")
        .reset_index()
    )

    purchases = product_events.loc[product_events["event_type"] == "purchase"].copy()
    user_purchase = (
        purchases.groupby("user_id", as_index=False)
        .agg(
            user_revenue=("amount", "sum"),
            orders=("event_id", "count"),
            user_aov=("amount", "mean"),
        )
    )

    user_metrics = users[["user_id"]].merge(user_groups, on="user_id", how="left")
    user_metrics["ab_group"] = user_metrics["ab_group"].fillna("A")
    user_metrics = user_metrics.merge(user_purchase, on="user_id", how="left")
    user_metrics[["user_revenue", "orders", "user_aov"]] = user_metrics[
        ["user_revenue", "orders", "user_aov"]
    ].fillna(0.0)

    mart = (
        user_metrics.groupby("ab_group", as_index=False)
        .agg(
            users=("user_id", "nunique"),
            purchasers=("orders", lambda x: int((x > 0).sum())),
            total_revenue=("user_revenue", "sum"),
            total_orders=("orders", "sum"),
            arpu=("user_revenue", "mean"),
        )
        .sort_values("ab_group")
        .reset_index(drop=True)
    )

    order_level_aov = (
        purchases.groupby("ab_group", as_index=False)["amount"].mean().rename(columns={"amount": "avg_order_value"})
    )
    mart = mart.merge(order_level_aov, on="ab_group", how="left")
    mart["avg_order_value"] = mart["avg_order_value"].fillna(0.0)

    mart["conversion_rate"] = np.where(mart["users"] > 0, mart["purchasers"] / mart["users"], 0.0)
    mart["arpu"] = mart["arpu"].round(4)
    mart["conversion_rate"] = mart["conversion_rate"].round(4)
    mart["avg_order_value"] = mart["avg_order_value"].round(2)
    mart["total_revenue"] = mart["total_revenue"].round(2)
    return mart

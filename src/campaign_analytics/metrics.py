from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_funnel(product_events: pd.DataFrame) -> pd.DataFrame:
    stages = ["view", "add_to_cart", "purchase"]
    stage_counts = []

    for stage in stages:
        users_count = int(product_events.loc[product_events["event_type"] == stage, "user_id"].nunique())
        stage_counts.append({"stage": stage, "users": users_count})

    funnel = pd.DataFrame(stage_counts)
    previous = funnel["users"].shift(1)
    funnel["step_conversion"] = np.where(previous > 0, funnel["users"] / previous, 1.0)
    funnel["step_conversion"] = funnel["step_conversion"].round(4)
    return funnel


def calculate_day_n_retention(
    users: pd.DataFrame,
    product_events: pd.DataFrame,
    n_day: int = 7,
    by_group: bool = False,
) -> pd.DataFrame:
    user_base = users[["user_id", "registration_date"]].copy()
    user_base["registration_date"] = pd.to_datetime(user_base["registration_date"]).dt.normalize()

    events = product_events[["user_id", "event_time", "ab_group"]].copy()
    events["event_time"] = pd.to_datetime(events["event_time"]).dt.normalize()

    merged = events.merge(user_base, on="user_id", how="left")
    merged["day_diff"] = (merged["event_time"] - merged["registration_date"]).dt.days

    retained_users = merged.loc[merged["day_diff"] == n_day, "user_id"].drop_duplicates()
    total_users = user_base["user_id"].nunique()
    retention = (len(retained_users) / total_users) if total_users > 0 else 0.0

    if not by_group:
        return pd.DataFrame(
            [
                {
                    "n_day": n_day,
                    "users_total": int(total_users),
                    "retained_users": int(len(retained_users)),
                    "retention_rate": round(retention, 4),
                }
            ]
        )

    user_group = (
        product_events.groupby("user_id")["ab_group"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "A")
        .reset_index()
    )

    base_with_group = user_base.merge(user_group, on="user_id", how="left")
    retained_with_group = base_with_group[base_with_group["user_id"].isin(retained_users)]

    total_by_group = base_with_group.groupby("ab_group", as_index=False)["user_id"].nunique()
    retained_by_group = retained_with_group.groupby("ab_group", as_index=False)["user_id"].nunique()
    grouped = total_by_group.merge(retained_by_group, on="ab_group", how="left", suffixes=("_total", "_retained"))
    grouped["user_id_retained"] = grouped["user_id_retained"].fillna(0).astype(int)
    grouped["retention_rate"] = np.where(
        grouped["user_id_total"] > 0,
        grouped["user_id_retained"] / grouped["user_id_total"],
        0.0,
    ).round(4)
    grouped = grouped.rename(
        columns={
            "user_id_total": "users_total",
            "user_id_retained": "retained_users",
        }
    )
    grouped["n_day"] = n_day
    return grouped[["ab_group", "n_day", "users_total", "retained_users", "retention_rate"]]


def calculate_global_kpis(users: pd.DataFrame, product_events: pd.DataFrame) -> dict:
    total_users = int(users["user_id"].nunique())
    purchases = product_events.loc[product_events["event_type"] == "purchase"]

    purchasers = int(purchases["user_id"].nunique())
    total_revenue = float(purchases["amount"].sum())
    orders = int(len(purchases))

    conversion_rate = (purchasers / total_users) if total_users > 0 else 0.0
    average_order_value = (total_revenue / orders) if orders > 0 else 0.0
    arpu = (total_revenue / total_users) if total_users > 0 else 0.0

    return {
        "total_users": total_users,
        "purchasers": purchasers,
        "orders": orders,
        "total_revenue": round(total_revenue, 2),
        "conversion_rate": round(conversion_rate, 4),
        "average_order_value": round(average_order_value, 2),
        "arpu": round(arpu, 2),
    }

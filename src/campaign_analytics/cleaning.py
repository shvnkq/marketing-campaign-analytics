from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


@dataclass
class CleaningStats:
    users_duplicates_removed: int = 0
    marketing_duplicates_removed: int = 0
    product_duplicates_removed: int = 0
    marketing_cost_missing_filled: int = 0
    product_amount_missing_filled: int = 0
    negative_amount_fixed: int = 0
    contaminated_users_fixed: int = 0
    purchases_time_fixed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def clean_users(users: pd.DataFrame, stats: CleaningStats) -> pd.DataFrame:
    df = users.copy()
    df["registration_date"] = pd.to_datetime(
        df["registration_date"],
        errors="coerce",
        format="mixed",
    )

    before = len(df)
    df = df.dropna(subset=["user_id", "registration_date"])
    df = df.drop_duplicates(subset=["user_id"], keep="first")
    stats.users_duplicates_removed = max(0, before - len(df))

    df["user_id"] = df["user_id"].astype(int)
    return df.sort_values("registration_date", kind="stable").reset_index(drop=True)


def clean_marketing_events(events: pd.DataFrame, stats: CleaningStats) -> pd.DataFrame:
    df = events.copy()
    df["event_time"] = pd.to_datetime(df["event_time"], errors="coerce", format="mixed")
    df["cost"] = pd.to_numeric(df["cost"], errors="coerce")

    before = len(df)
    key_cols = ["event_id"] if "event_id" in df.columns else ["user_id", "event_time", "campaign_id", "source", "cost"]
    df = df.drop_duplicates(subset=key_cols, keep="first")
    stats.marketing_duplicates_removed = max(0, before - len(df))

    df = df.dropna(subset=["user_id", "event_time", "campaign_id", "source"])
    df["user_id"] = df["user_id"].astype(int)

    missing_before = int(df["cost"].isna().sum())
    source_medians = df["source"].map(df.groupby("source")["cost"].median())
    global_median = float(df["cost"].median()) if not df["cost"].dropna().empty else 0.0
    df["cost"] = df["cost"].fillna(source_medians).fillna(global_median)
    stats.marketing_cost_missing_filled = missing_before

    df["cost"] = df["cost"].clip(lower=0).round(2)
    return df.sort_values("event_time", kind="stable").reset_index(drop=True)


def _fix_ab_group_contamination(events: pd.DataFrame, stats: CleaningStats) -> pd.DataFrame:
    df = events.copy()
    user_group_mode = (
        df.groupby("user_id")["ab_group"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "A")
        .rename("dominant_group")
    )

    merged = df.merge(user_group_mode, left_on="user_id", right_index=True, how="left")
    contamination_mask = merged["ab_group"] != merged["dominant_group"]

    contaminated_users = merged.loc[contamination_mask, "user_id"].nunique()
    stats.contaminated_users_fixed = int(contaminated_users)

    merged.loc[contamination_mask, "ab_group"] = merged.loc[contamination_mask, "dominant_group"]
    return merged.drop(columns=["dominant_group"])


def _fix_purchase_time(events: pd.DataFrame, users: pd.DataFrame, stats: CleaningStats) -> pd.DataFrame:
    df = events.merge(users[["user_id", "registration_date"]], on="user_id", how="left")

    broken_mask = (df["event_type"] == "purchase") & (df["event_time"] < df["registration_date"])
    stats.purchases_time_fixed = int(broken_mask.sum())

    df.loc[broken_mask, "event_time"] = df.loc[broken_mask, "registration_date"] + pd.Timedelta(minutes=1)
    return df.drop(columns=["registration_date"])


def clean_product_events(
    events: pd.DataFrame,
    users: pd.DataFrame,
    stats: CleaningStats,
) -> pd.DataFrame:
    df = events.copy()
    df["event_time"] = pd.to_datetime(df["event_time"], errors="coerce", format="mixed")
    df["event_type"] = df["event_type"].astype(str).str.lower()
    df["ab_group"] = df["ab_group"].astype(str).str.upper()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

    before = len(df)
    key_cols = ["event_id"] if "event_id" in df.columns else ["user_id", "event_time", "event_type", "amount", "ab_group"]
    df = df.drop_duplicates(subset=key_cols, keep="first")
    stats.product_duplicates_removed = max(0, before - len(df))

    df = df.dropna(subset=["user_id", "event_time", "event_type", "ab_group"])
    df["user_id"] = df["user_id"].astype(int)

    missing_amount = int(df["amount"].isna().sum())
    df["amount"] = df["amount"].fillna(0.0)
    stats.product_amount_missing_filled = missing_amount

    invalid_group_mask = ~df["ab_group"].isin(["A", "B"])
    df.loc[invalid_group_mask, "ab_group"] = "A"

    negative_mask = df["amount"] < 0
    stats.negative_amount_fixed = int(negative_mask.sum())
    df.loc[negative_mask, "amount"] = 0.0

    non_purchase_mask = df["event_type"] != "purchase"
    df.loc[non_purchase_mask, "amount"] = 0.0

    df = _fix_ab_group_contamination(df, stats)
    df = _fix_purchase_time(df, users, stats)
    return df.sort_values(["user_id", "event_time"], kind="stable").reset_index(drop=True)


def clean_all(
    users: pd.DataFrame,
    marketing_events: pd.DataFrame,
    product_events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    stats = CleaningStats()
    users_clean = clean_users(users, stats)
    marketing_clean = clean_marketing_events(marketing_events, stats)
    product_clean = clean_product_events(product_events, users_clean, stats)

    return users_clean, marketing_clean, product_clean, stats.to_dict()

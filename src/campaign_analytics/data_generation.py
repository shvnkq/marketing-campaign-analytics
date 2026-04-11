from __future__ import annotations

from dataclasses import asdict
from typing import Tuple

import numpy as np
import pandas as pd

from .config import GenerationConfig


COUNTRY_WEIGHTS = {
    "RU": 0.45,
    "KZ": 0.15,
    "BY": 0.10,
    "UA": 0.10,
    "UZ": 0.08,
    "GE": 0.07,
    "AM": 0.05,
}

DEVICE_WEIGHTS = {
    "mobile": 0.62,
    "desktop": 0.30,
    "tablet": 0.08,
}

SOURCE_WEIGHTS = {
    "google": 0.28,
    "yandex": 0.26,
    "meta": 0.13,
    "tiktok": 0.10,
    "email": 0.08,
    "affiliate": 0.07,
    "organic": 0.08,
}

CAMPAIGNS_BY_SOURCE = {
    "google": ["GOOG_SEARCH", "GOOG_PMAX"],
    "yandex": ["YND_DIRECT", "YND_RETARGET"],
    "meta": ["META_FEED", "META_REELS"],
    "tiktok": ["TT_SPARK", "TT_VIDEO"],
    "email": ["EMAIL_WEEKLY", "EMAIL_TRIGGER"],
    "affiliate": ["AFF_CPA_NET"],
    "organic": ["ORGANIC"],
}

SOURCE_CPC_SCALE = {
    "google": 3.6,
    "yandex": 3.2,
    "meta": 2.8,
    "tiktok": 2.4,
    "email": 1.3,
    "affiliate": 2.0,
    "organic": 0.0,
}

SOURCE_CONVERSION_BIAS = {
    "google": 0.006,
    "yandex": 0.004,
    "meta": -0.003,
    "tiktok": -0.006,
    "email": 0.017,
    "affiliate": 0.000,
    "organic": 0.0,
}

CAMPAIGN_COST_MULTIPLIER = {
    "GOOG_SEARCH": 0.91,
    "GOOG_PMAX": 0.98,
    "YND_DIRECT": 0.91,
    "YND_RETARGET": 0.98,
    "META_FEED": 0.94,
    "META_REELS": 1.02,
    "TT_SPARK": 0.97,
    "TT_VIDEO": 1.04,
    "EMAIL_WEEKLY": 0.95,
    "EMAIL_TRIGGER": 0.90,
    "AFF_CPA_NET": 0.99,
    "ORGANIC": 1.00,
}

CAMPAIGN_CONVERSION_BIAS = {
    "GOOG_SEARCH": 0.006,
    "GOOG_PMAX": 0.003,
    "YND_DIRECT": 0.006,
    "YND_RETARGET": 0.003,
    "META_FEED": 0.004,
    "META_REELS": 0.000,
    "TT_SPARK": 0.003,
    "TT_VIDEO": -0.001,
    "EMAIL_WEEKLY": 0.005,
    "EMAIL_TRIGGER": 0.008,
    "AFF_CPA_NET": 0.002,
    "ORGANIC": 0.000,
}

CAMPAIGN_AOV_SHIFT = {
    "GOOG_SEARCH": 0.010,
    "GOOG_PMAX": 0.022,
    "YND_DIRECT": 0.006,
    "YND_RETARGET": 0.014,
    "META_FEED": 0.008,
    "META_REELS": 0.016,
    "TT_SPARK": 0.004,
    "TT_VIDEO": 0.018,
    "EMAIL_WEEKLY": -0.006,
    "EMAIL_TRIGGER": 0.002,
    "AFF_CPA_NET": -0.004,
    "ORGANIC": 0.000,
}


def _make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed=seed)


def _build_campaign_effects(seed: int) -> dict[str, dict[str, float]]:
    rng = _make_rng(seed + 7)
    effects: dict[str, dict[str, float]] = {}

    for campaign_ids in CAMPAIGNS_BY_SOURCE.values():
        for campaign_id in campaign_ids:
            cost_shock = float(np.clip(rng.normal(loc=1.0, scale=0.14), 0.76, 1.32))
            conversion_shock = float(np.clip(rng.normal(loc=0.0, scale=0.005), -0.010, 0.010))
            aov_shock = float(np.clip(rng.normal(loc=0.0, scale=0.020), -0.045, 0.045))
            effects[campaign_id] = {
                "cost_multiplier": CAMPAIGN_COST_MULTIPLIER[campaign_id] * cost_shock,
                "conversion_bias": CAMPAIGN_CONVERSION_BIAS[campaign_id] + conversion_shock,
                "aov_shift": CAMPAIGN_AOV_SHIFT[campaign_id] + aov_shock,
            }

    return effects


def _sample_registration_dates(
    rng: np.random.Generator,
    n_users: int,
    start_date: str,
    end_date: str,
) -> pd.Series:
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    days_span = max((end_ts - start_ts).days, 1)

    day_offsets = rng.integers(low=0, high=days_span + 1, size=n_users)
    second_offsets = rng.integers(low=0, high=86_400, size=n_users)
    registration = (
        start_ts
        + pd.to_timedelta(day_offsets, unit="D")
        + pd.to_timedelta(second_offsets, unit="s")
    )
    return pd.Series(registration)


def generate_users(config: GenerationConfig) -> pd.DataFrame:
    rng = _make_rng(config.seed)
    user_ids = np.arange(1, config.n_users + 1)
    registration_dates = _sample_registration_dates(
        rng=rng,
        n_users=config.n_users,
        start_date=config.start_date,
        end_date=config.end_date,
    )

    countries = rng.choice(
        list(COUNTRY_WEIGHTS.keys()),
        p=list(COUNTRY_WEIGHTS.values()),
        size=config.n_users,
    )
    devices = rng.choice(
        list(DEVICE_WEIGHTS.keys()),
        p=list(DEVICE_WEIGHTS.values()),
        size=config.n_users,
    )

    user_df = pd.DataFrame(
        {
            "user_id": user_ids.astype(int),
            "registration_date": registration_dates,
            "country": countries,
            "device": devices,
        }
    ).sort_values("registration_date", kind="stable")

    return user_df.reset_index(drop=True)


def generate_marketing_events(
    users: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
    rng = _make_rng(seed + 11)
    campaign_effects = _build_campaign_effects(seed)

    records: list[dict] = []
    event_id = 1

    for row in users.itertuples(index=False):
        touches = int(rng.choice([0, 1, 2, 3], p=[0.06, 0.56, 0.28, 0.10]))
        if touches == 0:
            continue

        reg_ts = pd.Timestamp(row.registration_date)

        for _ in range(touches):
            source = str(
                rng.choice(list(SOURCE_WEIGHTS.keys()), p=list(SOURCE_WEIGHTS.values()))
            )
            campaign_id = str(rng.choice(CAMPAIGNS_BY_SOURCE[source]))

            days_before = int(rng.integers(0, 15))
            hours_shift = int(rng.integers(0, 24))
            event_time = reg_ts - pd.Timedelta(days=days_before) + pd.Timedelta(
                hours=hours_shift
            )

            scale = SOURCE_CPC_SCALE[source] * campaign_effects[campaign_id]["cost_multiplier"]
            cost = 0.0 if scale == 0.0 else float(rng.gamma(shape=2.2, scale=scale))

            records.append(
                {
                    "event_id": event_id,
                    "user_id": int(row.user_id),
                    "event_time": event_time,
                    "campaign_id": campaign_id,
                    "source": source,
                    "cost": round(cost, 2),
                }
            )
            event_id += 1

    events = pd.DataFrame.from_records(records)
    if events.empty:
        return events

    missing_cost_mask = rng.random(len(events)) < 0.02
    events.loc[missing_cost_mask, "cost"] = np.nan

    duplicate_events = events.sample(
        frac=0.015,
        random_state=int(rng.integers(0, 1_000_000)),
    )
    events = pd.concat([events, duplicate_events], ignore_index=True)

    events = events.sample(
        frac=1.0,
        random_state=int(rng.integers(0, 1_000_000)),
    ).reset_index(drop=True)
    return events


def _first_touch_attribution(marketing_events: pd.DataFrame) -> pd.DataFrame:
    if marketing_events.empty:
        return pd.DataFrame(columns=["user_id", "source", "campaign_id"])

    first_touch = (
        marketing_events.sort_values("event_time", kind="stable")
        .drop_duplicates(subset=["user_id"], keep="first")
        .loc[:, ["user_id", "source", "campaign_id"]]
    )
    return first_touch


def generate_product_events(
    users: pd.DataFrame,
    marketing_events: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
    rng = _make_rng(seed + 29)
    campaign_effects = _build_campaign_effects(seed)
    first_touch = _first_touch_attribution(marketing_events)
    acq_source_map = dict(zip(first_touch["user_id"], first_touch["source"]))
    acq_campaign_map = dict(zip(first_touch["user_id"], first_touch["campaign_id"]))

    ab_groups = rng.choice(["A", "B"], size=len(users), p=[0.5, 0.5])
    propensities = rng.normal(loc=0.0, scale=1.0, size=len(users))

    records: list[dict] = []
    event_id = 1

    for row, ab_group, propensity in zip(
        users.itertuples(index=False),
        ab_groups,
        propensities,
        strict=True,
    ):
        user_id = int(row.user_id)
        reg_ts = pd.Timestamp(row.registration_date)
        source = acq_source_map.get(user_id, "organic")
        campaign_id = acq_campaign_map.get(user_id, "ORGANIC")

        base_purchase_prob = (
            0.06
            + SOURCE_CONVERSION_BIAS[source]
            + campaign_effects[campaign_id]["conversion_bias"]
            + (0.012 if ab_group == "B" else 0.0)
        )
        base_purchase_prob += 0.015 * np.tanh(propensity / 1.8)
        base_purchase_prob = float(np.clip(base_purchase_prob, 0.02, 0.28))

        add_to_cart_prob = float(np.clip(0.32 + 0.06 * np.tanh(propensity), 0.12, 0.62))
        retention_day7_prob = float(np.clip(0.22 + 0.06 * np.tanh(propensity), 0.08, 0.44))

        sessions = int(max(1, rng.poisson(lam=2)))
        day_offsets = list(rng.integers(0, 15, size=sessions))
        day_offsets.append(0)
        if rng.random() < retention_day7_prob:
            day_offsets.append(7)
        day_offsets = sorted(set(day_offsets))

        for day_offset in day_offsets:
            session_start = (
                reg_ts.normalize()
                + pd.Timedelta(days=int(day_offset))
                + pd.Timedelta(hours=int(rng.integers(8, 24)))
                + pd.Timedelta(minutes=int(rng.integers(0, 60)))
            )

            records.append(
                {
                    "event_id": event_id,
                    "event_time": session_start,
                    "user_id": user_id,
                    "event_type": "view",
                    "amount": 0.0,
                    "ab_group": ab_group,
                }
            )
            event_id += 1

            did_add_to_cart = rng.random() < add_to_cart_prob
            if did_add_to_cart:
                add_time = session_start + pd.Timedelta(minutes=int(rng.integers(1, 45)))
                records.append(
                    {
                        "event_id": event_id,
                        "event_time": add_time,
                        "user_id": user_id,
                        "event_type": "add_to_cart",
                        "amount": 0.0,
                        "ab_group": ab_group,
                    }
                )
                event_id += 1

                purchase_prob = base_purchase_prob * (1.15 if day_offset == 0 else 0.92)
                if rng.random() < purchase_prob:
                    purchase_time = add_time + pd.Timedelta(minutes=int(rng.integers(1, 30)))
                    aov_shift = campaign_effects[campaign_id]["aov_shift"] + (0.045 if ab_group == "B" else 0.0)
                    segment = float(rng.random())
                    if segment < 0.75:
                        amount = float(np.exp(rng.normal(loc=4.42 + aov_shift, scale=0.33)))
                    elif segment < 0.95:
                        amount = float(np.exp(rng.normal(loc=4.88 + aov_shift, scale=0.30)))
                    else:
                        amount = float(np.exp(rng.normal(loc=5.38 + aov_shift, scale=0.35)))
                    amount = max(amount, 15.0)

                    records.append(
                        {
                            "event_id": event_id,
                            "event_time": purchase_time,
                            "user_id": user_id,
                            "event_type": "purchase",
                            "amount": round(amount, 2),
                            "ab_group": ab_group,
                        }
                    )
                    event_id += 1

    events = pd.DataFrame.from_records(records)
    if events.empty:
        return events

    purchase_mask = events["event_type"] == "purchase"
    purchase_idx = events.index[purchase_mask]

    if len(purchase_idx) > 0:
        missing_amount_idx = rng.choice(
            purchase_idx,
            size=max(1, int(len(purchase_idx) * 0.01)),
            replace=False,
        )
        events.loc[missing_amount_idx, "amount"] = np.nan

        negative_amount_idx = rng.choice(
            purchase_idx,
            size=max(1, int(len(purchase_idx) * 0.003)),
            replace=False,
        )
        events.loc[negative_amount_idx, "amount"] = -1 * events.loc[negative_amount_idx, "amount"].abs()

        user_registration = users.set_index("user_id")["registration_date"]
        broken_time_idx = rng.choice(
            purchase_idx,
            size=max(1, int(len(purchase_idx) * 0.004)),
            replace=False,
        )
        for idx in broken_time_idx:
            user_id = int(events.at[idx, "user_id"])
            reg_ts = pd.Timestamp(user_registration.loc[user_id])
            events.at[idx, "event_time"] = reg_ts - pd.Timedelta(hours=int(rng.integers(1, 12)))

    mixed_users = users.sample(
        frac=0.007,
        random_state=int(rng.integers(0, 1_000_000)),
    )["user_id"]
    for user_id in mixed_users:
        user_events_idx = events.index[events["user_id"] == int(user_id)]
        if len(user_events_idx) == 0:
            continue
        idx = int(rng.choice(user_events_idx, size=1)[0])
        original = str(events.at[idx, "ab_group"])
        events.at[idx, "ab_group"] = "A" if original == "B" else "B"

    duplicate_events = events.sample(
        frac=0.012,
        random_state=int(rng.integers(0, 1_000_000)),
    )
    events = pd.concat([events, duplicate_events], ignore_index=True)
    events = events.sample(
        frac=1.0,
        random_state=int(rng.integers(0, 1_000_000)),
    ).reset_index(drop=True)

    return events


def generate_synthetic_data(config: GenerationConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = generate_users(config)
    marketing_events = generate_marketing_events(users, seed=config.seed)
    product_events = generate_product_events(users, marketing_events, seed=config.seed)

    users["registration_date"] = pd.to_datetime(users["registration_date"])
    marketing_events["event_time"] = pd.to_datetime(marketing_events["event_time"])
    product_events["event_time"] = pd.to_datetime(product_events["event_time"])

    return users, marketing_events, product_events


def generation_config_to_dict(config: GenerationConfig) -> dict:
    return asdict(config)

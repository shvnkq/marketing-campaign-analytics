from __future__ import annotations

import json
from pathlib import Path
import secrets
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from campaign_analytics.pipeline import run_pipeline


DATA_DIR = PROJECT_ROOT / "data"
MARTS_DIR = DATA_DIR / "marts"
REPORTS_DIR = DATA_DIR / "reports"
PROCESSED_DIR = DATA_DIR / "processed"


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def artifacts_exist() -> bool:
    required = [
        MARTS_DIR / "mart_marketing_efficiency.csv",
        MARTS_DIR / "mart_ab_test_results.csv",
        MARTS_DIR / "mart_funnel.csv",
        REPORTS_DIR / "global_kpis.json",
        REPORTS_DIR / "ab_test_report.json",
        PROCESSED_DIR / "product_events_clean.csv",
    ]
    return all(path.exists() for path in required)


def load_pipeline_summary() -> dict | None:
    summary_path = REPORTS_DIR / "pipeline_summary.json"
    if not summary_path.exists():
        return None
    return load_json(summary_path)


def localize_funnel_stages(df: pd.DataFrame) -> pd.DataFrame:
    stage_map = {
        "view": "Просмотр",
        "add_to_cart": "Добавление в корзину",
        "purchase": "Покупка",
    }
    localized = df.copy()
    localized["stage_ru"] = localized["stage"].map(stage_map).fillna(localized["stage"])
    return localized


def localize_marketing_mart(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(
        columns={
            "campaign_id": "Кампания",
            "source": "Источник",
            "attributed_users": "Пользователи",
            "buyers": "Покупатели",
            "attributed_revenue": "Выручка",
            "attributed_orders": "Заказы",
            "total_spend": "Расходы",
            "conversion_rate": "Конверсия",
            "cpa": "CPA",
            "romi": "ROMI",
        }
    )


def localize_ab_mart(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(
        columns={
            "ab_group": "Группа",
            "users": "Пользователи",
            "purchasers": "Покупатели",
            "total_revenue": "Выручка",
            "total_orders": "Заказы",
            "arpu": "ARPU",
            "avg_order_value": "Средний чек",
            "conversion_rate": "Конверсия",
        }
    )


st.set_page_config(
    page_title="Аналитика кампаний и A/B тестов",
    page_icon="📊",
    layout="wide",
)

st.title("Автоматизированная аналитика маркетинга и продукта")
st.caption(
    "Сквозной пример: от сырых событий до контроля качества данных, витрин, A/B-статистики и продуктового решения."
)

with st.sidebar:
    st.header("Пайплайн")
    st.write("Если данных еще нет, сгенерируй демо-набор одной кнопкой.")
    use_fixed_seed = st.checkbox(
        "Фиксированный seed",
        value=True,
        help="Оставь включенным для воспроизводимого набора данных. Выключи, если хочешь новый случайный прогон.",
    )
    selected_seed = 42
    if use_fixed_seed:
        selected_seed = int(
            st.number_input(
                "Seed",
                min_value=0,
                max_value=2_147_483_647,
                value=42,
                step=1,
            )
        )
        st.caption(f"Будет использован seed {selected_seed}.")
    else:
        st.caption("При каждом запуске будет сгенерирован новый случайный seed.")

    if st.button("Сгенерировать демо-данные", type="primary"):
        seed_to_use = selected_seed if use_fixed_seed else secrets.randbelow(1_000_000_000)
        with st.spinner("Генерирую данные и считаю витрины..."):
            run_pipeline(project_root=PROJECT_ROOT, n_users=12000, seed=seed_to_use)
        st.cache_data.clear()
        st.session_state["last_generated_seed"] = seed_to_use
        st.success(f"Готово. Использован seed: {seed_to_use}. Обновляю страницу...")
        st.rerun()

if not artifacts_exist():
    st.warning("Артефакты не найдены. Нажми «Сгенерировать демо-данные» в боковой панели.")
    st.stop()

kpis = load_json(REPORTS_DIR / "global_kpis.json")
ab_report = load_json(REPORTS_DIR / "ab_test_report.json")
pipeline_summary = load_pipeline_summary()
marketing_mart = load_csv(MARTS_DIR / "mart_marketing_efficiency.csv")
ab_mart = load_csv(MARTS_DIR / "mart_ab_test_results.csv")
funnel_mart = load_csv(MARTS_DIR / "mart_funnel.csv")
retention_mart = load_csv(MARTS_DIR / "mart_retention_7d.csv")
product_clean = load_csv(PROCESSED_DIR / "product_events_clean.csv")
product_clean["event_time"] = pd.to_datetime(product_clean["event_time"], errors="coerce")

st.subheader("Ключевые метрики")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Общая выручка", f"{kpis['total_revenue']:,.0f}")
col2.metric("Пользователи", f"{kpis['total_users']:,}")
col3.metric("Конверсия в покупку", f"{kpis['conversion_rate'] * 100:.2f}%")
col4.metric("Средний чек", f"{kpis['average_order_value']:,.0f}")
period_start = product_clean["event_time"].min()
period_end = product_clean["event_time"].max()
if pd.notna(period_start) and pd.notna(period_end):
    seed_label = "неизвестно"
    if pipeline_summary is not None:
        seed_label = str(pipeline_summary.get("config", {}).get("seed", "неизвестно"))
    st.caption(
        f"Период данных: {period_start:%d.%m.%Y} - {period_end:%d.%m.%Y} | Валюта: у.е. | Seed: {seed_label} | Источник: синтетические данные."
    )

st.subheader("Воронка")
funnel_localized = localize_funnel_stages(funnel_mart)
stage_order = ["Просмотр", "Добавление в корзину", "Покупка"]
funnel_localized["stage_ru"] = pd.Categorical(
    funnel_localized["stage_ru"],
    categories=stage_order,
    ordered=True,
)
funnel_localized = funnel_localized.sort_values("stage_ru", kind="stable")
funnel_localized["users_label"] = funnel_localized["users"].map(lambda x: f"{int(x):,}".replace(",", " "))

funnel_fig = px.bar(
    funnel_localized,
    x="stage_ru",
    y="users",
    text="users_label",
    color="stage_ru",
    labels={"users": "Пользователи", "stage_ru": "Этап"},
    color_discrete_sequence=["#5BB450", "#F7B32B", "#E15554"],
)
funnel_fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=20, b=10), height=360)
funnel_fig.update_traces(textposition="outside")
st.plotly_chart(funnel_fig, use_container_width=True)
if len(funnel_localized) >= 3:
    view_to_cart = float(funnel_localized["step_conversion"].iloc[1] * 100)
    cart_to_buy = float(funnel_localized["step_conversion"].iloc[2] * 100)
    st.caption(
        f"Переходы по шагам: Просмотр → Корзина: {view_to_cart:.2f}% | Корзина → Покупка: {cart_to_buy:.2f}%."
    )

st.subheader("Эффективность маркетинга")
marketing_view = localize_marketing_mart(marketing_mart.sort_values("romi", ascending=False))
st.dataframe(
    marketing_view,
    use_container_width=True,
    hide_index=True,
)

st.subheader("A/B тест")
left, right = st.columns([2, 1])

with left:
    purchase_df = product_clean[product_clean["event_type"] == "purchase"].copy()
    hist_fig = px.histogram(
        purchase_df,
        x="amount",
        color="ab_group",
        nbins=40,
        barmode="overlay",
        opacity=0.65,
        labels={"amount": "Сумма покупки", "ab_group": "Группа"},
        color_discrete_map={"A": "#3B82F6", "B": "#22C55E"},
        title="Распределение чеков (группа A и группа B)",
    )
    hist_fig.update_layout(
        xaxis_title="Сумма покупки",
        yaxis_title="Количество заказов",
        margin=dict(l=10, r=10, t=40, b=10),
        height=360,
    )
    st.plotly_chart(hist_fig, use_container_width=True)
    st.dataframe(localize_ab_mart(ab_mart), use_container_width=True, hide_index=True)

with right:
    conversion_test = ab_report["conversion_test"]
    aov_bootstrap = ab_report["aov_bootstrap"]
    st.metric("Прирост конверсии (B-A)", f"{conversion_test['uplift'] * 100:.2f}%")
    st.metric("p-значение (конверсия)", f"{conversion_test['p_value']:.4f}")
    st.metric("Разница чека (B-A)", f"{aov_bootstrap['observed_diff']:.2f}")
    st.metric("ДИ среднего чека", f"[{aov_bootstrap['ci_low']:.2f}; {aov_bootstrap['ci_high']:.2f}]")
    st.info(ab_report["decision"])

st.subheader("Удержание на 7-й день")
retention_fig = px.bar(
    retention_mart,
    x="ab_group",
    y="retention_rate",
    color="ab_group",
    text_auto=".2%",
    labels={"ab_group": "Группа", "retention_rate": "Удержание"},
    color_discrete_map={"A": "#3B82F6", "B": "#22C55E"},
)
retention_fig.update_layout(
    yaxis_tickformat=".0%",
    showlegend=False,
    margin=dict(l=10, r=10, t=20, b=10),
    height=280,
)
st.plotly_chart(retention_fig, use_container_width=True)

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


SAMPLE_COLORS = {"Базовая": "#3559C7", "Новая": "#C4542E"}
PERCENTILES = [0.10, 0.25, 0.50, 0.75, 0.90]


def read_predictions(uploaded_file):
    try:
        frame = pd.read_csv(uploaded_file, dtype={"price_gbp": str})
    except pd.errors.EmptyDataError as error:
        raise ValueError("CSV пуст.") from error
    except (pd.errors.ParserError, UnicodeError) as error:
        raise ValueError("Проверьте формат CSV и кодировку UTF-8.") from error

    if "price_gbp" not in frame:
        raise ValueError("Добавьте столбец `price_gbp`.")
    if frame.empty:
        raise ValueError("Добавьте хотя бы один прогноз.")

    prices = pd.to_numeric(frame["price_gbp"], errors="coerce")
    if not np.isfinite(prices).all():
        raise ValueError("В `price_gbp` должны быть конечные числа в каждой строке.")
    return prices


def distribution_chart(samples, color):
    all_prices = pd.concat(samples.values(), ignore_index=True)
    edges = np.histogram_bin_edges(all_prices, bins=15)
    intervals = []
    for label, prices in samples.items():
        counts, _ = np.histogram(prices, bins=edges)
        intervals.append(pd.DataFrame({
            "sample": label,
            "start": edges[:-1],
            "end": edges[1:],
            "share": counts / len(prices),
        }))

    return alt.Chart(pd.concat(intervals)).mark_bar(opacity=0.6).encode(
        x=alt.X("start:Q", title="Прогноз за ночь, £", scale=alt.Scale(zero=False)),
        x2="end",
        y=alt.Y("share:Q", title="Доля прогнозов", axis=alt.Axis(format=".0%"), stack=None),
        color=color,
        tooltip=[
            alt.Tooltip("sample:N", title="Выборка"),
            alt.Tooltip("start:Q", title="От, £", format=".2f"),
            alt.Tooltip("end:Q", title="До, £", format=".2f"),
            alt.Tooltip("share:Q", title="Доля", format=".1%"),
        ],
    ).properties(height=270)


def percentile_chart(samples, color):
    quantiles = [
        pd.DataFrame({
            "sample": label,
            "percentile": PERCENTILES,
            "price_gbp": prices.quantile(PERCENTILES).to_numpy(),
        })
        for label, prices in samples.items()
    ]
    return alt.Chart(pd.concat(quantiles)).mark_line(point=True).encode(
        x=alt.X("percentile:Q", title="Перцентиль", axis=alt.Axis(values=PERCENTILES, format=".0%")),
        y=alt.Y("price_gbp:Q", title="Прогноз за ночь, £", scale=alt.Scale(zero=False)),
        color=color,
        tooltip=[
            alt.Tooltip("sample:N", title="Выборка"),
            alt.Tooltip("percentile:Q", title="Перцентиль", format=".0%"),
            alt.Tooltip("price_gbp:Q", title="Цена, £", format=".2f"),
        ],
    ).properties(height=270)


def main():
    st.set_page_config(page_title="Прогнозы цен Airbnb", layout="wide")
    st.title("Прогнозы цен Airbnb в Лондоне")
    st.caption("Загрузите CSV с прогнозом цены за ночь в фунтах в столбце `price_gbp`.")

    baseline_column, new_column = st.columns(2)
    baseline = baseline_column.file_uploader("Базовая выборка", type="csv", key="baseline")
    new = new_column.file_uploader("Новая выборка", type="csv", key="new")

    samples = {}
    for label, uploaded_file in [("Базовая", baseline), ("Новая", new)]:
        if uploaded_file is None:
            continue
        try:
            samples[label] = read_predictions(uploaded_file)
        except ValueError as error:
            st.error(f"Выборка «{label}». {error}")

    if not samples:
        return

    summary = pd.DataFrame([
        {
            "Выборка": label,
            "Объектов": len(prices),
            "Среднее, £": prices.mean(),
            "Медиана, £": prices.median(),
            "10-й перцентиль, £": prices.quantile(0.10),
            "90-й перцентиль, £": prices.quantile(0.90),
        }
        for label, prices in samples.items()
    ])
    st.dataframe(summary.round(2), hide_index=True)

    color = alt.Color("sample:N", title="Выборка", scale=alt.Scale(
        domain=list(samples), range=[SAMPLE_COLORS[label] for label in samples],
    ))
    distribution, percentiles = st.columns(2)
    distribution.subheader("Распределение цен")
    distribution.altair_chart(distribution_chart(samples, color), use_container_width=True)
    percentiles.subheader("Перцентили цен")
    percentiles.altair_chart(percentile_chart(samples, color), use_container_width=True)


if __name__ == "__main__":
    main()

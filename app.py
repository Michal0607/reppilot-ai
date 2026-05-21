from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

try:
    import folium
    from streamlit_folium import st_folium
except Exception:
    folium = None
    st_folium = None


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
DATA_PATH = DATA_DIR / "demo_sales.csv"

WAREHOUSE = {
    "name": "Magazyn centralny - Lublin",
    "lat": 51.2465,
    "lon": 22.5684,
}


def generate_demo_data(path: Path = DATA_PATH, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    products = pd.DataFrame(
        [
            ("P001", "Kawa Classic 1kg", "Kawa", 36.90),
            ("P002", "Kawa Premium 1kg", "Kawa", 52.90),
            ("P003", "Herbata Earl Grey", "Herbata", 14.90),
            ("P004", "Herbata Zielona", "Herbata", 13.90),
            ("P005", "Napój izotoniczny", "Napoje", 5.40),
            ("P006", "Woda gazowana 1.5l", "Napoje", 2.60),
            ("P007", "Baton proteinowy", "Przekąski", 6.80),
            ("P008", "Chipsy pieczone", "Przekąski", 7.20),
            ("P009", "Makaron durum", "Spożywcze", 4.90),
            ("P010", "Ryż parboiled", "Spożywcze", 5.50),
            ("P011", "Sos pomidorowy", "Spożywcze", 6.10),
            ("P012", "Oliwa 500ml", "Spożywcze", 24.90),
        ],
        columns=["product_id", "product_name", "category", "base_price"],
    )

    customer_rows = []
    for i in range(1, 61):
        size = rng.choice(["mały", "średni", "duży"], p=[0.45, 0.40, 0.15])
        base_prob = {"mały": 0.12, "średni": 0.21, "duży": 0.34}[size]
        avg_qty = {"mały": 6, "średni": 13, "duży": 27}[size]
        lat = WAREHOUSE["lat"] + rng.normal(0, 0.105)
        lon = WAREHOUSE["lon"] + rng.normal(0, 0.155)
        customer_rows.append(
            {
                "customer_id": f"C{i:03d}",
                "customer_name": f"Sklep {i:03d}",
                "customer_size": size,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "base_prob": base_prob,
                "avg_qty": avg_qty,
            }
        )

    customers = pd.DataFrame(customer_rows)

    today = pd.Timestamp.today().normalize()
    dates = pd.date_range(today - pd.Timedelta(days=179), today, freq="D")

    rows = []
    invoice_no = 1
    for date in dates:
        weekday_factor = 1.15 if date.weekday() in [0, 1, 2] else 0.90
        seasonal_factor = 1.0 + 0.10 * math.sin((date.dayofyear / 365.0) * 2 * math.pi)

        for _, customer in customers.iterrows():
            churn_factor = 1.0
            numeric_id = int(customer["customer_id"][1:])
            if numeric_id % 9 == 0 and date > today - pd.Timedelta(days=45):
                churn_factor = 0.42
            if numeric_id % 13 == 0 and date > today - pd.Timedelta(days=30):
                churn_factor = 0.65

            buy_prob = float(customer["base_prob"]) * weekday_factor * seasonal_factor * churn_factor
            if rng.random() < buy_prob:
                basket_size = int(rng.integers(1, 5))
                selected_products = products.sample(
                    basket_size,
                    replace=False,
                    random_state=int(rng.integers(1, 1_000_000)),
                )
                for _, product in selected_products.iterrows():
                    qty = max(1, int(rng.poisson(float(customer["avg_qty"]))))
                    price_noise = float(rng.normal(1.0, 0.06))
                    unit_price = round(float(product["base_price"]) * price_noise, 2)
                    rows.append(
                        {
                            "invoice_id": f"FV{invoice_no:06d}",
                            "date": date.date().isoformat(),
                            "customer_id": customer["customer_id"],
                            "customer_name": customer["customer_name"],
                            "customer_size": customer["customer_size"],
                            "lat": customer["lat"],
                            "lon": customer["lon"],
                            "product_id": product["product_id"],
                            "product_name": product["product_name"],
                            "category": product["category"],
                            "quantity": qty,
                            "unit_price": unit_price,
                            "revenue": round(qty * unit_price, 2),
                        }
                    )
                invoice_no += 1

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8")
    return df


@st.cache_data
def load_data(uploaded_file) -> pd.DataFrame:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        if not DATA_PATH.exists():
            df = generate_demo_data(DATA_PATH)
        else:
            df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])
    numeric_cols = ["lat", "lon", "quantity", "unit_price", "revenue"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["date", "customer_id", "revenue"])


def compute_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    today = df["date"].max().normalize()
    last_30_start = today - pd.Timedelta(days=29)
    prev_30_start = today - pd.Timedelta(days=59)

    base = (
        df.groupby(["customer_id", "customer_name", "customer_size", "lat", "lon"], as_index=False)
        .agg(
            last_order=("date", "max"),
            frequency=("invoice_id", "nunique"),
            monetary=("revenue", "sum"),
            total_quantity=("quantity", "sum"),
        )
    )
    base["recency_days"] = (today - base["last_order"]).dt.days

    last_30 = (
        df[df["date"] >= last_30_start]
        .groupby("customer_id")["revenue"]
        .sum()
        .rename("revenue_last_30")
    )
    prev_30 = (
        df[(df["date"] >= prev_30_start) & (df["date"] < last_30_start)]
        .groupby("customer_id")["revenue"]
        .sum()
        .rename("revenue_prev_30")
    )

    features = base.merge(last_30, on="customer_id", how="left").merge(prev_30, on="customer_id", how="left")
    features[["revenue_last_30", "revenue_prev_30"]] = features[["revenue_last_30", "revenue_prev_30"]].fillna(0.0)
    features["trend_pct"] = np.where(
        features["revenue_prev_30"] > 0,
        (features["revenue_last_30"] - features["revenue_prev_30"]) / features["revenue_prev_30"] * 100,
        0.0,
    )

    recency_norm = features["recency_days"].rank(pct=True)
    decline_norm = (-features["trend_pct"]).rank(pct=True)
    value_norm = features["monetary"].rank(pct=True)
    features["risk_score"] = (0.45 * recency_norm + 0.35 * decline_norm + 0.20 * value_norm) * 100
    features["risk_score"] = features["risk_score"].round(1)

    ml_cols = ["recency_days", "frequency", "monetary", "trend_pct"]
    scaler = StandardScaler()
    x = scaler.fit_transform(features[ml_cols])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init="auto")
    features["cluster_id"] = kmeans.fit_predict(x)

    cluster_summary = features.groupby("cluster_id").agg(
        recency=("recency_days", "mean"),
        monetary=("monetary", "mean"),
        trend=("trend_pct", "mean"),
    )

    labels = {}
    for cluster_id, row in cluster_summary.iterrows():
        if row["recency"] > cluster_summary["recency"].median() and row["trend"] < 0:
            labels[cluster_id] = "zagrożeni odejściem"
        elif row["monetary"] > cluster_summary["monetary"].quantile(0.65):
            labels[cluster_id] = "wysokowartościowi"
        elif row["recency"] < cluster_summary["recency"].median():
            labels[cluster_id] = "aktywni"
        else:
            labels[cluster_id] = "okazjonalni"

    features["segment"] = features["cluster_id"].map(labels)
    return features.sort_values("risk_score", ascending=False)


def product_momentum(df: pd.DataFrame) -> pd.DataFrame:
    today = df["date"].max().normalize()
    last_30_start = today - pd.Timedelta(days=29)
    prev_30_start = today - pd.Timedelta(days=59)

    last = df[df["date"] >= last_30_start].groupby("product_name")["revenue"].sum()
    prev = df[(df["date"] >= prev_30_start) & (df["date"] < last_30_start)].groupby("product_name")["revenue"].sum()

    table = pd.concat([last.rename("revenue_last_30"), prev.rename("revenue_prev_30")], axis=1).fillna(0)
    table["momentum_pct"] = np.where(
        table["revenue_prev_30"] > 0,
        (table["revenue_last_30"] - table["revenue_prev_30"]) / table["revenue_prev_30"] * 100,
        0.0,
    )
    return table.reset_index().sort_values("momentum_pct", ascending=False)


def add_recommendations(df: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    momentum = product_momentum(df)
    top_products = momentum["product_name"].head(5).tolist()

    recommendations = []
    for _, row in customers.iterrows():
        customer_id = row["customer_id"]
        bought_recently = set(
            df[
                (df["customer_id"] == customer_id)
                & (df["date"] >= df["date"].max().normalize() - pd.Timedelta(days=45))
            ]["product_name"].unique()
        )
        candidate = next((p for p in top_products if p not in bought_recently), top_products[0])
        reason = (
            f"Brak świeżego zakupu produktu „{candidate}”, "
            f"ryzyko {row['risk_score']:.1f}/100, trend klienta {row['trend_pct']:.1f}%."
        )
        recommendations.append((customer_id, candidate, reason))

    rec_df = pd.DataFrame(recommendations, columns=["customer_id", "recommended_product", "recommendation_reason"])
    return customers.merge(rec_df, on="customer_id", how="left")


def forecast_sales(df: pd.DataFrame, days: int = 7) -> pd.DataFrame:
    daily = df.groupby("date")["revenue"].sum().sort_index().asfreq("D").fillna(0).reset_index()
    daily["day_index"] = np.arange(len(daily))
    daily["dayofweek"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily["lag_1"] = daily["revenue"].shift(1)
    daily["lag_7"] = daily["revenue"].shift(7)
    daily["rolling_7"] = daily["revenue"].rolling(7).mean()
    train = daily.dropna().copy()

    feature_cols = ["day_index", "dayofweek", "month", "lag_1", "lag_7", "rolling_7"]
    model = RandomForestRegressor(n_estimators=160, random_state=42, min_samples_leaf=3)
    model.fit(train[feature_cols], train["revenue"])

    history = daily.copy()
    forecasts = []
    for step in range(1, days + 1):
        next_date = history["date"].max() + pd.Timedelta(days=1)
        new_row = {
            "date": next_date,
            "day_index": int(history["day_index"].max()) + 1,
            "dayofweek": next_date.dayofweek,
            "month": next_date.month,
            "lag_1": float(history.iloc[-1]["revenue"]),
            "lag_7": float(history.iloc[-7]["revenue"]),
            "rolling_7": float(history.tail(7)["revenue"].mean()),
        }
        pred = float(model.predict(pd.DataFrame([new_row])[feature_cols])[0])
        pred = max(0.0, pred)
        new_row["revenue"] = pred
        history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)
        forecasts.append({"date": next_date, "forecast_revenue": round(pred, 2)})

    return pd.DataFrame(forecasts)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def build_distance_matrix(points: List[dict]) -> List[List[int]]:
    matrix = []
    for a in points:
        row = []
        for b in points:
            km = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])
            row.append(int(km * 1000))
        matrix.append(row)
    return matrix


def nearest_neighbor_route(distance_matrix: List[List[int]]) -> List[int]:
    unvisited = set(range(1, len(distance_matrix)))
    route = [0]
    current = 0
    while unvisited:
        next_node = min(unvisited, key=lambda idx: distance_matrix[current][idx])
        route.append(next_node)
        unvisited.remove(next_node)
        current = next_node
    route.append(0)
    return route


def optimize_route(selected_customers: pd.DataFrame) -> Tuple[List[int], float]:
    points = [
        {
            "name": WAREHOUSE["name"],
            "lat": WAREHOUSE["lat"],
            "lon": WAREHOUSE["lon"],
        }
    ]
    for _, row in selected_customers.iterrows():
        points.append(
            {
                "name": row["customer_name"],
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
            }
        )

    distance_matrix = build_distance_matrix(points)

    manager = pywrapcp.RoutingIndexManager(len(distance_matrix), 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return distance_matrix[from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.seconds = 2

    solution = routing.SolveWithParameters(params)

    if solution is None:
        route = nearest_neighbor_route(distance_matrix)
    else:
        index = routing.Start(0)
        route = []
        while not routing.IsEnd(index):
            route.append(manager.IndexToNode(index))
            index = solution.Value(routing.NextVar(index))
        route.append(manager.IndexToNode(index))

    total_m = 0
    for a, b in zip(route[:-1], route[1:]):
        total_m += distance_matrix[a][b]

    return route, total_m / 1000


def make_rule_based_answer(question: str, customers: pd.DataFrame, forecast: pd.DataFrame, momentum: pd.DataFrame) -> str:
    top = customers.head(5)
    best_product = momentum.iloc[0]
    forecast_sum = forecast["forecast_revenue"].sum()

    return (
        "Najważniejszy wniosek z danych demo:\n\n"
        f"1. Najwyższy priorytet kontaktu ma {top.iloc[0]['customer_name']} "
        f"z wynikiem ryzyka {top.iloc[0]['risk_score']:.1f}/100.\n"
        f"2. Top 5 klientów do kontaktu: {', '.join(top['customer_name'].tolist())}.\n"
        f"3. Produkt z najlepszym momentum to {best_product['product_name']} "
        f"({best_product['momentum_pct']:.1f}% względem poprzednich 30 dni).\n"
        f"4. Prognozowana sprzedaż na kolejne 7 dni wynosi około {forecast_sum:,.0f} zł.\n\n"
        "To jest odpowiedź deterministyczna, bez LLM. Po podłączeniu Ollamy ten sam kontekst można przekazać do lokalnego modelu."
    )


def try_ollama_answer(question: str, context: str) -> str:
    try:
        import ollama

        response = ollama.chat(
            model="gemma3:1b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Jesteś asystentem analitycznym dla przedstawiciela handlowego. "
                        "Odpowiadaj tylko na podstawie przekazanego kontekstu. "
                        "Nie wymyślaj danych. Odpowiadaj po polsku, konkretnie i biznesowo."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Kontekst danych:\n{context}\n\nPytanie użytkownika:\n{question}",
                },
            ],
        )
        return response["message"]["content"]
    except Exception as exc:
        return f"Ollama nie jest dostępna albo model nie został pobrany. Szczegóły: {exc}"


def main() -> None:
    st.set_page_config(page_title="RepPilot AI", page_icon="📊", layout="wide")

    st.title("RepPilot AI")
    st.caption("Mockup asystenta AI dla przedstawiciela handlowego: sprzedaż, ryzyko utraty klienta, rekomendacje i trasa.")

    with st.sidebar:
        st.header("Dane")
        uploaded = st.file_uploader("Wgraj CSV albo użyj danych demo", type=["csv"])
        regenerate = st.button("Wygeneruj od nowa dane demo")
        top_n = st.slider("Liczba klientów w trasie", min_value=3, max_value=12, value=7)
        use_ollama = st.checkbox("Użyj lokalnej Ollamy, jeśli jest dostępna", value=False)

    if regenerate:
        generate_demo_data(DATA_PATH, seed=int(np.random.randint(1, 10_000)))
        st.cache_data.clear()
        st.rerun()

    df = load_data(uploaded)
    customers = compute_customer_features(df)
    customers = add_recommendations(df, customers)
    forecast = forecast_sales(df)
    momentum = product_momentum(df)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Dashboard", "Klienci i rekomendacje", "Trasa", "AI Copilot", "Źródła"]
    )

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sprzedaż łącznie", f"{df['revenue'].sum():,.0f} zł")
        c2.metric("Liczba klientów", df["customer_id"].nunique())
        c3.metric("Liczba produktów", df["product_id"].nunique())
        c4.metric("Średni risk score", f"{customers['risk_score'].mean():.1f}/100")

        daily = df.groupby("date", as_index=False)["revenue"].sum()
        fig = px.line(daily, x="date", y="revenue", title="Sprzedaż dzienna")
        st.plotly_chart(fig, use_container_width=True)

        forecast_fig = px.bar(forecast, x="date", y="forecast_revenue", title="Prognoza sprzedaży na 7 dni")
        st.plotly_chart(forecast_fig, use_container_width=True)

        st.subheader("Produkty z najlepszym momentum")
        st.dataframe(momentum.head(8), use_container_width=True)

    with tab2:
        st.subheader("Ranking klientów do kontaktu")
        view = customers[
            [
                "customer_name",
                "segment",
                "risk_score",
                "recency_days",
                "frequency",
                "monetary",
                "trend_pct",
                "recommended_product",
                "recommendation_reason",
            ]
        ].copy()
        view["monetary"] = view["monetary"].round(2)
        view["trend_pct"] = view["trend_pct"].round(1)
        st.dataframe(view, use_container_width=True)

        segment_counts = customers["segment"].value_counts().reset_index()
        segment_counts.columns = ["segment", "count"]
        seg_fig = px.pie(segment_counts, names="segment", values="count", title="Segmenty klientów")
        st.plotly_chart(seg_fig, use_container_width=True)

    with tab3:
        st.subheader("Optymalizacja trasy przedstawiciela")
        selected = customers.head(top_n).reset_index(drop=True)
        route, distance_km = optimize_route(selected)

        points = [{"customer_name": WAREHOUSE["name"], "lat": WAREHOUSE["lat"], "lon": WAREHOUSE["lon"]}]
        points.extend(
            selected[["customer_name", "lat", "lon"]].to_dict(orient="records")
        )

        route_rows = []
        for order, node_idx in enumerate(route):
            point = points[node_idx]
            route_rows.append(
                {
                    "kolejność": order,
                    "miejsce": point["customer_name"],
                    "lat": point["lat"],
                    "lon": point["lon"],
                }
            )
        route_df = pd.DataFrame(route_rows)
        st.metric("Długość zoptymalizowanej trasy", f"{distance_km:.1f} km")
        st.dataframe(route_df, use_container_width=True)

        if folium is not None and st_folium is not None:
            m = folium.Map(location=[WAREHOUSE["lat"], WAREHOUSE["lon"]], zoom_start=11)
            route_coords = []
            for row in route_rows:
                route_coords.append([row["lat"], row["lon"]])
                folium.Marker(
                    [row["lat"], row["lon"]],
                    tooltip=f"{row['kolejność']}. {row['miejsce']}",
                ).add_to(m)
            folium.PolyLine(route_coords, weight=4).add_to(m)
            st_folium(m, width=None, height=520)
        else:
            st.warning("Mapa wymaga pakietów folium i streamlit-folium.")

    with tab4:
        st.subheader("AI Copilot")
        default_question = "Których klientów powinienem odwiedzić jutro i dlaczego?"
        question = st.text_area("Pytanie do asystenta", value=default_question, height=90)

        top_context = customers.head(7)[
            ["customer_name", "risk_score", "segment", "trend_pct", "recency_days", "recommended_product"]
        ].to_string(index=False)
        product_context = momentum.head(5).to_string(index=False)
        forecast_context = forecast.to_string(index=False)

        context = (
            f"Top klienci do kontaktu:\n{top_context}\n\n"
            f"Momentum produktów:\n{product_context}\n\n"
            f"Prognoza sprzedaży:\n{forecast_context}"
        )

        if st.button("Odpowiedz"):
            if use_ollama:
                answer = try_ollama_answer(question, context)
                if answer.startswith("Ollama nie jest dostępna"):
                    st.warning(answer)
                    st.markdown(make_rule_based_answer(question, customers, forecast, momentum))
                else:
                    st.markdown(answer)
            else:
                st.markdown(make_rule_based_answer(question, customers, forecast, momentum))

        with st.expander("Kontekst przekazywany do asystenta"):
            st.code(context)

    with tab5:
        st.subheader("Źródła i założenia mockupu")
        st.markdown(
            """
            **Dane:** aplikacja domyślnie używa syntetycznego pliku `data/demo_sales.csv`.
            Struktura danych jest inspirowana publicznym problemem sprzedażowym typu Online Retail:
            transakcje, klient, produkt, ilość, cena, data i przychód.

            **Modele/analityka w MVP:**
            - segmentacja klientów: RFM + KMeans,
            - ranking kontaktu: recency, trend sprzedaży i wartość klienta,
            - prognoza sprzedaży: RandomForestRegressor,
            - trasa: rozwiązanie TSP/VRP z OR-Tools,
            - copilot: wersja deterministyczna albo opcjonalnie lokalna Ollama.

            **Ograniczenia:** to mockup, nie system produkcyjny. Dane są demo, a rekomendacje służą do pokazania mechaniki rozwiązania.
            """
        )


if __name__ == "__main__":
    main()

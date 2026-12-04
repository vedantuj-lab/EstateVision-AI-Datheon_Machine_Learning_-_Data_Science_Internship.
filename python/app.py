"""
EstateVision AI — Streamlit Analytics & Valuation App
Run via: streamlit run python/app.py
"""

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import shap
import streamlit as st

from ml_pipeline import (
    engineer_features,
    load_prepared_california_dataset,
    train_and_benchmark_models,
)

st.set_page_config(
    page_title="EstateVision AI — Real Estate Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #FAFAF8; color: #0F172A; }
      h1, h2, h3 { color: #0F172A; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("EstateVision AI — Real Estate Intelligence & Valuation Platform")
st.caption("California Housing Dataset · OLS, Ridge & Lasso Regression · GridSearchCV · SHAP Explainability")

with st.spinner("Loading California Housing census dataset and training models..."):
    df = load_prepared_california_dataset()
    include_eng = st.sidebar.checkbox("Include 6 Engineered Features", value=True)
    bundle = train_and_benchmark_models(df, include_engineered=include_eng)

tab_analytics, tab_models, tab_shap, tab_map, tab_studio = st.tabs(
    ["Data Analytics", "Model Training Lab", "SHAP Explainability", "California Market Map", "Prediction Studio"]
)

with tab_analytics:
    st.subheader("Dataset Overview & Correlation Matrix")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Census Records", f"{len(df):,}")
    c2.metric("Active Features", len(bundle["feature_cols"]))
    c3.metric("Champion Model", bundle["champion_name"])
    c4.metric("Best R²", f"{bundle['leaderboard'].loc[0, 'R2']:.4f}")

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df[bundle["feature_cols"] + ["MedHouseValUSD"]].corr(), cmap="Teal", center=0, ax=ax)
    st.pyplot(fig)

with tab_models:
    st.subheader("Model Ranking Leaderboard (GridSearchCV)")
    st.dataframe(bundle["leaderboard"], use_container_width=True)

    champion = bundle["models"][bundle["champion_name"]]
    preds = champion.predict(bundle["X_test_scaled"])
    fig_scatter = px.scatter(
        x=bundle["y_test"],
        y=preds,
        labels={"x": "Actual Price ($)", "y": "Predicted Price ($)"},
        title=f"Actual vs Predicted ({bundle['champion_name']})",
        color_discrete_sequence=["#14B8A6"],
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab_shap:
    st.subheader("SHAP Feature Attribution")
    fig_shap, _ = plt.subplots(figsize=(9, 5))
    shap.summary_plot(bundle["shap_values"], bundle["X_test_scaled"], show=False)
    st.pyplot(fig_shap)

with tab_map:
    st.subheader("California Housing Spatial Heatmap")
    fig_map = px.scatter_mapbox(
        df.sample(min(2500, len(df)), random_state=42),
        lat="Latitude",
        lon="Longitude",
        color="MedHouseValUSD",
        size="MedInc",
        color_continuous_scale=["#64748B", "#F59E0B", "#14B8A6"],
        mapbox_style="carto-positron",
        zoom=4.8,
        height=540,
    )
    st.plotly_chart(fig_map, use_container_width=True)

with tab_studio:
    st.subheader("Live Prediction Studio")
    col1, col2 = st.columns(2)
    med_inc = col1.slider("Median Income ($10k)", 0.5, 15.0, 8.1)
    house_age = col2.slider("House Age (years)", 1, 52, 34)
    tot_rooms = col1.number_input("Total Rooms", 200, 15000, 2980)
    tot_beds = col2.number_input("Total Bedrooms", 50, 4000, 560)
    pop = col1.number_input("Population", 100, 10000, 1180)
    hh = col2.number_input("Households", 40, 4000, 485)
    lat = col1.slider("Latitude", 32.55, 41.95, 37.78)
    lng = col2.slider("Longitude", -124.3, -114.3, -122.42)

    row_df = engineer_features(
        pd.DataFrame(
            [
                {
                    "MedInc": med_inc,
                    "HouseAge": house_age,
                    "TotalRooms": tot_rooms,
                    "TotalBedrooms": tot_beds,
                    "Population": pop,
                    "Households": hh,
                    "Latitude": lat,
                    "Longitude": lng,
                }
            ]
        )
    )
    scaled_row = bundle["scaler"].transform(row_df[bundle["feature_cols"]])
    est = bundle["models"][bundle["champion_name"]]
    pred_usd = float(est.predict(scaled_row)[0])

    st.metric("Predicted Property Value", f"${pred_usd:,.0f}")
    st.write("Engineered Features:", row_df[["RoomsPerHousehold", "BedroomsRatio", "LuxuryScore", "LocationWealthIndex"]])

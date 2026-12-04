"""
EstateVision AI — California Housing ML & SHAP Pipeline
Implements preprocessing, 6 engineered features, OLS/Ridge/Lasso training with GridSearchCV,
and LinearExplainer SHAP explanations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.datasets import fetch_california_housing
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler


def compute_location_wealth_index(lat: np.ndarray, lng: np.ndarray, med_inc: np.ndarray) -> np.ndarray:
    sf_dist = np.hypot((lat - 37.77) * 111.0, (lng + 122.42) * 88.0)
    sv_dist = np.hypot((lat - 37.42) * 111.0, (lng + 122.14) * 88.0)
    la_dist = np.hypot((lat - 34.02) * 111.0, (lng + 118.49) * 92.0)
    sd_dist = np.hypot((lat - 33.20) * 111.0, (lng + 117.38) * 92.0)

    min_hub_km = np.minimum.reduce([sf_dist, sv_dist, la_dist, sd_dist])
    proximity_factor = np.exp(-min_hub_km / 78.0)
    coastal_index = np.clip((-lng - 117.0) / 7.5, 0.0, 1.0)
    income_norm = np.clip(med_inc / 12.0, 0.0, 1.0)

    return np.round(proximity_factor * 62.0 + coastal_index * 18.0 + income_norm * 20.0, 2)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    safe_hh = np.maximum(1.0, out["Households"].to_numpy())
    safe_rooms = np.maximum(1.0, out["TotalRooms"].to_numpy())

    out["RoomsPerHousehold"] = np.clip(out["TotalRooms"] / safe_hh, 1.4, 14.0)
    out["BedroomsRatio"] = np.clip(out["TotalBedrooms"] / safe_rooms, 0.08, 0.55)
    out["PopulationPerHousehold"] = np.clip(out["Population"] / safe_hh, 1.1, 7.5)
    out["IncomePerRoom"] = np.clip(out["MedInc"] / out["RoomsPerHousehold"], 0.15, 4.5)
    out["LocationWealthIndex"] = compute_location_wealth_index(
        out["Latitude"].to_numpy(),
        out["Longitude"].to_numpy(),
        out["MedInc"].to_numpy(),
    )

    out["LuxuryScore"] = np.clip(
        np.clip(out["MedInc"] / 10.0, 0.0, 1.2) * 42.0
        + np.clip((out["RoomsPerHousehold"] - 3.0) / 5.5, 0.0, 1.0) * 24.0
        + np.clip((0.32 - out["BedroomsRatio"]) / 0.18, 0.0, 1.0) * 14.0
        + (out["LocationWealthIndex"] / 100.0) * 20.0,
        8.0,
        99.5,
    )
    return out


def load_prepared_california_dataset() -> pd.DataFrame:
    raw = fetch_california_housing(as_frame=True)
    frame = raw.frame.copy()

    # Convert average ratios into block totals for full 8-feature parity
    frame["Households"] = np.maximum(1.0, np.round(frame["Population"] / np.maximum(1.0, frame["AveOccup"])))
    frame["TotalRooms"] = np.round(frame["AveRooms"] * frame["Households"])
    frame["TotalBedrooms"] = np.round(frame["AveBedrms"] * frame["Households"])
    frame["MedHouseValUSD"] = frame["MedHouseVal"] * 100_000.0

    cols = [
        "MedInc",
        "HouseAge",
        "TotalRooms",
        "TotalBedrooms",
        "Population",
        "Households",
        "Latitude",
        "Longitude",
        "MedHouseValUSD",
    ]
    df = frame[cols].copy()

    # Median imputation check
    imputer = SimpleImputer(strategy="median")
    df[["TotalBedrooms"]] = imputer.fit_transform(df[["TotalBedrooms"]])
    return engineer_features(df)


def train_and_benchmark_models(df: pd.DataFrame, include_engineered: bool = True) -> dict:
    raw_cols = [
        "MedInc",
        "HouseAge",
        "TotalRooms",
        "TotalBedrooms",
        "Population",
        "Households",
        "Latitude",
        "Longitude",
    ]
    eng_cols = [
        "RoomsPerHousehold",
        "BedroomsRatio",
        "PopulationPerHousehold",
        "IncomePerRoom",
        "LuxuryScore",
        "LocationWealthIndex",
    ]
    feature_cols = raw_cols + eng_cols if include_engineered else raw_cols

    X = df[feature_cols]
    y = df["MedHouseValUSD"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols, index=X_test.index)

    alpha_grid = {"alpha": [0.01, 0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 75.0, 120.0]}

    ols = LinearRegression().fit(X_train_scaled, y_train)
    ridge_cv = GridSearchCV(Ridge(), alpha_grid, cv=5, scoring="neg_root_mean_squared_error").fit(
        X_train_scaled, y_train
    )
    lasso_cv = GridSearchCV(
        Lasso(max_iter=5000), alpha_grid, cv=5, scoring="neg_root_mean_squared_error"
    ).fit(X_train_scaled, y_train)

    models = {
        "OLS": ols,
        "Ridge": ridge_cv.best_estimator_,
        "Lasso": lasso_cv.best_estimator_,
    }

    metrics = []
    for name, est in models.items():
        preds = est.predict(X_test_scaled)
        metrics.append(
            {
                "Model": name,
                "Alpha": getattr(est, "alpha", 0.0),
                "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
                "MAE": float(mean_absolute_error(y_test, preds)),
                "R2": float(r2_score(y_test, preds)),
            }
        )

    leaderboard = pd.DataFrame(metrics).sort_values("RMSE").reset_index(drop=True)
    champion_name = leaderboard.loc[0, "Model"]
    champion = models[champion_name]

    explainer = shap.LinearExplainer(champion, X_train_scaled)
    shap_values = explainer(X_test_scaled)

    return {
        "feature_cols": feature_cols,
        "scaler": scaler,
        "models": models,
        "leaderboard": leaderboard,
        "ridge_cv": ridge_cv,
        "lasso_cv": lasso_cv,
        "X_test_scaled": X_test_scaled,
        "y_test": y_test,
        "shap_values": shap_values,
        "champion_name": champion_name,
    }

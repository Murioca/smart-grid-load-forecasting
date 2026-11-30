import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from generate_dataset import create_sample_load_dataset


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extrai atributos temporais e defasagens (lags) para previsão de séries temporais."""
    data = df.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data = data.sort_values("timestamp").reset_index(drop=True)

    data["hour"] = data["timestamp"].dt.hour
    data["day_of_week"] = data["timestamp"].dt.dayofweek
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    # Codificação cíclica da hora do dia
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24.0)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24.0)

    # Lags históricos e média móvel
    data["lag_1h"] = data["load_kw"].shift(1)
    data["lag_24h"] = data["load_kw"].shift(24)
    data["rolling_mean_24h"] = data["load_kw"].shift(1).rolling(window=24).mean()

    return data.dropna().reset_index(drop=True)


def evaluate_models(data_path: str = "data/sample_load_data.csv") -> None:
    if not os.path.exists(data_path):
        create_sample_load_dataset(data_path)

    raw_df = pd.read_csv(data_path)
    df = build_features(raw_df)

    feature_cols = [
        "temperature_c",
        "day_of_week",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "lag_1h",
        "lag_24h",
        "rolling_mean_24h",
    ]
    target_col = "load_kw"

    # Divisão temporal (80% treino, 20% teste sem embaralhamento)
    split_idx = int(len(df) * 0.8)
    X_train, X_test = df[feature_cols].iloc[:split_idx], df[feature_cols].iloc[split_idx:]
    y_train, y_test = df[target_col].iloc[:split_idx], df[target_col].iloc[split_idx:]

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, random_state=42),
    }

    print("=== Resultados da Previsão de Carga Elétrica ===")
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        print(f"{name:18s} | MAE: {mae:6.2f} kW | RMSE: {rmse:6.2f} kW | R²: {r2:.4f}")


if __name__ == "__main__":
    evaluate_models()

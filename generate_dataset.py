import os
import numpy as np
import pandas as pd


def create_sample_load_dataset(output_path: str = "data/sample_load_data.csv", days: int = 90) -> None:
    """Gera uma série temporal horária realista de carga elétrica (kW) e temperatura (°C)."""
    np.random.seed(42)
    timestamps = pd.date_range(start="2026-01-01 00:00:00", periods=days * 24, freq="h")

    hour = timestamps.hour.values
    dayofweek = timestamps.dayofweek.values

    # Padrão diário com pico comercial/residencial e queda no fim de semana
    daily_profile = 120 + 45 * np.sin((hour - 8) * np.pi / 12) + 25 * np.exp(-((hour - 19) ** 2) / 8)
    weekend_factor = np.where(dayofweek >= 5, 0.82, 1.0)
    temperature = 27 + 5 * np.sin((hour - 9) * np.pi / 12) + np.random.normal(0, 1.2, size=len(timestamps))
    noise = np.random.normal(0, 4.5, size=len(timestamps))

    load_kw = np.maximum(30.0, (daily_profile + 1.8 * (temperature - 25)) * weekend_factor + noise)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "temperature_c": np.round(temperature, 2),
        "load_kw": np.round(load_kw, 2),
    })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset salvo em {output_path} ({len(df)} registros).")


if __name__ == "__main__":
    create_sample_load_dataset()

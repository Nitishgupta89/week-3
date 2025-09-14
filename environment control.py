import os
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
import joblib

# For LSTM (time-series)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

sns.set(style="whitegrid")

def generate_sample_data(n_days: int = 365, freq: str = "D") -> pd.DataFrame:
    
    rng = pd.date_range(end=pd.Timestamp.today(), periods=n_days, freq=freq)
    np.random.seed(42)
    # base seasonal pattern + noise
    t = np.arange(len(rng))
    pm25 = 20 + 15 * np.sin(2 * np.pi * t / 365) + np.random.randn(len(rng)) * 8
    pm10 = 30 + 20 * np.sin(2 * np.pi * t / 365 + 0.5) + np.random.randn(len(rng)) * 10
    no2 = 25 + 10 * np.sin(2 * np.pi * t / 180) + np.random.randn(len(rng)) * 6
    so2 = 8 + 3 * np.sin(2 * np.pi * t / 200) + np.random.randn(len(rng)) * 2
    co = 0.7 + 0.3 * np.sin(2 * np.pi * t / 90) + np.random.randn(len(rng)) * 0.2
    o3 = 10 + 7 * np.sin(2 * np.pi * t / 120) + np.random.randn(len(rng)) * 5

    df = pd.DataFrame({
        "datetime": rng,
        "PM2.5": np.clip(pm25, 1, None),
        "PM10": np.clip(pm10, 1, None),
        "NO2": np.clip(no2, 0.1, None),
        "SO2": np.clip(so2, 0.1, None),
        "CO": np.clip(co, 0.01, None),
        "O3": np.clip(o3, 0.1, None),
    })
    return df

def compute_aqi_proxy(df: pd.DataFrame, pollutants=None) -> pd.Series:
   
    if pollutants is None:
        pollutants = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
    scaled = {}
    for p in pollutants:
        if p not in df.columns:
            raise ValueError(f"Expected pollutant column '{p}' not in dataframe")
        q99 = max(df[p].quantile(0.99), df[p].max(), 1e-3)
        scaled[p] = df[p] / q99
    scaled_df = pd.DataFrame(scaled)
    # weights (give higher weight to PM2.5, PM10)
    weights = {
        "PM2.5": 0.30,
        "PM10": 0.25,
        "NO2": 0.15,
        "SO2": 0.05,
        "CO": 0.10,
        "O3": 0.15
    }
    w = np.array([weights[p] for p in pollutants])
    comp = scaled_df.values.dot(w)
    # scale to 0-500
    comp_scaled = np.interp(comp, (comp.min(), comp.max()), (0, 500))
    return pd.Series(comp_scaled, index=df.index, name="AQI_proxy")

def aqi_category(aqi_values: pd.Series) -> pd.Series:
    cats = []
    for v in aqi_values:
        if v <= 50:
            cats.append("Good")
        elif v <= 100:
            cats.append("Moderate")
        elif v <= 200:
            cats.append("UnhealthyS")
        elif v <= 300:
            cats.append("Unhealthy")
        elif v <= 400:
            cats.append("VeryUnhealthy")
        else:
            cats.append("Hazardous")
    return pd.Series(cats, index=aqi_values.index, name="AQI_Category")


def load_data(csv_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load dataset if csv_path provided; otherwise generate synthetic dataset.
    Expects datetime column if present; will convert to pandas datetime.
    """
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # common column names normalization
        if "date" in df.columns and "datetime" not in df.columns:
            df = df.rename(columns={"date": "datetime"})
        if "timestamp" in df.columns and "datetime" not in df.columns:
            df = df.rename(columns={"timestamp": "datetime"})
        if "Datetime" in df.columns and "datetime" not in df.columns:
            df = df.rename(columns={"Datetime": "datetime"})
        if "datetime" in df.columns:
            df["datetime"] = pd.to_datetime(df["datetime"])
        return df
    else:
        print("CSV not found or not provided. Generating synthetic sample dataset for demo.")
        return generate_sample_data(n_days=365, freq="D")

def preprocess(df: pd.DataFrame, target_column: Optional[str] = None) -> Tuple[pd.DataFrame, pd.Series]:
    
    
    df = df.copy()
    if "datetime" not in df.columns:
        # create date range if none
        df["datetime"] = pd.date_range(end=pd.Timestamp.today(), periods=len(df))
    df = df.sort_values("datetime").reset_index(drop=True)

    # Fill missing pollutant columns with small values if missing (not ideal but safe for demo)
    expected_pollutants = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
    for p in expected_pollutants:
        if p not in df.columns:
            df[p] = np.nan

    # Fill missing values sensibly
    df[expected_pollutants] = df[expected_pollutants].fillna(method="ffill").fillna(method="bfill").fillna(df.mean())

    # If AQI present, use it, else compute proxy
    if target_column and target_column in df.columns:
        df["AQI"] = df[target_column]
    elif "AQI" in df.columns:
        df["AQI"] = df["AQI"]
    else:
        df["AQI"] = compute_aqi_proxy(df, pollutants=expected_pollutants)

    # Create category label
    df["AQI_Category"] = aqi_category(df["AQI"])

    # Feature engineering: hour/day/month cyclical features (if datetime has time)
    df["hour"] = df["datetime"].dt.hour
    df["dayofweek"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month
    # cyclical transform
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Feature set
    features = expected_pollutants + ["hour_sin", "hour_cos", "month_sin", "month_cos", "dayofweek"]
    X = df[features].copy()
    y = df["AQI"].copy()

    return X, y, df

def train_regression_model(X: pd.DataFrame, y: pd.Series, save_path: Optional[str] = "rf_regressor.joblib"):
   
    # simple train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

    # scale numeric features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    rfr = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rfr.fit(X_train_scaled, y_train)

    # evaluation
    y_pred = rfr.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("Regression model evaluation:")
    print(f"MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}")

    # Save pipeline (scaler + model)
    joblib.dump({"model": rfr, "scaler": scaler}, save_path)
    print(f"Regression model saved to {save_path}")

    return {"model": rfr, "scaler": scaler, "X_test": X_test, "y_test": y_test, "y_pred": y_pred}

def train_classification_model(X: pd.DataFrame, y_categories: pd.Series, save_path: Optional[str] = "rf_classifier.joblib"):
    """
    Train RandomForestClassifier to predict AQI category
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y_categories, test_size=0.2, random_state=42, shuffle=False)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    rfc = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    rfc.fit(X_train_scaled, y_train)

    y_pred = rfc.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print("Classification model evaluation:")
    print(f"Accuracy: {acc:.3f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred))

    joblib.dump({"model": rfc, "scaler": scaler}, save_path)
    print(f"Classification model saved to {save_path}")

    return {"model": rfc, "scaler": scaler, "X_test": X_test, "y_test": y_test, "y_pred": y_pred}


def create_lstm_dataset(series: np.ndarray, n_steps: int = 14) -> Tuple[np.ndarray, np.ndarray]:
   
    X, y = [], []
    for i in range(len(series) - n_steps):
        X.append(series[i:i+n_steps])
        y.append(series[i + n_steps])
    return np.array(X), np.array(y)

def train_lstm_forecast(aqi_series: pd.Series, n_steps: int = 14, epochs: int = 50, save_path: str = "lstm_aqi.h5"):
   
    # normalize series
    series = aqi_series.values.reshape(-1, 1)
    scaler = StandardScaler()
    series_scaled = scaler.fit_transform(series).flatten()

    X, y = create_lstm_dataset(series_scaled, n_steps=n_steps)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # reshape for LSTM -> [samples, timesteps, features]
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    model = Sequential([
        LSTM(64, input_shape=(n_steps, 1), return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    es = EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)

    history = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=epochs, batch_size=16, callbacks=[es], verbose=1)

    # evaluate
    preds = model.predict(X_test).flatten()
    # inverse scale
    preds_inv = scaler.inverse_transform(preds.reshape(-1, 1)).flatten()
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    mae = mean_absolute_error(y_test_inv, preds_inv)
    rmse = np.sqrt(mean_squared_error(y_test_inv, preds_inv))
    print(f"LSTM forecast MAE: {mae:.3f}, RMSE: {rmse:.3f}")

    model.save(save_path)
    joblib.dump({"scaler": scaler, "n_steps": n_steps}, save_path + ".meta.joblib")
    print(f"LSTM model saved to {save_path}")

    return {"model": model, "history": history, "preds": preds_inv, "y_test": y_test_inv}


def plot_pred_vs_actual(y_test, y_pred, title="Predicted vs Actual AQI"):
    plt.figure(figsize=(10,5))
    plt.plot(y_test.values if hasattr(y_test, "values") else y_test, label="Actual", marker='o')
    plt.plot(y_pred, label="Predicted", marker='x')
    plt.legend()
    plt.title(title)
    plt.ylabel("AQI")
    plt.xlabel("Sample index")
    plt.show()

def plot_confusion(y_true, y_pred, labels=None, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(7,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.show()


def run_pipeline(csv_path: Optional[str] = None, do_lstm: bool = True):
    df_raw = load_data(csv_path=csv_path)
    X, y, df = preprocess(df_raw)

    print("Data sample:")
    display_df = df.head().copy()
    print(display_df.to_string(index=False))

    # Train regression
    reg_res = train_regression_model(X, y, save_path="rf_regressor.joblib")
    plot_pred_vs_actual(reg_res["y_test"], reg_res["y_pred"], title="RandomForest Regression: Predicted vs Actual AQI")

    # Train classification (use categories)
    categories = aqi_category(y)
    class_res = train_classification_model(X, categories, save_path="rf_classifier.joblib")
    labels = sorted(categories.unique(), key=lambda s: ["Good","Moderate","UnhealthyS","Unhealthy","VeryUnhealthy","Hazardous"].index(s))
    plot_confusion(class_res["y_test"], class_res["y_pred"], labels=labels, title="RandomForest Classification Confusion Matrix")

    # Optional LSTM forecast
    lstm_res = None
    if do_lstm:
        print("Training LSTM time-series forecast (this can take a while)...")
        lstm_res = train_lstm_forecast(df["AQI"], n_steps=14, epochs=50, save_path="lstm_aqi.h5")
        # plot a snippet of predictions vs actual
        plt.figure(figsize=(10,4))
        plt.plot(lstm_res["y_test"], label="Actual")
        plt.plot(lstm_res["preds"], label="Predicted")
        plt.title("LSTM: Forecasted vs Actual AQI (test set)")
        plt.legend()
        plt.show()

    print("Pipeline finished.")
    return {"df": df, "regression": reg_res, "classification": class_res, "lstm": lstm_res}


if __name__ == "__main__":
  
    results = run_pipeline(csv_path="environmental_data.csv", do_lstm=False)  

  
    model_pkg = joblib.load("rf_regressor.joblib")
    model = model_pkg["model"]
    scaler = model_pkg["scaler"]
    # new_sample is a dictionary with pollutant values
    new_sample = {"PM2.5": 120, "PM10": 200, "NO2": 40, "SO2": 12, "CO": 1.2, "O3": 30,
                  "hour_sin": np.sin(2*np.pi*14/24), "hour_cos": np.cos(2*np.pi*14/24),
                  "month_sin": np.sin(2*np.pi*8/12), "month_cos": np.cos(2*np.pi*8/12),
                  "dayofweek": 2}
    feature_order = ["PM2.5","PM10","NO2","SO2","CO","O3","hour_sin","hour_cos","month_sin","month_cos","dayofweek"]
    x_new = np.array([new_sample[k] for k in feature_order]).reshape(1, -1)
    x_new_scaled = scaler.transform(x_new)
    pred_aqi = model.predict(x_new_scaled)[0]
    print(f"Sample predicted AQI: {pred_aqi:.2f}")



import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
import streamlit as st
import matplotlib.pyplot as plt

def get_available_models():
    return [
        "Linear Regression",
        "Random Forest",
        "Gradient Boosting",
        "Support Vector Machine (SVR)",
        "Decision Tree",
        "K-Nearest Neighbors (KNN)"
    ]

def predict_future_trends(df, target_col, time_col=None, model_type="Linear Regression"):
    try:
        if time_col and pd.api.types.is_datetime64_any_dtype(df[time_col]):
            df_sorted = df.sort_values(time_col)
            X = np.arange(len(df_sorted)).reshape(-1, 1)
            y = df_sorted[target_col].fillna(0).values
        else:
            # Use index if no valid time column
            X = np.arange(len(df)).reshape(-1, 1)
            y = df[target_col].fillna(0).values
            
        if len(df) < 5:
            return "Not enough data points for reliable prediction (minimum 5 required)."
            
        # Select and initialize model
        if model_type == "Linear Regression":
            model = LinearRegression()
        elif model_type == "Random Forest":
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        elif model_type == "Gradient Boosting":
            model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        elif model_type == "Support Vector Machine (SVR)":
            model = SVR(kernel='rbf')
        elif model_type == "Decision Tree":
            model = DecisionTreeRegressor(random_state=42)
        elif model_type == "K-Nearest Neighbors (KNN)":
            model = KNeighborsRegressor(n_neighbors=min(5, len(df)-1))
        else:
            model = LinearRegression()
            
        # Train model
        model.fit(X, y)
        
        # Predict next 5 steps
        steps_ahead = 5
        future_X = np.arange(len(df), len(df) + steps_ahead).reshape(-1, 1)
        predictions = model.predict(future_X)
        
        # Plot the historical data and prediction trend
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(X, y, label="Historical Data", color='blue')
        ax.plot(future_X, predictions, color='red', linestyle='--', label=f"Predicted Trend ({model_type})")
        ax.set_title(f"Future Trend Prediction for {target_col} using {model_type}")
        ax.set_xlabel("Time / Sequence")
        ax.set_ylabel(target_col)
        ax.legend()
        st.pyplot(fig)
        
        # Interpret the trend
        trend_diff = predictions[-1] - predictions[0]
        if trend_diff > 0:
            return f"📈 The **{model_type}** model predicts an **upward trend** in '{target_col}' over the next {steps_ahead} periods."
        elif trend_diff < 0:
            return f"📉 The **{model_type}** model predicts a **downward trend** in '{target_col}' over the next {steps_ahead} periods."
        else:
            return f"➖ The **{model_type}** model predicts a **stable trend** in '{target_col}'."
            
    except Exception as e:
        return f"An error occurred during prediction: {str(e)}"

# Smart Energy Consumption & Demand Prediction Platform

## Project Overview

The **Smart Energy Consumption & Demand Prediction Platform** is a machine learning-based application designed to analyze historical energy consumption patterns and predict power demand.

The project uses time-series forecasting techniques and machine learning models to understand consumption trends, identify patterns, and support better energy demand planning. An interactive Streamlit dashboard is developed to visualize the analysis, forecasts, and model performance.

## Objectives

- Analyze historical energy consumption patterns.
- Clean and preprocess hourly energy data.
- Perform Exploratory Data Analysis (EDA).
- Create meaningful time-based features.
- Develop and compare forecasting models.
- Visualize consumption trends and predictions through an interactive dashboard.

## Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** Scikit-learn, XGBoost
- **Time-Series Forecasting:** ARIMA
- **Deep Learning:** TensorFlow, Keras (LSTM)
- **Dashboard:** Streamlit

## Project Workflow

1. **Data Collection:** Load historical hourly energy consumption data.
2. **Data Preprocessing:** Handle missing values, filter incomplete records, and prepare the dataset.
3. **Exploratory Data Analysis:** Identify hourly, daily, monthly, and weekly consumption patterns.
4. **Feature Engineering:** Create calendar, cyclical, lag, and rolling features.
5. **Data Splitting:** Use chronological train-test splitting to preserve the time-series order.
6. **Model Development:** Train ARIMA, XGBoost, and LSTM models.
7. **Model Evaluation:** Compare model performance using MAE, RMSE, and R² where applicable.
8. **Dashboard Development:** Build an interactive Streamlit application for visualization and analysis.

## Feature Engineering

The following features were created to improve the model's understanding of temporal patterns:

- **Calendar Features:** Hour, day, month, and day of the week.
- **Cyclical Features:** Sine and cosine transformations to represent repeating time patterns.
- **Lag Features:** Previous consumption values such as lag_1, lag_24, lag_48, and lag_168.
- **Rolling Features:** 24-hour and 168-hour rolling averages to capture daily and weekly consumption trends.

## Machine Learning Models

| Model | Description |
|---|---|
| ARIMA | Statistical time-series forecasting model |
| XGBoost | Gradient-boosted decision tree model using engineered features |
| LSTM | Deep learning model designed to learn sequential patterns |

## Model Evaluation

Models are evaluated using:

- **MAE:** Measures the average absolute prediction error.
- **RMSE:** Measures prediction error while penalizing larger errors.
- **R² Score:** Measures how much variation in the target is explained by the model.

The saved evaluation results show that XGBoost achieved the lowest MAE and RMSE among the evaluated models.

## Streamlit Dashboard

The application includes the following sections:

- **Home:** Overview and key energy consumption indicators.
- **Consumption Analysis:** Explore consumption using date, weekday, and weekend filters.
- **Forecasting:** View saved prediction results from different forecasting models.
- **Model Comparison:** Compare model evaluation metrics.
- **Energy Insights:** Explore hourly, weekly, and monthly consumption patterns.

## Project Structure

```text
energy-demand-forecasting/
│
├── app/
│   └── streamlit_app.py
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── forecasting.py
│   └── evaluation.py
│
├── data/
│   └── processed/
│       ├── hourly_energy_consumption.csv
│       ├── train_data.csv
│       ├── test_data.csv
│       ├── engineered_energy_features.csv
│       └── model_comparison.csv
│
├── models/
│   ├── xgboost_energy_model.json
│   └── lstm_energy_model.keras
│
├── notebooks/
│
└── README.md
```

*Note: The structure above represents the main project files. Additional datasets, model files, and evaluation outputs may also be present.*

## Installation and Setup

**1. Clone the repository**

```bash
git clone <your-repository-url>
```

**2. Navigate to the project directory**

```bash
cd energy-demand-forecasting
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app/streamlit_app.py
```

The dashboard will open in your browser.

## Key Learnings

- Working with time-series energy consumption data.
- Data cleaning and exploratory data analysis.
- Feature engineering for temporal datasets.
- Building machine learning and deep learning forecasting models.
- Evaluating and comparing predictive performance.
- Developing interactive dashboards using Streamlit.

## Future Enhancements

- Integrate live energy consumption data.
- Implement real-time demand forecasting.
- Add automated model retraining.
- Develop advanced anomaly detection.
- Improve forecasting accuracy through hyperparameter tuning.

## Model Files

The ARIMA model is hosted externally due to
GitHub's 25 MB browser upload limit.

[Download ARIMA Model](https://drive.google.com/file/d/1PUJF3uCWPbQcCIyYY3h2uU7zGDeuaPYl/view?usp=sharing)

## Conclusion

This project demonstrates an end-to-end machine learning workflow, from data preprocessing and exploratory analysis to feature engineering, model development, evaluation, and interactive dashboard deployment. It provides insights into historical energy consumption patterns and supports data-driven demand prediction.
---

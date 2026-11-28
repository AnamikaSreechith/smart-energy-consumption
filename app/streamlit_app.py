import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="Energy Analytics", page_icon="⚡", layout="wide")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

# --------------------------- THEME ---------------------------
st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: #081411; color: #F2F5F3; }
[data-testid="stHeader"] { background: rgba(8,20,17,.96); }
.block-container { max-width: 1450px; padding-top: 2rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #0D1E1A; border-right: 1px solid #203A34; }
[data-testid="stSidebar"] * { color: #EAF2EF; }
h1,h2,h3,h4 { color: #F4F7F5 !important; letter-spacing: -.3px; }
p, label, .stCaption { color: #B8C9C2; }
[data-testid="stMetric"] { background:#10231F; border:1px solid #24423A; padding:18px; border-radius:14px; }
[data-testid="stMetricLabel"] { color:#B8C9C2 !important; }
[data-testid="stMetricValue"] { color:#F5A43A !important; }
div.stButton > button, div.stDownloadButton > button { background:#F5A43A; color:#101713; border:0; border-radius:9px; font-weight:700; }
div.stButton > button:hover, div.stDownloadButton > button:hover { background:#FFC16A; color:#101713; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div { background:#142923; border-color:#315148; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid #29463E; border-radius:10px; }
hr { border-color:#29463E; }
.hero { background:linear-gradient(120deg,#102A23,#153C35); border:1px solid #2B5B4E; border-radius:20px; padding:34px 38px; margin-bottom:24px; }
.hero-kicker { color:#F5A43A; font-weight:800; letter-spacing:2px; font-size:13px; }
.hero-title { color:#F5F7F5; font-size:38px; line-height:1.16; font-weight:800; margin:12px 0; }
.hero-sub { color:#BFD1C9; font-size:17px; max-width:850px; line-height:1.6; }
.panel { background:#10231F; border:1px solid #24423A; padding:20px; border-radius:15px; }
.small-muted { color:#AFC2B9; font-size:13px; }
</style>
""", unsafe_allow_html=True)

# --------------------------- DATA ---------------------------
@st.cache_data
def load_energy():
    path = DATA_DIR / "hourly_energy_consumption.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, parse_dates=["datetime"])
    df["average_power"] = pd.to_numeric(df["average_power"], errors="coerce")
    if "valid_minutes" in df.columns:
        df = df[pd.to_numeric(df["valid_minutes"], errors="coerce") >= 45]
    df = df.dropna(subset=["datetime", "average_power"]).drop_duplicates("datetime")
    df = df.sort_values("datetime").set_index("datetime")
    df["day_name"] = df.index.day_name()
    df["date"] = df.index.date
    df["hour"] = df.index.hour
    df["is_weekend"] = df.index.dayofweek >= 5
    return df

@st.cache_data
def load_comparison():
    p = DATA_DIR / "model_comparison.csv"
    if not p.exists():
        return pd.DataFrame(columns=["Model","MAE","RMSE","R2"])
    df = pd.read_csv(p)
    for c in ["MAE","RMSE","R2"]:
        if c not in df: df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def heading(title, subtitle):
    st.title(title)
    st.caption(subtitle)
    st.divider()

def chart_theme(fig, height=390):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#10231F", plot_bgcolor="#10231F",
        font=dict(color="#EAF2EF"), height=height,
        margin=dict(l=25,r=20,t=65,b=35),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(gridcolor="#29463E", zerolinecolor="#29463E")
    fig.update_yaxes(gridcolor="#29463E", zerolinecolor="#29463E")
    return fig

def load_xgb_predictions():
    from xgboost import XGBRegressor
    model_path = MODEL_DIR / "xgboost_energy_model.json"
    test_path = DATA_DIR / "test_data.csv"
    if not model_path.exists() or not test_path.exists():
        raise FileNotFoundError("XGBoost model or test_data.csv is missing.")
    test = pd.read_csv(test_path, parse_dates=["datetime"], index_col="datetime").sort_index()
    model = XGBRegressor()
    model.load_model(str(model_path))
    X = test.drop(columns=["target"])
    X = X.select_dtypes(include=np.number)
    X = X.reindex(columns=model.get_booster().feature_names) if model.get_booster().feature_names else X
    pred = model.predict(X)
    return pd.DataFrame({"Actual":test["target"].values, "Predicted":pred}, index=test.index)

def load_arima_predictions():
    p = DATA_DIR / "arima_predictions.csv"
    if not p.exists(): raise FileNotFoundError("arima_predictions.csv is missing.")
    d = pd.read_csv(p, parse_dates=["datetime"]).set_index("datetime").sort_index()
    return d.rename(columns={"Actual":"Actual","Predicted":"Predicted"})[["Actual","Predicted"]]

def load_lstm_predictions():
    # Recreate the same training-only MinMaxScaler and 168-hour test sequences
    # used in notebook 06_lstm_model.ipynb.
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler
    raw = load_energy()
    if raw.empty: raise FileNotFoundError("Historical dataset is missing.")
    series = raw["average_power"].astype(float)
    split = int(len(series) * 0.8)
    train_values = series.iloc[:split].values.reshape(-1,1)
    test_values = series.iloc[split:].values.reshape(-1,1)
    scaler = MinMaxScaler(feature_range=(0,1))
    train_scaled = scaler.fit_transform(train_values)
    test_scaled = scaler.transform(test_values)
    lookback = 168
    combined = np.concatenate([train_scaled[-lookback:], test_scaled], axis=0)
    X = np.array([combined[i-lookback:i,0] for i in range(lookback,len(combined))])
    X = X.reshape((X.shape[0], X.shape[1], 1))
    model_path = MODEL_DIR / "lstm_energy_model.keras"
    if not model_path.exists(): raise FileNotFoundError("LSTM model file is missing.")
    model = tf.keras.models.load_model(model_path)
    pred_scaled = model.predict(X, verbose=0)
    pred = scaler.inverse_transform(pred_scaled).ravel()
    actual = scaler.inverse_transform(test_scaled).ravel()
    return pd.DataFrame({"Actual":actual, "Predicted":pred}, index=series.index[split:])

# --------------------------- SIDEBAR ---------------------------
with st.sidebar:
    st.markdown("<div style='font-size:25px;font-weight:800'>⚡ ENERGY ANALYTICS</div>", unsafe_allow_html=True)
    st.caption("Smart energy consumption & demand prediction")
    st.divider()
    page = st.radio("NAVIGATION", ["Home","Consumption Analysis","Forecasting","Model Comparison","Energy Insights"], label_visibility="visible")
    st.divider()
    st.markdown("<span class='small-muted'>Statistical modelling · Machine learning · Deep learning</span>", unsafe_allow_html=True)

energy = load_energy()

# --------------------------- HOME ---------------------------
if page == "Home":
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">⚡ SMART ENERGY ANALYTICS</div>
      <div class="hero-title">Smart Energy Consumption<br> & Demand Prediction</div>
      <div class="hero-sub">Explore historical electricity usage, understand demand patterns and evaluate forecasting models through one interactive analytics platform.</div>
    </div>""", unsafe_allow_html=True)
    if energy.empty:
        st.error("Could not load data/processed/hourly_energy_consumption.csv")
    else:
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Average power", f"{energy.average_power.mean():.3f}")
        c2.metric("Peak power", f"{energy.average_power.max():.3f}")
        c3.metric("Lowest power", f"{energy.average_power.min():.3f}")
        c4.metric("Valid hourly records", f"{len(energy):,}")
        st.subheader("Consumption trend")
        trend = energy["average_power"].resample("D").mean().dropna()
        fig = px.line(x=trend.index, y=trend.values, labels={"x":"Date","y":"Average power"}, title="Daily average energy consumption")
        fig.update_traces(line_color="#25C4B5", line_width=2)
        st.plotly_chart(chart_theme(fig,420), use_container_width=True)
        st.subheader("Platform modules")
        cols = st.columns(3)
        for col, title, desc in zip(cols,
            ["Consumption analysis","Demand forecasting","Model evaluation"],
            ["Filter by date and day type to explore usage.","Review holdout predictions from ARIMA, XGBoost and LSTM.","Compare MAE, RMSE and R² across trained models."]):
            with col:
                st.markdown(f"<div class='panel'><h3>{title}</h3><p>{desc}</p></div>", unsafe_allow_html=True)

# --------------------------- CONSUMPTION ---------------------------
elif page == "Consumption Analysis":
    heading("Energy Consumption Analysis","Filter historical demand by date, day and weekday/weekend category.")
    if energy.empty:
        st.error("Historical energy data could not be loaded.")
    else:
        min_d, max_d = energy.index.min().date(), energy.index.max().date()
        f1,f2,f3 = st.columns([1.2,1.2,1])
        with f1: date_range = st.date_input("Select date range", value=(min_d,max_d), min_value=min_d, max_value=max_d)
        with f2: day_filter = st.selectbox("Day of week", ["All days","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
        with f3: type_filter = st.selectbox("Day type", ["All","Weekdays only","Weekends only"])
        filtered = energy.copy()
        if isinstance(date_range, (tuple,list)) and len(date_range)==2:
            start, end = date_range
            filtered = filtered[(filtered.index.date >= start) & (filtered.index.date <= end)]
        if day_filter != "All days": filtered = filtered[filtered.day_name == day_filter]
        if type_filter == "Weekdays only": filtered = filtered[~filtered.is_weekend]
        elif type_filter == "Weekends only": filtered = filtered[filtered.is_weekend]
        if filtered.empty:
            st.warning("No records match these filters. Please change the selected date or day filters.")
        else:
            a,b,c,d = st.columns(4)
            a.metric("Average power",f"{filtered.average_power.mean():.3f}")
            b.metric("Maximum power",f"{filtered.average_power.max():.3f}")
            c.metric("Minimum power",f"{filtered.average_power.min():.3f}")
            d.metric("Records",f"{len(filtered):,}")
            daily = filtered.average_power.resample("D").agg(["mean","max","min"]).dropna()
            st.subheader("Daily consumption")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=daily.index,y=daily["mean"],name="Daily average",mode="lines",line=dict(color="#25C4B5",width=2)))
            fig.add_trace(go.Scatter(x=daily.index,y=daily["max"],name="Daily peak",mode="lines",line=dict(color="#F5A43A",width=1.5)))
            fig.add_trace(go.Scatter(x=daily.index,y=daily["min"],name="Daily minimum",mode="lines",line=dict(color="#8FAFA3",width=1.5)))
            st.plotly_chart(chart_theme(fig),use_container_width=True)
            hourly = filtered.groupby("hour").average_power.mean().reindex(range(24))
            fig2 = px.bar(x=hourly.index,y=hourly.values,labels={"x":"Hour of day","y":"Average power"},title="Average consumption by hour",color=hourly.values,color_continuous_scale=["#17483E","#25C4B5"])
            fig2.update_layout(coloraxis_showscale=False)
            st.plotly_chart(chart_theme(fig2),use_container_width=True)
            with st.expander("View filtered records"):
                st.dataframe(filtered.reset_index(),use_container_width=True,hide_index=True)

# --------------------------- FORECASTING ---------------------------
elif page == "Forecasting":
    heading("Energy Demand Forecasting","Explore model predictions on the chronological test period. These are holdout/backtesting predictions, not live grid forecasts.")
    model_choice = st.selectbox("Select forecasting model",["ARIMA","XGBoost","LSTM"])
    horizon_label = st.selectbox("Display prediction window",["Latest 24 hours","Latest 48 hours","Latest 7 days","Entire test period"])
    horizon_map = {"Latest 24 hours":24,"Latest 48 hours":48,"Latest 7 days":168,"Entire test period":None}
    try:
        with st.spinner(f"Loading {model_choice} predictions..."):
            if model_choice == "ARIMA": pred_df = load_arima_predictions()
            elif model_choice == "XGBoost": pred_df = load_xgb_predictions()
            else: pred_df = load_lstm_predictions()
        n = horizon_map[horizon_label]
        view = pred_df.tail(n) if n else pred_df
        mae = float(np.mean(np.abs(view.Actual-view.Predicted)))
        rmse = float(np.sqrt(np.mean((view.Actual-view.Predicted)**2)))
        r2 = float(1 - np.sum((view.Actual-view.Predicted)**2)/np.sum((view.Actual-view.Actual.mean())**2)) if len(view)>1 else np.nan
        m1,m2,m3 = st.columns(3)
        m1.metric("MAE",f"{mae:.4f}")
        m2.metric("RMSE",f"{rmse:.4f}")
        m3.metric("R²",f"{r2:.4f}" if np.isfinite(r2) else "N/A")
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=view.index,y=view.Actual,name="Actual",line=dict(color="#F5A43A",width=2)))
        fig.add_trace(go.Scatter(x=view.index,y=view.Predicted,name="Predicted",line=dict(color="#25C4B5",width=2)))
        fig.update_layout(title=f"{model_choice}: actual vs predicted",xaxis_title="Date",yaxis_title="Average power")
        st.plotly_chart(chart_theme(fig,470),use_container_width=True)
        with st.expander("View prediction values"):
            st.dataframe(view,use_container_width=True)
            st.download_button("Download displayed predictions",view.to_csv().encode("utf-8"),file_name=f"{model_choice.lower()}_predictions.csv",mime="text/csv")
        st.info("The displayed horizon selects the most recent observations from the saved test-period predictions. It does not create a new future forecast beyond the dataset.")
    except Exception as e:
        st.error(f"Could not generate {model_choice} predictions: {e}")
        if model_choice == "LSTM":
            st.caption("LSTM prediction recreates the 168-hour sequence and training-only MinMaxScaler described in notebook 06_lstm_model.ipynb. Ensure TensorFlow is installed in the same Python environment as Streamlit.")

# --------------------------- MODEL COMPARISON ---------------------------
elif page == "Model Comparison":
    heading("Forecasting Model Comparison","Compare the saved evaluation results for all three trained models.")
    comparison=load_comparison()
    if comparison.empty:
        st.error("model_comparison.csv was not found or is empty.")
    else:
        comparison["Model"]=pd.Categorical(comparison["Model"],["ARIMA","XGBoost","LSTM"],ordered=True)
        comparison=comparison.sort_values("Model")
        best=comparison.loc[comparison.RMSE.idxmin()]
        c1,c2,c3=st.columns(3)
        c1.metric("Best model by RMSE",str(best["Model"]))
        c2.metric("Lowest MAE",f"{comparison.MAE.min():.4f}")
        c3.metric("Lowest RMSE",f"{comparison.RMSE.min():.4f}")
        st.subheader("Evaluation results")
        display=comparison.copy()
        display["R2"]=display["R2"].map(lambda x: "Not reported" if pd.isna(x) else f"{x:.4f}")
        display["MAE"]=comparison.MAE.map(lambda x:f"{x:.4f}")
        display["RMSE"]=comparison.RMSE.map(lambda x:f"{x:.4f}")
        st.dataframe(display,use_container_width=True,hide_index=True)
        left,right=st.columns(2)
        for col, metric, title in [(left,"MAE","Mean Absolute Error"),(right,"RMSE","Root Mean Squared Error")]:
            with col:
                fig=px.bar(comparison,x="Model",y=metric,color="Model",title=title,color_discrete_map={"ARIMA":"#F5A43A","XGBoost":"#25C4B5","LSTM":"#7C9EFF"})
                st.plotly_chart(chart_theme(fig,350),use_container_width=True)
        valid_r2=comparison.dropna(subset=["R2"])
        if not valid_r2.empty:
            fig=px.bar(valid_r2,x="Model",y="R2",color="Model",title="R-squared score",color_discrete_map={"ARIMA":"#F5A43A","XGBoost":"#25C4B5","LSTM":"#7C9EFF"})
            st.plotly_chart(chart_theme(fig,350),use_container_width=True)
        st.caption("Lower MAE and RMSE indicate smaller prediction errors. Higher R² indicates more variance explained. ARIMA R² was not included in its saved evaluation file.")

# --------------------------- INSIGHTS ---------------------------
elif page == "Energy Insights":
    heading("Energy Consumption Insights","Understand peak demand periods, weekly patterns and consumption distribution.")
    if energy.empty:
        st.error("Historical energy data could not be loaded.")
    else:
        hourly=energy.groupby("hour").average_power.mean()
        daily=energy.groupby(energy.index.day_name()).average_power.mean().reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
        monthly=energy.groupby(energy.index.to_period("M")).average_power.mean()
        peak_hour=int(hourly.idxmax()); low_hour=int(hourly.idxmin())
        wk=energy.groupby("is_weekend").average_power.mean()
        a,b,c=st.columns(3)
        a.metric("Highest average-demand hour",f"{peak_hour:02d}:00")
        b.metric("Lowest average-demand hour",f"{low_hour:02d}:00")
        b2=float(wk.get(True,np.nan)); b3=float(wk.get(False,np.nan))
        c.metric("Weekend vs weekday avg",f"{(b2/b3-1)*100:+.1f}%" if np.isfinite(b2) and np.isfinite(b3) and b3 else "N/A")
        left,right=st.columns(2)
        with left:
            fig=px.bar(x=hourly.index,y=hourly.values,labels={"x":"Hour","y":"Average power"},title="Average demand by hour",color=hourly.values,color_continuous_scale=["#17483E","#F5A43A"])
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(chart_theme(fig,360),use_container_width=True)
        with right:
            fig=px.bar(x=daily.index,y=daily.values,labels={"x":"Day","y":"Average power"},title="Average demand by weekday",color=daily.values,color_continuous_scale=["#17483E","#25C4B5"])
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(chart_theme(fig,360),use_container_width=True)
        month_df=monthly.rename("average_power").reset_index()
        month_df["month"]=month_df["datetime"].astype(str)
        fig=px.line(month_df,x="month",y="average_power",title="Monthly average consumption",markers=True)
        fig.update_traces(line_color="#25C4B5")
        st.plotly_chart(chart_theme(fig,390),use_container_width=True)
        st.subheader("Key observations")
        st.markdown(f"- Average demand is highest around **{peak_hour:02d}:00** and lowest around **{low_hour:02d}:00** in the available historical records.")
        if np.isfinite(b2) and np.isfinite(b3):
            direction="higher" if b2>b3 else "lower"
            st.markdown(f"- Average weekend demand is **{abs((b2/b3-1)*100):.1f}% {direction}** than weekday demand.")
        st.markdown(f"- The overall average power in the filtered dataset is **{energy.average_power.mean():.3f}**.")

st.divider()
st.caption("Smart Energy Consumption & Demand Prediction Platform · Historical analytics and model backtesting")

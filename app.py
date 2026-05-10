import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

st.set_page_config(
    page_title="Beijing Air Quality Analysis",
    page_icon="🌫️",
    layout="wide"
)

st.title("Beijing Air Quality Data Analysis and PM2.5 Prediction")
st.write(
    "This application presents dataset exploration, visual analysis, "
    "and machine-learning model outputs for selected Beijing air quality stations."
)

@st.cache_data
def load_data():
    return pd.read_csv("cleaned_beijing_air_quality.csv")

@st.cache_data
def load_model_results():
    return pd.read_csv("model_performance_results.csv")

@st.cache_data
def load_predictions():
    return pd.read_csv("pm25_predictions.csv")

df = load_data()
model_results = load_model_results()
predictions = load_predictions()

page = st.sidebar.selectbox(
    "Select Section",
    ["Dataset Overview", "Visualisations", "Model Outputs", "PM2.5 Prediction"]
)

if page == "Dataset Overview":
    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Stations", df["station"].nunique())

    st.subheader("Selected Stations")
    st.write(df["station"].value_counts())

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20))

    st.subheader("Missing Values")
    missing = pd.DataFrame({
        "Missing Values": df.isnull().sum()
    })
    st.dataframe(missing)

    st.subheader("Statistical Summary")
    st.dataframe(df.describe())

elif page == "Visualisations":
    st.header("Visual Analysis")

    st.subheader("Average PM2.5 by Station")
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df, x="station", y="PM2.5", estimator="mean", errorbar=None, ax=ax1)
    ax1.set_title("Average PM2.5 Concentration by Station")
    ax1.set_xlabel("Station")
    ax1.set_ylabel("Average PM2.5")
    st.pyplot(fig1)

    st.subheader("Urban vs Suburban PM2.5")
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    sns.barplot(data=df, x="station_type", y="PM2.5", estimator="mean", errorbar=None, ax=ax2)
    ax2.set_title("Average PM2.5: Urban vs Suburban")
    ax2.set_xlabel("Station Type")
    ax2.set_ylabel("Average PM2.5")
    st.pyplot(fig2)

    st.subheader("Monthly PM2.5 Trend")
    monthly_pm25 = df.groupby("month")["PM2.5"].mean().reset_index()
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=monthly_pm25, x="month", y="PM2.5", marker="o", ax=ax3)
    ax3.set_title("Monthly Average PM2.5")
    ax3.set_xlabel("Month")
    ax3.set_ylabel("Average PM2.5")
    st.pyplot(fig3)

    st.subheader("Correlation Heatmap")
    corr_cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    fig4, ax4 = plt.subplots(figsize=(10, 7))
    sns.heatmap(df[corr_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax4)
    ax4.set_title("Correlation Heatmap")
    st.pyplot(fig4)

elif page == "Model Outputs":
    st.header("Machine Learning Model Outputs")

    st.subheader("Model Performance Comparison")
    st.dataframe(model_results)

    st.write(
        "The Random Forest Regressor was selected as the final model because it produced "
        "lower MAE and RMSE values and a higher R2 score than Linear Regression."
    )

    st.subheader("Actual vs Predicted PM2.5")
    sample_pred = predictions.sample(min(3000, len(predictions)), random_state=42)

    fig5, ax5 = plt.subplots(figsize=(7, 6))
    sns.scatterplot(
        x=sample_pred["Actual PM2.5"],
        y=sample_pred["Predicted PM2.5"],
        alpha=0.4,
        ax=ax5
    )
    ax5.set_title("Actual vs Predicted PM2.5")
    ax5.set_xlabel("Actual PM2.5")
    ax5.set_ylabel("Predicted PM2.5")
    st.pyplot(fig5)

    st.subheader("Sample Prediction Results")
    st.dataframe(predictions.head(20))

elif page == "PM2.5 Prediction":
    st.header("PM2.5 Prediction Tool")

    st.write("Enter pollutant and weather values to estimate PM2.5 concentration.")

    model = joblib.load("pm25_random_forest_model.pkl")

    col1, col2, col3 = st.columns(3)

    with col1:
        pm10 = st.number_input("PM10", value=100.0)
        so2 = st.number_input("SO2", value=10.0)
        no2 = st.number_input("NO2", value=40.0)
        co = st.number_input("CO", value=1000.0)
        o3 = st.number_input("O3", value=50.0)

    with col2:
        temp = st.number_input("Temperature", value=15.0)
        pres = st.number_input("Pressure", value=1010.0)
        dewp = st.number_input("Dew Point", value=5.0)
        rain = st.number_input("Rain", value=0.0)
        wspm = st.number_input("Wind Speed", value=2.0)

    with col3:
        month = st.selectbox("Month", list(range(1, 13)), index=0)
        hour = st.selectbox("Hour", list(range(0, 24)), index=12)
        season = st.selectbox("Season", ["Spring", "Summer", "Autumn", "Winter"])
        station = st.selectbox("Station", ["Dongsi", "Tiantan", "Changping", "Huairou"])
        station_type = "Urban" if station in ["Dongsi", "Tiantan"] else "Suburban"
        wd = st.selectbox("Wind Direction", sorted(df["wd"].dropna().unique()))

    input_data = pd.DataFrame({
        "PM10": [pm10],
        "SO2": [so2],
        "NO2": [no2],
        "CO": [co],
        "O3": [o3],
        "TEMP": [temp],
        "PRES": [pres],
        "DEWP": [dewp],
        "RAIN": [rain],
        "WSPM": [wspm],
        "month": [month],
        "hour": [hour],
        "season": [season],
        "station": [station],
        "station_type": [station_type],
        "wd": [wd]
    })

    if st.button("Predict PM2.5"):
        prediction = model.predict(input_data)[0]
        st.success(f"Predicted PM2.5 concentration: {prediction:.2f}")

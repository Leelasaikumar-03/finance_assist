import streamlit as st
import pandas as pd
from prophet import Prophet
import plotly.express as px

st.title("AI Finance Assistant – Expenditure Forecast")

# 1️⃣ File uploader
uploaded = st.file_uploader("Upload your expenditure CSV", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    # Ensure Year is datetime
    df['Year'] = pd.to_datetime(df['Year'], format='%Y')
    forecast_years = st.slider("Years to forecast", 1, 10, 2)

    predictions = {}

    # 2️⃣ Forecast each category
    for col in df.columns[1:]:
        cat_df = df[['Year', col]].rename(columns={'Year': 'ds', col: 'y'})
        model = Prophet()
        model.fit(cat_df)
        future = model.make_future_dataframe(periods=forecast_years, freq='Y')
        fc = model.predict(future)
        predictions[col] = fc

    # 3️⃣ Show predicted 2026 expenditure
    st.subheader("Predicted Expenditure for 2026 (approx):")
    total_2026 = 0
    for cat, fc in predictions.items():
        val = fc[fc['ds'].dt.year == 2026]['yhat']
        if not val.empty:
            amount = val.values[0]
            total_2026 += amount
            st.write(f"{cat}: ₹{amount:,.0f}")
    st.write(f"**Total 2026:** ₹{total_2026:,.0f}")

    # 4️⃣ Interactive chart
    category = st.selectbox("View forecast for a category", df.columns[1:])
    fig = px.line(predictions[category], x='ds', y='yhat',
                  title=f"{category} Forecast")
    st.plotly_chart(fig)
else:
    st.info("Upload a CSV to start forecasting.")


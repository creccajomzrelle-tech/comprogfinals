import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.title("Industrial Production Dashboard")

# Load data
df = pd.read_csv("../data/industrial_data.csv")

# Load model
model = joblib.load("../models/production_model.pkl")
scaler = joblib.load("../models/scaler.pkl")

# Show data
st.subheader("Dataset")
st.write(df.head())

# KPI metrics
st.subheader("Key Metrics")
st.metric("Average Production", f"{df['Production_Output'].mean():.2f}")
st.metric("Max Production", f"{df['Production_Output'].max():.2f}")
st.metric("Min Production", f"{df['Production_Output'].min():.2f}")

# Prediction
X = df.drop(['Production_Output'], axis=1)
X_scaled = scaler.transform(X)
df['Predicted'] = model.predict(X_scaled)

st.subheader("Predictions")
st.write(df[['Production_Output', 'Predicted']].head())

# Scatter plot
fig = px.scatter(df, x='Production_Output', y='Predicted', title="Actual vs Predicted")
st.plotly_chart(fig)

# Control chart
residuals = df['Production_Output'] - df['Predicted']

mean_res = residuals.mean()
std_res = residuals.std()

ucl = mean_res + 3*std_res
lcl = mean_res - 3*std_res

fig2 = go.Figure()
fig2.add_trace(go.Scatter(y=residuals, mode='lines+markers', name='Residuals'))
fig2.add_hline(y=ucl, line_dash='dash')
fig2.add_hline(y=lcl, line_dash='dash')

st.subheader("Control Chart")
st.plotly_chart(fig2)

# Alert system
if any((residuals > ucl) | (residuals < lcl)):
    st.error("⚠️ Process anomaly detected!")

import os
st.write(os.listdir("../models"))
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import torch
from data_manager import DataManager
from generator import ConditionalGAN
from pricer import price_p2p_swap

st.title("Deep-Conic Synthetic Oracles Dashboard")

# Load data
dm = DataManager()
sp500_data = dm.fetch_sp500_data()
# Dummy climate data
climate_data = pd.DataFrame({
    'soil_moisture': np.random.rand(100),
    'wind_speed': np.random.rand(100)
})

# Dummy HIX
hix = 0.7

# Plot 1: Heatmap of correlation between Climate Risk and Market Herding
# Dummy correlation matrix
corr_data = pd.DataFrame({
    'Climate_Risk': [0.5, 0.3, 0.8],
    'Market_Herding': [0.3, 0.7, 0.4],
    'Other': [0.1, 0.2, 0.6]
}, index=['Var1', 'Var2', 'Var3'])
fig1 = px.imshow(corr_data, text_auto=True, title="Correlation Heatmap: Climate Risk vs Market Herding")
st.plotly_chart(fig1)

# Plot 2: Conic Frontier
scenarios = ['Normal', 'Stress1', 'Stress2']
premiums = []
for scenario in scenarios:
    losses = np.random.exponential(1 if scenario == 'Normal' else 2, 1000)
    premium = price_p2p_swap(losses, 2.0)
    premiums.append(premium)

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=scenarios, y=premiums, mode='lines+markers', name='P2P Premium'))
fig2.update_layout(title="Conic Frontier: P2P Premium under Stress Scenarios", xaxis_title="Scenario", yaxis_title="Premium")
st.plotly_chart(fig2)

# Plot 3: Oracle Trigger Simulation
live_feed = np.random.rand(100) * 10  # Dummy live feed
threshold = 5.0
triggers = live_feed > threshold

fig3 = go.Figure()
fig3.add_trace(go.Scatter(y=live_feed, mode='lines', name='Live Feed'))
fig3.add_trace(go.Scatter(y=[threshold]*len(live_feed), mode='lines', name='Payment Threshold', line=dict(dash='dash')))
fig3.update_layout(title="Oracle Trigger Simulation", xaxis_title="Time", yaxis_title="Value")
st.plotly_chart(fig3)

if st.button("Generate Synthetic Scenario"):
    gan = ConditionalGAN()
    # Assume trained
    condition = torch.tensor([[0.5, hix]])  # Dummy condition
    scenario = gan.generate(condition)
    st.write("Synthetic Tail-Event Scenario:", scenario.detach().numpy())
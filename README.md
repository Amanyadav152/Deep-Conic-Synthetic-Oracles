# Deep-Conic Synthetic Oracles

A modular Python project for generating synthetic tail-event scenarios in financial risk management, combining climate data, market herding, and conic optimization for pricing.

## Features

- **Data Ingestion**: Fetch S&P 500 data and Copernicus climate data.
- **Generative Engine**: Conditional GAN for synthetic catastrophe scenarios.
- **Pricing Module**: Conic risk measures with distortion functions for P2P swap pricing.
- **Visualization Dashboard**: Streamlit app with plots for correlations, frontiers, and triggers.

## Installation

1. Install dependencies: `pip install -r requirements.txt`
2. Run the main script: `python main.py`

This will fetch data, train the GAN for 100 epochs, and launch the Streamlit dashboard.

## Modules

- `data_manager.py`: Data fetching and HIX calculation.
- `generator.py`: PyTorch cGAN implementation.
- `pricer.py`: CVXPY-based conic pricing.
- `app.py`: Streamlit dashboard.
- `main.py`: Entry point for execution.
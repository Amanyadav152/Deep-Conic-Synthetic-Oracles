from data_manager import DataManager
from generator import ConditionalGAN
from pricer import price_p2p_swap
import torch
import numpy as np

def main():
    # 1. Data Ingestion
    dm = DataManager()
    sp500_data = dm.fetch_sp500_data()
    print("Fetched S&P 500 data:", sp500_data.shape)
    
    copernicus_data = dm.fetch_copernicus_data()
    print("Fetched Copernicus data keys:", list(copernicus_data.keys()))
    
    # Dummy top 50 stocks data for HIX
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']  # 5 for simplicity
    import yfinance as yf
    stock_data = yf.download(tickers, start='2020-01-01', end='2023-01-01')
    try:
        stock_data = stock_data['Adj Close']
    except KeyError:
        stock_data = stock_data['Close']
    hix = dm.calculate_herd_behavior_index(stock_data)
    print(f"Herd Behavior Index: {hix}")
    
    # 2. Train GAN
    # Dummy real data and conditions
    real_tail_events = torch.randn(1000, 10)  # Synthetic
    conditions = torch.randn(1000, 2)  # Catastrophe triggers and HIX
    
    gan = ConditionalGAN()
    print("Training GAN for 100 epochs...")
    gan.train(real_tail_events, conditions, epochs=100)
    print("GAN training complete.")
    
    # 3. Launch Dashboard
    import subprocess
    print("Launching Streamlit dashboard...")
    subprocess.run(["streamlit", "run", "app.py"])

if __name__ == "__main__":
    main()
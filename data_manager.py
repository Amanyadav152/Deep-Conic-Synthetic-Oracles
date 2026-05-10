import yfinance as yf
import pandas as pd
import numpy as np
# from cdsapi import Client  # Placeholder for Copernicus data

class DataManager:
    def __init__(self):
        pass  # self.client = Client()  # Initialize CDS API client - commented out as placeholder

    def fetch_sp500_data(self, start_date='2020-01-01', end_date='2023-01-01'):
        """
        Fetch S&P 500 data using yfinance.
        """
        sp500 = yf.Ticker("^GSPC")
        data = sp500.history(start=start_date, end=end_date)
        return data

    def fetch_copernicus_data(self, dataset='reanalysis-era5-single-levels', 
                              variable='soil_moisture', 
                              year='2022', month='01', day='01'):
        """
        Placeholder function to pull Copernicus Climate Data.
        This is a simplified example; actual implementation would require proper API calls.
        """
        # Placeholder: In real implementation, use self.client to retrieve data
        # For now, return dummy data
        dummy_data = {
            'soil_moisture': np.random.rand(100),
            'wind_speed': np.random.rand(100)
        }
        return dummy_data

    def calculate_herd_behavior_index(self, stock_data):
        """
        Calculate the Herd Behavior Index (HIX) based on the correlation matrix of the top 50 stocks.
        HIX is a measure of herding, perhaps average correlation or something similar.
        """
        # Assume stock_data is a DataFrame with stock prices
        # For simplicity, calculate average pairwise correlation
        corr_matrix = stock_data.corr()
        hix = corr_matrix.mean().mean()  # Average correlation
        return hix

# Example usage
if __name__ == "__main__":
    dm = DataManager()
    sp500_data = dm.fetch_sp500_data()
    print(sp500_data.head())
    
    copernicus_data = dm.fetch_copernicus_data()
    print(copernicus_data)
    
    # For HIX, need top 50 stocks data
    # Placeholder: fetch some stocks
    tickers = ['AAPL', 'MSFT', 'GOOGL']  # Top 50 would be more
    data = yf.download(tickers, start='2020-01-01', end='2023-01-01')['Adj Close']
    hix = dm.calculate_herd_behavior_index(data)
    print(f"Herd Behavior Index: {hix}")
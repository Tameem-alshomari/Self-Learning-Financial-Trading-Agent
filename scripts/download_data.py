# scripts/download_data.py
import ccxt
import pandas as pd
from datetime import datetime, timedelta
import time

def fetch_binance_data(symbol='BTC/USDT', timeframe='1m', since_days_ago=90):
    """
    Fetches historical OHLCV data from Binance.
    
    Args:
        symbol (str): Trading pair (e.g., 'BTC/USDT').
        timeframe (str): Candle interval (e.g., '1m', '5m').
        since_days_ago (int): Number of days of historical data to fetch.
    
    Returns:
        pd.DataFrame: DataFrame with OHLCV data.
    """
    print(f"fetching {since_days_ago} days of {timeframe} data for {symbol}...")
    
    exchange = ccxt.binance()
    since = exchange.parse8601((datetime.now() - timedelta(days=since_days_ago)).isoformat())
    
    all_ohlcv = []
    while True:
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            since = ohlcv[-1][0] + 1
            time.sleep(exchange.rateLimit / 1000)
        except Exception as e:
            print(f"error: {e}")
            break
    
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    return df

def save_data(df, filename='data/btcusdt_1m.csv'):
    """Saves the DataFrame to a CSV file."""
    df.to_csv(filename)
    print(f"data saved to {filename}")
    return filename

if __name__ == '__main__':
    # Example: Fetch 90 days of 1-minute data for BTC/USDT
    data_df = fetch_binance_data()
    save_data(data_df)
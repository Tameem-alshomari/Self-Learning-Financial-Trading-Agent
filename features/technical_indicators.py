# features/technical_indicators.py
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator
from ta.trend import MACD, EMAIndicator
from ta.volatility import BollingerBands
from ta.volume import VolumeWeightedAveragePrice

def add_technical_indicators(df):
    """
    Adds a comprehensive set of technical indicators to the DataFrame.
    
    Args:
        df (pd.DataFrame): Raw OHLCV data.
    
    Returns:
        pd.DataFrame: DataFrame with added indicators.
    """
    df = df.copy()
    
    # Price-based features
    df['returns'] = df['close'].pct_change()
    df['high_low_pct'] = (df['high'] - df['low']) / df['close']
    df['high_close_pct'] = (df['high'] - df['close']) / df['close']
    df['low_close_pct'] = (df['low'] - df['close']) / df['close']
    
    # RSI
    df['rsi'] = RSIIndicator(close=df['close'], window=14).rsi()
    
    # MACD
    macd = MACD(close=df['close'])
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_diff'] = macd.macd_diff()
    
    # Moving Averages
    df['ema_9'] = EMAIndicator(close=df['close'], window=9).ema_indicator()
    df['ema_21'] = EMAIndicator(close=df['close'], window=21).ema_indicator()
    df['ema_50'] = EMAIndicator(close=df['close'], window=50).ema_indicator()
    
    # Bollinger Bands
    bb = BollingerBands(close=df['close'], window=20, window_dev=2)
    df['bb_high'] = bb.bollinger_hband()
    df['bb_low'] = bb.bollinger_lband()
    df['bb_width'] = (df['bb_high'] - df['bb_low']) / df['close']
    df['bb_position'] = (df['close'] - df['bb_low']) / (df['bb_high'] - df['bb_low'])
    
    # Volume indicators
    df['vwap'] = VolumeWeightedAveragePrice(high=df['high'], low=df['low'], close=df['close'], volume=df['volume']).volume_weighted_average_price()
    df['volume_ma'] = df['volume'].rolling(window=20).mean()
    df['volume_ratio'] = df['volume'] / df['volume_ma']
    
    # Volatility
    df['volatility'] = df['returns'].rolling(window=20).std()
    
    # Price momentum
    df['price_momentum'] = df['close'] / df['close'].shift(10) - 1
    
    # Drop NaN values created by rolling calculations
    df = df.dropna()
    
    return df

def normalize_features(df, columns_to_normalize=None, epsilon=1e-8):
    """
    Normalizes features using a rolling window, with safeguards against division by zero.
    
    Args:
        df (pd.DataFrame): DataFrame with features.
        columns_to_normalize (list): List of column names to normalize.
        epsilon (float): Small constant to avoid division by zero.
    
    Returns:
        pd.DataFrame: DataFrame with normalized features.
    """
    if columns_to_normalize is None:
        columns_to_normalize = ['returns', 'high_low_pct', 'rsi', 'macd', 'macd_signal', 
                                'macd_diff', 'ema_9', 'ema_21', 'ema_50', 'bb_width', 
                                'bb_position', 'vwap', 'volume_ratio', 'volatility', 
                                'price_momentum']
    
    df_normalized = df.copy()
    
    for col in columns_to_normalize:
        if col in df.columns:
            rolling_mean = df[col].rolling(window=100, min_periods=1).mean()
            rolling_std = df[col].rolling(window=100, min_periods=1).std()
            # Avoid division by zero
            rolling_std = rolling_std.clip(lower=epsilon)
            df_normalized[col] = (df[col] - rolling_mean) / rolling_std
            # Clip to [-3, 3] then scale to [-1, 1]
            df_normalized[col] = df_normalized[col].clip(-3, 3) / 3
    
    return df_normalized

def clean_dataframe(df):
    """
    Removes rows with NaN or infinite values and resets index.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
    
    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    # Replace infinities with NaN
    df = df.replace([np.inf, -np.inf], np.nan)
    # Drop rows with any NaN
    initial_len = len(df)
    df = df.dropna()
    print(f"Dropped {initial_len - len(df)} rows with NaN/inf values.")
    return df

def create_state_representation(df, window_size=20):
    """
    Creates the state representation for the RL agent.
    
    Args:
        df (pd.DataFrame): DataFrame with normalized features.
        window_size (int): Number of previous time steps to include in the state.
    
    Returns:
        np.ndarray: State array of shape (window_size, num_features).
    """
    feature_columns = [col for col in df.columns if col not in ['open', 'high', 'low', 'close', 'volume']]
    state = df[feature_columns].values[-window_size:]
    return state
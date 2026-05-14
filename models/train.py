# models/train.py
import pandas as pd
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
import matplotlib.pyplot as plt
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.trading_env import TradingEnv

def load_and_prepare_data(filepath, start_date=None, end_date=None):
    """
    Loads and prepares the data for training.
    
    Args:
        filepath (str): Path to the CSV file.
        start_date (str): Start date for filtering (optional).
        end_date (str): End date for filtering (optional).
    
    Returns:
        pd.DataFrame: Processed DataFrame.
    """
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    
    # Filter by date if provided
    if start_date:
        df = df[df.index >= start_date]
    if end_date:
        df = df[df.index <= end_date]
    
    print(f"Data loaded: {len(df)} rows from {df.index[0]} to {df.index[-1]}")
    
    # Add technical indicators
    from features.technical_indicators import add_technical_indicators, normalize_features, clean_dataframe
    df = add_technical_indicators(df)
    df = normalize_features(df)
    df = clean_dataframe(df)
    
    return df

def train_agent(df, total_timesteps=100000):
    """
    Trains a PPO agent on the trading environment.
    
    Args:
        df (pd.DataFrame): Prepared data.
        total_timesteps (int): Number of timesteps to train for.
    
    Returns:
        PPO: Trained model.
    """
    # Create the environment
    env = TradingEnv(df, window_size=20, initial_balance=10000, transaction_cost=0.0004)
    # Test one step to catch NaN issues early
    obs, _ = env.reset()
    print("Initial observation shape:", obs.shape)
    print("Any NaN in obs?", np.isnan(obs).any())
    if np.isnan(obs).any():
        print("NaN locations:", np.where(np.isnan(obs)))
        # Replace NaNs with 0 in the data
        env.data = np.nan_to_num(env.data, nan=0.0)
        obs, _ = env.reset()
        print("After cleanup, any NaN?", np.isnan(obs).any())
    env = DummyVecEnv([lambda: env])  # Vectorize for stable-baselines3
    
    # Initialize the PPO agent
    model = PPO(
        'MlpPolicy', 
        env, 
        verbose=1, 
        learning_rate=0.0003, 
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.1,   # was 0.01 – increase exploration
        tensorboard_log="./tensorboard_logs/"
    )
    
    # Train the agent
    print(f"Starting training for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps)
    
    # Save the trained model
    model.save("ppo_trader")
    print("Model saved as 'ppo_trader.zip'")
    
    return model

def evaluate_agent(model, df, episodes=1):
    env = TradingEnv(df, window_size=20, initial_balance=10000, transaction_cost=0.0002)
    action_counts = {0: 0, 1: 0, 2: 0}
    
    for episode in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action_arr, _ = model.predict(obs, deterministic=True)
            # Handle different return shapes: scalar, 0D array, or 1D array
            if hasattr(action_arr, 'shape') and action_arr.shape == ():
                action = int(action_arr.item())
            elif hasattr(action_arr, '__len__') and len(action_arr) > 0:
                action = int(action_arr[0])
            else:
                action = int(action_arr)
            action_counts[action] += 1
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
        
        print(f"Episode {episode+1}: Total Reward = {total_reward:.4f}, Final Portfolio = ${env.total_portfolio_value:.2f}")
        print(f"Action counts: Hold={action_counts[0]}, Buy={action_counts[1]}, Sell={action_counts[2]}")
    
    return action_counts

if __name__ == '__main__':
    # Path to your data file
    DATA_PATH = "data/BTCUSDT.csv"  # Update this path
    
    # Split data into train and test sets (chronological)
    df = load_and_prepare_data(DATA_PATH)
    
    # Use 80% for training, 20% for testing
    train_size = int(0.8 * len(df))
    train_df = df.iloc[:train_size]
    test_df = df.iloc[train_size:]
    
    print(f"Training period: {train_df.index[0]} to {train_df.index[-1]}")
    print(f"Testing period: {test_df.index[0]} to {test_df.index[-1]}")
    
    # Train the agent
    trained_model = train_agent(train_df, total_timesteps=100000)
    
    # Evaluate on test data
    print("\nEvaluating on test data:")
    evaluate_agent(trained_model, test_df)
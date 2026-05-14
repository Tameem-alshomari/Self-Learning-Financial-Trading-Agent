
import pandas as pd
from stable_baselines3 import PPO
from env.trading_env import TradingEnv
from models.train import load_and_prepare_data, evaluate_agent   # reuse functions
# Test random agent
import numpy as np
env = TradingEnv(test_df, window_size=20, initial_balance=10000, transaction_cost=0.0002)
obs, _ = env.reset()
done = False
while not done:
    action = np.random.randint(0, 3)   # random hold/buy/sell
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(f"Random agent final portfolio: ${env.total_portfolio_value:.2f}")

DATA_PATH = "data/BTCUSDT.csv"
df = load_and_prepare_data(DATA_PATH)
train_size = int(0.8 * len(df))
test_df = df.iloc[train_size:]

model = PPO.load("ppo_trader")
evaluate_agent(model, test_df)
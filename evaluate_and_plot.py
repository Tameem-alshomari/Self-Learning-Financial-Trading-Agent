#!/usr/bin/env python3
"""
Evaluate trained RL agent against buy-and-hold strategy.
Generates plots and CSV exports for GitHub.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from env.trading_env import TradingEnv
from models.train import load_and_prepare_data   # reuse data loading

# ------------------------------
# Configuration
# ------------------------------
DATA_PATH = "data/BTCUSDT.csv"
MODEL_PATH = "ppo_trader.zip"
OUTPUT_CSV = "evaluation_results.csv"
OUTPUT_PLOT = "equity_curve.png"

# ------------------------------
# Load data and model
# ------------------------------
print("Loading data...")
df = load_and_prepare_data(DATA_PATH)
train_size = int(0.8 * len(df))
test_df = df.iloc[train_size:]
print(f"Test period: {test_df.index[0]} to {test_df.index[-1]}")

print("Loading trained model...")
model = PPO.load(MODEL_PATH)

# ------------------------------
# Run agent evaluation
# ------------------------------
env = TradingEnv(test_df, window_size=20, initial_balance=10000, transaction_cost=0.0002)
obs, _ = env.reset()
done = False
agent_portfolio = [env.total_portfolio_value]
agent_actions = []
dates = [test_df.index[env.current_step - 1]]   # align with step

while not done:
    action_arr, _ = model.predict(obs, deterministic=True)
    # Handle different return shapes
    if hasattr(action_arr, 'shape') and action_arr.shape == ():
        action = int(action_arr.item())
    elif hasattr(action_arr, '__len__') and len(action_arr) > 0:
        action = int(action_arr[0])
    else:
        action = int(action_arr)
    agent_actions.append(action)
    obs, reward, terminated, truncated, info = env.step(action)
    agent_portfolio.append(env.total_portfolio_value)
    dates.append(test_df.index[env.current_step - 1])
    done = terminated or truncated

# Convert to Series for easier handling
agent_portfolio = pd.Series(agent_portfolio, index=dates)

# ------------------------------
# Buy-and-hold portfolio
# ------------------------------
# Starting with $10,000, buy as much as possible at first test date
initial_price = test_df['close'].iloc[0]
shares = 10000 / initial_price
bh_portfolio = test_df['close'] * shares
bh_portfolio = bh_portfolio.reindex(agent_portfolio.index, method='ffill')

# ------------------------------
# Performance metrics
# ------------------------------
def compute_metrics(portfolio_series, initial_capital=10000):
    returns = portfolio_series.pct_change().dropna()
    total_return = (portfolio_series.iloc[-1] - initial_capital) / initial_capital
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() != 0 else 0
    # Max drawdown
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()
    return total_return, sharpe, max_drawdown

agent_ret, agent_sharpe, agent_mdd = compute_metrics(agent_portfolio)
bh_ret, bh_sharpe, bh_mdd = compute_metrics(bh_portfolio)

print("\n=== Performance Metrics ===")
print(f"Agent      - Total Return: {agent_ret:.2%}, Sharpe: {agent_sharpe:.2f}, Max DD: {agent_mdd:.2%}")
print(f"Buy & Hold - Total Return: {bh_ret:.2%}, Sharpe: {bh_sharpe:.2f}, Max DD: {bh_mdd:.2%}")

# ------------------------------
# Plot equity curves
# ------------------------------
plt.figure(figsize=(12, 6))
plt.plot(agent_portfolio.index, agent_portfolio, label='RL Agent', linewidth=1.5)
plt.plot(bh_portfolio.index, bh_portfolio, label='Buy & Hold', linewidth=1.5, alpha=0.8)
plt.title('Equity Curve: RL Agent vs Buy-and-Hold')
plt.xlabel('Date')
plt.ylabel('Portfolio Value ($)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_PLOT, dpi=150)
print(f"Plot saved as {OUTPUT_PLOT}")

# ------------------------------
# Export detailed results to CSV
# ------------------------------
results_df = pd.DataFrame({
    'date': agent_portfolio.index,
    'agent_portfolio': agent_portfolio.values,
    'buy_hold_portfolio': bh_portfolio.values,
    'agent_action': agent_actions + [np.nan]  # align lengths (actions one less)
})
results_df.to_csv(OUTPUT_CSV, index=False)
print(f"Detailed results saved to {OUTPUT_CSV}")

# Also save a summary CSV
summary_df = pd.DataFrame({
    'Strategy': ['RL Agent', 'Buy & Hold'],
    'Total_Return': [agent_ret, bh_ret],
    'Sharpe_Ratio': [agent_sharpe, bh_sharpe],
    'Max_Drawdown': [agent_mdd, bh_mdd]
})
summary_df.to_csv("performance_summary.csv", index=False)
print("Summary saved to performance_summary.csv")
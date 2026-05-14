import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from features.technical_indicators import add_technical_indicators, normalize_features

class TradingEnv(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self, df, window_size=20, initial_balance=10000.0, transaction_cost=0.0002):  # reduced to 0.02%
        super(TradingEnv, self).__init__()
        
        # Data preparation
        df = add_technical_indicators(df)
        df = normalize_features(df)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        self.data = df.values
        self.num_features = len(df.columns) - 5
        self.window_size = window_size
        
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        
        self.action_space = spaces.Discrete(3)  # 0=hold, 1=buy, 2=sell
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(window_size, self.num_features),
            dtype=np.float32
        )
        
        self.reset()
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.cash = self.initial_balance
        self.holdings = 0.0
        self.current_step = self.window_size
        self.total_portfolio_value = self.initial_balance
        self.last_price = self._get_current_price()
        return self._get_observation(), {}
    
    def _get_observation(self):
        start = self.current_step - self.window_size
        end = self.current_step
        obs = self.data[start:end, 5:]
        obs = np.nan_to_num(obs, nan=0.0)
        return obs.astype(np.float32)
    
    def _get_current_price(self):
        return self.data[self.current_step, 3]
    
    def _update_portfolio_value(self):
        price = self._get_current_price()
        self.total_portfolio_value = self.cash + self.holdings * price
    
    def step(self, action):
        price = self._get_current_price()
        prev_value = self.cash + self.holdings * price
        
        # Execute action
        if action == 1:  # Buy with all cash
            if self.cash > 0:
                self.cash *= (1 - self.transaction_cost)
                self.holdings += self.cash / price
                self.cash = 0.0
        elif action == 2:  # Sell all holdings
            if self.holdings > 0:
                self.cash += self.holdings * price * (1 - self.transaction_cost)
                self.holdings = 0.0
        
        # Update portfolio after action
        self._update_portfolio_value()
        
        # Calculate market return (buy & hold from last step)
        market_return = (price - self.last_price) / self.last_price if self.last_price > 0 else 0
        portfolio_return = (self.total_portfolio_value - prev_value) / prev_value if prev_value > 0 else 0
        
        # Reward = excess return scaled up, minus tiny penalty for trading
        excess_return = portfolio_return - market_return
        reward = excess_return * 100.0   # scale to make it noticeable
        
        # Optional: small penalty for action change (to discourage churning)
        # if action != self.last_action:
        #     reward -= 0.001
        # self.last_action = action
        
        self.last_price = price
        self.current_step += 1
        
        terminated = self.current_step >= len(self.data) - 1
        truncated = self.total_portfolio_value <= 0.01 * self.initial_balance
        
        info = {
            'step': self.current_step,
            'cash': self.cash,
            'holdings': self.holdings,
            'portfolio_value': self.total_portfolio_value,
            'market_return': market_return,
            'excess_return': excess_return
        }
        
        obs = self._get_observation() if not terminated else None
        return obs, reward, terminated, truncated, info
    
    def render(self, mode='human'):
        print(f"Step {self.current_step}: Cash=${self.cash:.2f}, Holdings={self.holdings:.4f}, Portfolio=${self.total_portfolio_value:.2f}")
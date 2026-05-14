
# Self-Learning Financial Trading Agent

A reinforcement learning agent that learns to trade Bitcoin (BTC/USDT) using minute-level futures data. The agent is trained with **PPO** (Proximal Policy Optimization) and aims to maximise risk-adjusted returns by taking **hold**, **buy**, or **sell** actions based on technical indicators and price history.

> **Project status**: End‑to‑end pipeline working (data preparation, environment, training, evaluation). The current policy tends to stay in cash – see “Improvements” below for how to make it trade actively.

---

##  Key Results (on test set)

| Strategy     | Total Return | Sharpe Ratio | Max Drawdown |
|--------------|--------------|--------------|---------------|
| RL Agent     | 0.00%        | 0.00         | 0.00%         |
| Buy & Hold   | –            | –            | –             |

*Note: The agent was trained with a transaction cost of 0.02% and learned to avoid trading. See “Improvements” to obtain a more active policy.*

---

##  Project Overview

- **Environment**: Custom `gymnasium` trading environment with discrete actions (0=hold, 1=buy all, 2=sell all).  
- **State space**: Last 20 time steps of 20 technical indicators (RSI, MACD, Bollinger Bands, volume, volatility, etc.).  
- **Reward**: Excess return over the market (portfolio return – buy‑and‑hold return), scaled by 100.  
- **Algorithm**: PPO from `stable-baselines3`.  
- **Data**: 1‑minute BTC/USDT futures data from Binance (2020–2025, ~2.7M rows).  

---

##  Setup

### 1. Clone the repository
```bash
git clone https://github.com/Tameem-alshomari/Self-Learning-Financial-Trading-Agent.git
cd Self-Learning-Financial-Trading-Agent
2. Install dependencies
bash
python -m venv venv
source venv/bin/activate          # Linux/WSL
# or .\venv\Scripts\activate     # Windows
pip install -r requirements.txt
3. Get the data
Download BTCUSDT.csv (1‑minute OHLCV) from Binance Futures – 5 Years of Data (OHLCV) on Kaggle and place it in data/.

Alternative: Run python scripts/download_data.py to fetch 90 days of fresh data directly from Binance (smaller, good for testing).

 Usage
Train the agent
bash
python models/train.py
Trains PPO for 100,000 timesteps (adjustable in script).

Saves the model as ppo_trader.zip.

Evaluate and generate plots + CSVs
bash
python evaluate_and_plot.py
Produces:

equity_curve.png – comparison with buy‑and‑hold

evaluation_results.csv – portfolio values + actions per step

performance_summary.csv – key metrics

Test a random policy (diagnostic)
bash
python evaluate_only.py   # assumes you have a trained model
 Project Structure
text
.
├── data/                     # CSV data file
├── env/                      # Trading environment
│   ├── __init__.py
│   └── trading_env.py
├── features/                 # Technical indicators & normalisation
│   ├── __init__.py
│   └── technical_indicators.py
├── models/                   # Training script
│   ├── __init__.py
│   └── train.py
├── scripts/                  # Data downloader
│   └── download_data.py
├── results/                  # Generated plots & CSVs (after evaluation)
├── requirements.txt
├── evaluate_and_plot.py      # Evaluation + visualisation
└── README.md

Customisation & Improvements

The current policy often does nothing because transaction costs and small reward magnitudes discourage trading. To obtain an active trading agent, try one or more of these changes:

Remove transaction cost
In env/trading_env.py → TradingEnv(..., transaction_cost=0.0)

Increase exploration
In models/train.py → set ent_coef=0.1 in the PPO constructor

Scale reward more aggressively
In env/trading_env.py → reward = excess_return * 500.0

Train for longer (e.g., 500,000 timesteps)

After modifying, retrain and re‑run evaluate_and_plot.py. You should see a policy that actually buys and sells.

Dependencies

Python 3.10+

stable-baselines3

gymnasium

pandas, numpy

matplotlib

ta (technical indicators)

ccxt (optional, for live data)

See requirements.txt for exact versions.

License
MIT

Acknowledgements

Binance for providing the data

OpenAI Gym / Farama Foundation for the gymnasium API

Stable-Baselines3 team for the PPO implementation

text

---

**Important**: You'll need to create the `results/` folder or modify the script to save files directly in the root. The README assumes you moved the outputs into `results/` (as suggested earlier). If you prefer them in the root, simply update the paths in the README to `equity_curve.png` etc.

Let me know if you want the README in a different style or want to add badges (build status, Python version, etc.).

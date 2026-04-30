\# CSI 300 Index Deep Learning Prediction System



\## Project Structure


├── main.py                  # Main training pipeline (Optuna + multi-model comparison)

├── backtest.py              # Quantitative backtesting engine (A-share T+1 rules)

├── dataset.py               # Data loading and sliding window generation

├── feature\_engineering.py   # Technical indicator construction (RSI, MACD, Bollinger)

├── load\_data.py             # Data acquisition from Tushare/Wind

├── config.py                # Hyperparameter configuration spaces

├── lstm\_model.py            # Bidirectional LSTM architecture

├── transformer\_model.py     # Lightweight Transformer Encoder

├── arima\_model.py           # ARIMA statistical baseline

├── train\_lstm.py            # LSTM training loop (Huber Loss)

├── train\_functions.py       # Shared training utilities

├── metrics.py               # Evaluation metrics (MAE, MAPE, Directional Accuracy)

├── plot\_functions.py        # Visualization utilities

├── trading\_strategy.py      # Signal generation and position sizing

└── README.md                # This file





\## How to Build and Run



\### Build

Install all dependencies via:

```bash

pip install -r requirements.txt



How to Build and Run

Data preparation: Ensure CSI 300 daily data is available (see Data Sources below)

Hyperparameter tuning: Run python main.py (executes Optuna for 20 trials)

Model comparison: Results are saved to results/ directory

Backtesting: Run python backtest.py (after models are trained)

Visualization: Generated figures are saved to figures/ directory

Data Sources



Run

Data preparation: Ensure CSI 300 daily data is available (see Data Sources below)

Hyperparameter tuning: python main.py (executes Optuna for 20 trials)

Model comparison: Results are saved to results/ directory

Backtesting: python backtest.py (after models are trained)

Visualization: Generated figures are saved to figures/ directory

Data Sources

Primary: Wind Terminal (CSCU student account)

Alternative: Tushare Pro API (free tier)

Note: Dataset not included in submission due to size. Reconstruct by downloading

CSI 300 daily OHLCV data from September 2020 to September 2025.

Code Provenance

My own code

All 15 files listed above were developed independently for this dissertation.

Third-party libraries

PyTorch (deep learning framework)

pmdarima (ARIMA implementation)

Optuna (Bayesian hyperparameter optimisation)

pandas, NumPy, matplotlib, statsmodels, scikit-learn (standard scientific Python stack)

All libraries are listed in requirements.txt with specific versions.

External code/assets

None. No code was provided by supervisor or downloaded from external sources.

AI Tool Usage Declaration

This project used ChatGPT (OpenAI) for:

Literature review assistance (Section 2 of dissertation)

Code debugging and optimisation suggestions

Academic writing support (language refinement)

All AI-generated content was critically reviewed, fact-checked, and substantially

modified before inclusion. Full AI usage documentation is available upon request.

Contact

\[Billy]

\[202216801207]

\[843602383@qq.com]


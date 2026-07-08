# 🌌 Bitcoin Astrology & Options Landscape

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/sklearn-RandomForest-orange.svg)](https://scikit-learn.org/)

A satirical quantitative research project exposing the dangers of **multiple testing bias (p-hacking)** and **backtest overfitting** in financial machine learning. 

We train a high-capacity model on geocentric planetary coordinates, aspects, and zodiac signs to achieve spectacular, "market-beating" out-of-sample performance on Bitcoin.

As a bonus, the repository includes a **Bitcoin Options Landscape** visualizer (using live Binance data via Breeden-Litzenberger) and an educational **Black-Scholes Dynamic Delta Hedging Simulator**.

---

## 🪐 1. Astrology Trading Model (P-Hacking Satire)

In quantitative finance, throwing hundreds of alternative data features into a machine learning model, running thousands of backtests, and selecting the single best run is a common trap known as **Multiple Testing Bias** or **P-Hacking**.

To satirize this:
1. **Astronomy Engine**: Computes geocentric longitudes, retrograde flags (including **Mercury Retrograde**), moon phases, and aspects for major celestial bodies.
2. **Feature Space**: Generates **163 features** of pure astronomical noise.
3. **The Model**: Fits a **Random Forest Classifier** with up to **~490,000 parameters** on 699 training days.
4. **P-Hacking Loop**: Runs **250 independent backtests** with different random seeds and feature subsets.
5. **Selection Bias**: Selects the single "lucky" model that happened to get a spectacular out-of-sample return on the 300-day validation set.

### 📊 The Illusion of Alpha
* **The Expected Value**: The average of all 250 random models is a **$-15\%$ loss** (the true value of trading on noise).
* **The "Astrology Model"**: The selected best model yields a spectacular **$+109.9\%$ validation return**, crushing Bitcoin's buy-and-hold baseline.
* **Mercury Retrograde**: The model ranked it only **#67 out of 163**. Maybe it doesn't predict the market that well, but further research is needed.

![Astrology Backtest Overfitting](./plots/astrology_backtest_overfitting.png)

---

## 📈 2. Options Landscape & Delta Hedging

### 🔮 Bitcoin Options Landscape (`btc_options_viz.py`)
A Bloomberg-style visualization of Bitcoin spot history and market-implied options expectations directly from live Binance European options data.
* **Continuous Probability Cones**: Uses daily ATM implied volatility to project **50% and 90% confidence bands** into the future via Geometric Brownian Motion.
* **Implied PDFs**: Extracts mathematically smoothed, arbitrage-free risk-neutral probability density functions (PDF) standing vertically on their respective expiry dates using the **Breeden-Litzenberger** formula.

![Options Landscape](./plots/btc_options_visualization.png)

### 🛡️ Black-Scholes Dynamic Delta Hedging Simulator (`delta_hedging_viz.py`)
An educational, 4-panel dashboard showing the mechanical inner workings of Black-Scholes delta hedging.
* Shows how daily time decay (Theta) and movement gains (Gamma) cancel each other out perfectly when realized volatility matches implied volatility, converging to exactly **$0.00 P&L**.

![Delta Hedging](./plots/delta_hedging_visualization.png)

---

## 📁 Project Structure

```
AstroTrading/
├── astrology_backtest.py       # Run astrology model backtest
├── astrology_model/            # Modular astrology package
│   ├── __init__.py
│   ├── config.py              # Central config
│   ├── astrology_model.joblib # Overfitted model checkpoint (195 KB)
│   ├── data/
│   │   ├── astrology_engine.py # Feature generation
│   │   └── btc_fetcher.py      # Binance data fetcher
│   ├── training/
│   │   └── phacker.py          # P-hacking loop
│   └── visualization/
│       └── plotter.py          # Plotting logic
├── btc_options_viz.py          # Run options landscape visualizer
├── options_viz/                # Modular options package
│   ├── __init__.py
│   ├── config.py
│   ├── data_fetcher.py
│   ├── probability_calculator.py
│   └── plotter.py
├── delta_hedging_viz.py        # Run delta hedging simulator
├── delta_hedging/              # Modular delta hedging package
│   ├── __init__.py
│   ├── config.py
│   ├── black_scholes.py
│   ├── simulator.py
│   └── plotter.py
├── plots/                      # Generated visualization images
│   ├── astrology_backtest_overfitting.png
│   ├── btc_options_visualization.png
│   └── delta_hedging_visualization.png
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites
Make sure you have Python 3.10+ installed.

### Installation
```bash
git clone https://github.com/dvirnyak/AstroTrading.git
cd AstroTrading
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Running the Scripts
* **Run the Astrology Backtest**:
  ```bash
  python astrology_backtest.py
  ```
  *Generates `plots/astrology_backtest_overfitting.png` and saves the checkpoint to `astrology_model/astrology_model.joblib`.*

* **Run the Options Landscape Visualizer**:
  ```bash
  python btc_options_viz.py
  ```
  *Generates `plots/btc_options_visualization.png` using live data.*

* **Run the Delta Hedging Simulator**:
  ```bash
  python delta_hedging_viz.py
  ```
  *Generates `plots/delta_hedging_visualization.png`.*

---

## 💾 Model Checkpoint

The pre-trained, overfitted **Astrology Model** is saved as **`astrology_model/astrology_model.joblib`** (only **195 KB**). It contains the fully fitted `RandomForestClassifier` object along with its lucky `feature_mask`.

To load the model in Python:
```python
import joblib
checkpoint = joblib.load("astrology_model/astrology_model.joblib")
model = checkpoint["model"]
feature_mask = checkpoint["feature_mask"]
print(f"Loaded Astrology Model with validation PnL: {checkpoint['best_val_pnl']:.2%}")
```

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

*Disclaimer: This project is entirely satirical and educational. Do not trade real money based on planetary alignments or overfitted backtests.*

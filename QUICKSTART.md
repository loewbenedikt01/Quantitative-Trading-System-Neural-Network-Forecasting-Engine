# Quick Start Guide

Get the Stock Prediction Pipeline running in 5 minutes.

## Prerequisites

- Python 3.8+ installed
- pip package manager available
- ~2GB free disk space
- Internet connection (for data download)

## Installation (5 minutes)

### Step 1: Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
# OR
venv\Scripts\activate           # Windows
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

**Note on TA-Lib:** If TA-Lib installation fails, it's optional:
```bash
# This step is optional - system works without it
# But install if you want technical indicators

# macOS:
brew install ta-lib
pip install ta-lib

# Ubuntu/Debian:
sudo apt-get install libta-lib0 libta-lib0-dev
pip install ta-lib

# Windows: Download from https://github.com/cgohlke/talib-builds
```

### Step 3: Verify Installation
```bash
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__} OK')"
python -c "import pandas as pd; print('pandas OK')"
python -c "import streamlit as st; print('streamlit OK')"
```

## Run Full Pipeline (3 minutes)

```bash
python main.py
```

**What happens:**
1. ✓ Downloads 7 years of stock data (AAPL, MSFT, GOOGL, etc.)
2. ✓ Preprocesses and normalizes data
3. ✓ Trains 4 neural network models (10-15 minutes)
4. ✓ Evaluates with 13+ metrics
5. ✓ Simulates trading with backtest
6. ✓ Generates 8 visualizations
7. ✓ Creates comprehensive report

**Output:**
```
results/
├── visualizations/
│   ├── 01_training_history.png
│   ├── 02_predictions_vs_actual.png
│   ├── 03_residuals_analysis.png
│   ├── 04_equity_curve.png
│   ├── 05_drawdown.png
│   ├── 06_returns_distribution.png
│   ├── 07_metrics_comparison.png
│   └── 08_confusion_matrix.png
├── report_20251129_143022.txt
└── [other outputs]

models/
├── LSTM_20251129_143022.h5
├── GRU_20251129_143022.h5
├── Bidirectional_LSTM_20251129_143022.h5
└── CNN_LSTM_20251129_143022.h5
```

## View Interactive Dashboard (1 minute)

```bash
streamlit run streamlit_dashboard.py
```

Then visit: `http://localhost:8501`

**Dashboard Sections:**
- 📊 Overview: Architecture and key metrics
- 🤖 Model Comparison: Performance table
- 📈 Predictions: Accuracy visualizations
- 💰 Backtest Results: Trading simulation results
- 🔍 Trade Analysis: Individual trade breakdown

## Configuration (Optional)

Edit `config.yaml` to customize:

```yaml
DATA:
  tickers: ['AAPL', 'MSFT', 'GOOGL']  # Change stocks
  start_date: '2018-01-01'             # Change date range
  end_date: '2025-11-25'

MODEL:
  sequence_length: 20                  # Change lookback window
  LSTM:
    enabled: true                      # Disable/enable models
    layers:
      - units: 256                     # Adjust layer sizes

TRAINING:
  epochs: 120                          # More epochs = longer training
  batch_size: 16                       # Smaller = slower but more stable
  learning_rate: 0.0005                # Optimizer learning rate
```

Then run: `python main.py`

## Project Structure

```
stock-prediction-pipeline/
├── config.yaml              ← Configuration (edit this)
├── main.py                  ← Run this: python main.py
├── data_pipeline.py         ← Data loading & preprocessing
├── feature_engineering.py   ← Technical indicators
├── neural_network_models.py ← Deep learning models
├── evaluation.py            ← Metrics & backtesting
├── visualization.py         ← Charting
├── streamlit_dashboard.py   ← Web UI: streamlit run this
├── run_dashboard.bat        ← Windows launcher
├── requirements.txt         ← Dependencies
├── README.md                ← Full documentation
├── ARCHITECTURE.md          ← Technical architecture
├── data/
│   ├── raw/                 ← Downloaded OHLCV data
│   └── processed/           ← Preprocessed data
├── models/                  ← Trained .h5 files
├── results/                 ← Reports & metrics
│   └── visualizations/      ← PNG charts
└── logs/                    ← Training logs
```

## Key Results to Expect

After running `python main.py`, you'll see:

**Console Output:**
```
================================================================================
 STOCK PRICE PREDICTION - DEEP LEARNING PIPELINE
================================================================================

STEP 1: DATA LOADING AND PREPROCESSING
... (data statistics) ...
✓ Data split: Train: 1456 (70%), Valid: 312 (15%), Test: 312 (15%)

STEP 2: BUILD NEURAL NETWORK MODELS
✓ Built 4 models:
  - LSTM
  - GRU
  - Bidirectional_LSTM
  - CNN_LSTM

STEP 3: TRAIN ALL MODELS
... (training progress) ...

STEP 4: GENERATE PREDICTIONS ON TEST SET
... (prediction generation) ...

STEP 5: EVALUATE MODELS ON TEST SET
MODEL COMPARISON SUMMARY
Model                 R2        Accuracy  Sharpe_Ratio  Max_Drawdown
LSTM                  0.456     52.3%     0.87          -18.2%
GRU                   0.451     51.8%     0.82          -19.5%
Bidirectional_LSTM    0.462     53.1%     0.91          -17.8%
CNN_LSTM              0.458     52.6%     0.85          -18.9%

STEP 6: BACKTESTING BEST MODEL
Best model: Bidirectional_LSTM (R² = 0.4623)
Final Capital: $11,247.50
Total Return: 12.48%
Sharpe Ratio: 0.91
Max Drawdown: -17.8%
Win Rate: 55.2%

STEP 7: GENERATE VISUALIZATIONS
✓ Saved: 01_training_history.png
✓ Saved: 02_predictions_vs_actual.png
... (8 visualizations) ...

PIPELINE COMPLETE!
```

**Key Metrics to Check:**
- R² score > 0.45: Model captures price movement patterns
- Accuracy > 52%: Better than random direction guessing (50%)
- Sharpe Ratio > 0.8: Good risk-adjusted returns
- Max Drawdown < 20%: Manageable downside risk
- Win Rate > 55%: More winning trades than losses

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'tensorflow'"
**Solution:**
```bash
pip install --upgrade tensorflow
# OR for GPU:
pip install tensorflow[and-cuda]
```

### Issue: "TA-Lib not found"
**Solution:** TA-Lib is optional. The system works without it.
- To fix: Follow TA-Lib installation steps above
- To ignore: System will work without technical indicators

### Issue: "No data downloaded"
**Solution:** Check internet connection and try:
```bash
python -c "import yfinance as yf; print(yf.download('AAPL', start='2024-01-01', end='2024-12-31').head())"
```

### Issue: "Out of memory" or slow training
**Solution:** Reduce in config.yaml:
```yaml
TRAINING:
  batch_size: 8          # Reduce from 16
  epochs: 60             # Reduce from 120

MODEL:
  sequence_length: 10    # Reduce from 20
```

### Issue: Dashboard won't load at localhost:8501
**Solution:**
```bash
# Kill any existing streamlit processes
lsof -i :8501      # macOS/Linux
netstat -ano | findstr :8501  # Windows

# Try different port:
streamlit run streamlit_dashboard.py --server.port 8502
```

## Next Steps

### For Experimentation:
1. Modify `config.yaml` with different parameters
2. Run `python main.py` again
3. Compare results across multiple runs

### For Enhancement:
1. **Add more tickers:** Edit `DATA.tickers` in config.yaml
2. **Add technical indicators:** Uncomment feature_engineering.py usage
3. **Try different models:** Create new model in neural_network_models.py
4. **Optimize hyperparameters:** Use Optuna (commented in requirements.txt)

### For Production:
1. Save trained models: `pickle.dump(model, 'model.pkl')`
2. Load saved model: `pickle.load(open('model.pkl', 'rb'))`
3. Make predictions on new data: `model.predict(new_data)`
4. Deploy dashboard on cloud (Streamlit Cloud, Heroku, etc.)

## File Guide for Code Review

**For quick understanding, read in this order:**

1. **README.md** (5 min) - Overview and architecture
2. **config.yaml** (3 min) - All hyperparameters in one place
3. **main.py** (10 min) - Execution flow and orchestration
4. **data_pipeline.py** (10 min) - Data handling logic
5. **neural_network_models.py** (10 min) - Model definitions
6. **evaluation.py** (10 min) - Metrics and backtesting
7. **visualization.py** (5 min) - Chart generation
8. **ARCHITECTURE.md** (10 min) - Detailed connectivity

**Total reading time:** ~1 hour for full understanding

## Performance Tips

| Setting | Impact | Tradeoff |
|---------|--------|----------|
| ↑ epochs | Better accuracy | Longer training |
| ↑ batch_size | Faster training | Less stable updates |
| ↑ sequence_length | More context | More memory |
| ↑ learning_rate | Faster convergence | May skip optima |
| ↑ model units | More capacity | Overfitting risk |

## Resources

- **TensorFlow Docs:** https://www.tensorflow.org/api_docs
- **Keras:** https://keras.io/api/
- **scikit-learn:** https://scikit-learn.org/
- **yfinance:** https://github.com/ranaroussi/yfinance
- **Streamlit:** https://docs.streamlit.io/

## Support

Stuck? Try these:
1. Check README.md for detailed documentation
2. Review ARCHITECTURE.md for system design
3. Look at inline code comments and docstrings
4. Enable verbose logging in config.yaml
5. Run with smaller dataset (fewer tickers)

---

**That's it!** You're ready to go.

**Next action:** Run `python main.py` and watch the pipeline execute.

Questions? See README.md for comprehensive documentation.

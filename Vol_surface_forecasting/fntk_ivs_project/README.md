# fNTK-IVS: Functional NTK for Implied Volatility Surface Forecasting

A minimal, runnable Python project that implements the fNTK pipeline described in
"Neural Tangent Kernel in Implied Volatility Forecasting: A Nonlinear Functional Autoregression Approach".

Features:
- 16-dim tensor-product cubic basis for functional IVS representation.
- Daily/Weekly/Monthly lag features (restricted VAR-style).
- Wide fully-connected NTK-parameterized network (finite-width proxy) for multi-output regression.
- Rolling-window training, semiannual-like hyperparameter retuning, evaluation with RMSE and OoR2.
- Synthetic data generator to run the full pipeline without external data.

Quick demo:
```bash
pip install -r requirements.txt
python scripts/run_demo.py --days 280 --horizons 1 5 --width 256 --epochs 20
```

Using your CSV (columns: date,type,m,tau_days,iv):
```bash
python scripts/run_with_csv.py --csv PATH/your_options.csv --width 512 --epochs 30
```

Note: This implementation follows the paper's ideas but is not a full reproduction of all empirical details.

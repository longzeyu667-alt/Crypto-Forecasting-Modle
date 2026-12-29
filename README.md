# Crypto/USD 15-minute return forecasting

This repository contains the final Assignment v3 submission for a short-horizon Crypto/USD forecasting task.
The model predicts the next 15-minute log return from the supplied OHLCV history. The final selected AT
configuration achieved a recorded public Pearson correlation of `0.07102`.

## Contents

- `final_submission/notebook.ipynb` - reproducible training and prediction notebook
- `final_submission/notebook.html` - executed HTML export
- `final_submission/submission.csv` - 2,881-row Kaggle submission with `Timestamp` and `Prediction`
- `final_submission/model.pkl` - fitted LightGBM model bundle and calibration metadata
- `final_submission/README.pdf` - detailed method and compliance documentation
- `final_submission/leaderboard.png` - recorded final score summary
- `src/build_detailed_package.py` - package builder
- `src/verify_final.py` - final submission checks

## Reproducibility

The notebook uses only the assignment-provided `train.csv` and `test.csv` files. Place the supplied
data folder beside the notebook (or run from the original project root), then execute the notebook
from top to bottom. It uses fixed random seeds, chronological training windows, and causal OHLCV
features. No external data is required.

## Leakage policy

All features use the current candle and historical information available at that timestamp. The
pipeline does not construct targets from hidden test rows or use future-looking feature operations.
The final training row is excluded because its following target is not observed at the boundary.

## Note about data

The raw training and test CSV files, large experiment outputs, and old candidate models are not
included in the original compact package. The repository now also includes the supplied
`模型训练所用数据/` folder because the raw data was explicitly requested for this GitHub copy.
The folder contains `train.csv`, `test.csv`, and `sample_submission.csv`.

## License

This repository is an assignment submission. The course's assignment terms and the original data
license take precedence over this README.

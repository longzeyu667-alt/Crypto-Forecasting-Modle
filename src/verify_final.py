import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_model import build_features


ROOT = Path(__file__).resolve().parent
train = pd.read_csv(ROOT / "train.csv")
test = pd.read_csv(ROOT / "test.csv")
submission = pd.read_csv(ROOT / "submission.csv")

assert list(submission.columns) == ["Timestamp", "Prediction"]
assert len(submission) == len(test) == 2881
assert submission["Timestamp"].equals(test["Timestamp"])
assert np.isfinite(submission["Prediction"]).all()

with (ROOT / "model.pkl").open("rb") as stream:
    bundle = pickle.load(stream)

market_columns = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]
combined = pd.concat([train[market_columns], test[market_columns]], ignore_index=True)
test_features = build_features(combined).iloc[len(train):].reset_index(drop=True)
raw_prediction = sum(
    bundle["blend_weights"][name] * bundle["models"][name].predict(test_features)
    for name in bundle["blend_weights"]
)
reproduced = (
    bundle["power_scale"]
    * np.clip(
        np.sign(raw_prediction) * np.abs(raw_prediction) ** bundle["power_gamma"],
        -bundle["clip_abs"],
        bundle["clip_abs"],
    )
)
assert np.allclose(reproduced, submission["Prediction"].to_numpy())
assert bundle["blend_weights"] == {
    "lgb_l1": 0.65,
    "lgb_l2": 0.35,
}
assert bundle["power_gamma"] == 1.6
assert np.isclose(bundle["clip_abs"], 1.012476387973373e-05)
assert bundle["power_scale"] == 10_000.0

notebook = json.loads((ROOT / "notebook.ipynb").read_text(encoding="utf-8"))
code = "\n".join(
    "".join(cell.get("source", []))
    for cell in notebook["cells"]
    if cell.get("cell_type") == "code"
)
for pattern in (
    r"shift\s*\(\s*-",
    r"diff\s*\(\s*-",
    r"pct_change\s*\(\s*-",
    r"center\s*=\s*True",
    r"\.bfill\s*\(",
):
    assert re.search(pattern, code) is None, pattern

validation = bundle["validation"]
assert len(validation) == 12
assert (validation["Pearson"] > 0).all()
assert validation["Pearson"].mean() > 0.025

squared = submission["Prediction"].to_numpy() ** 2
top_count = int(np.ceil(len(squared) * 0.01))
top_share = np.sort(squared)[::-1][:top_count].sum() / squared.sum()
assert top_share < 0.50

print("All final artifact checks passed.")
print("Validation mean Pearson:", round(validation["Pearson"].mean(), 6))
print("Positive folds:", int((validation["Pearson"] > 0).sum()), "/", len(validation))
print("Submission rows:", len(submission))
print("Top 1% prediction energy share:", round(float(top_share), 6))

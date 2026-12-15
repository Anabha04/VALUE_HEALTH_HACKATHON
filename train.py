"""Train, evaluate, write predictions.csv + metrics.json + docs/evaluation_auto.md.

Config via env vars (see .env.example). Target and id columns are auto-detected.
"""
import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from core import Preprocessor, detect_id, detect_target, make_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")

DEV_CSV = os.getenv("DEV_CSV", "data/dev.csv")
TEST_CSV = os.getenv("TEST_CSV", "data/test.csv")
PRED_COL = os.getenv("PRED_COL", "predicted_delivery_time")
MODEL_VERSION = os.getenv("MODEL_VERSION", "hgb-v1")

CONFIGS = {
    "hgb_shallow": dict(max_iter=300, learning_rate=0.08, max_depth=4),
    "hgb_default": dict(max_iter=400, learning_rate=0.05),
    "hgb_deep_regularised": dict(
        max_iter=600, learning_rate=0.03, max_leaf_nodes=63, l2_regularization=1.0
    ),
}


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def main():
    dev = pd.read_csv(DEV_CSV)
    test = pd.read_csv(TEST_CSV)
    target = detect_target(dev, test, os.getenv("TARGET_COL"))
    id_col = detect_id(test, os.getenv("ID_COL"))
    log.info("target=%s id_col=%s dev=%s test=%s", target, id_col, dev.shape, test.shape)

    dev = dev.dropna(subset=[target]).reset_index(drop=True)
    pre = Preprocessor(drop=[target] + ([id_col] if id_col else [])).fit(dev)
    X, y = pre.transform(dev), dev[target].astype(float)
    log.info("features used: %s", list(X.columns))

    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=42)

    results = {"median_baseline": mean_absolute_error(yva, np.full(len(yva), ytr.median()))}
    fitted = {}
    for name, params in CONFIGS.items():
        m = make_model(**params).fit(Xtr, ytr)
        results[name] = mean_absolute_error(yva, m.predict(Xva))
        fitted[name] = m
        log.info("%s validation MAE=%.3f", name, results[name])

    best_name = min(fitted, key=lambda k: results[k])
    best_mae = results[best_name]
    log.info("best=%s MAE=%.3f (baseline %.3f)", best_name, best_mae, results["median_baseline"])

    # --- error analysis on the validation split (generated, so it matches the code) ---
    best = fitted[best_name]
    err = (yva - best.predict(Xva)).abs()
    parts = ["# Auto-generated evaluation (train.py)\n",
             f"Split: random 80/20 of dev ({len(Xtr)} train / {len(Xva)} validation). Target: `{target}`.\n",
             "## Model comparison (validation MAE, minutes)\n",
             md_table(pd.DataFrame({"model": list(results), "val_MAE": list(results.values())})
                      .sort_values("val_MAE")), "\n"]
    sample = Xva.sample(min(3000, len(Xva)), random_state=0)
    pi = permutation_importance(best, sample, yva.loc[sample.index],
                                scoring="neg_mean_absolute_error", n_repeats=3, random_state=0)
    imp = (pd.DataFrame({"feature": X.columns, "MAE_increase_when_shuffled": pi.importances_mean})
           .sort_values("MAE_increase_when_shuffled", ascending=False).head(10))
    parts += ["## Main drivers (permutation importance on validation)\n", md_table(imp), "\n"]
    for c in pre.categories:
        g = (err.groupby(Xva[c], observed=True).agg(["mean", "count"]).reset_index())
        g.columns = [c, "MAE", "n"]
        parts += [f"## Validation MAE by `{c}`\n", md_table(g), "\n"]
    parts += ["## Worst predictions\n",
              f"90th percentile absolute error: {err.quantile(0.9):.2f} min; max: {err.max():.2f} min.\n"]
    Path("docs").mkdir(exist_ok=True)
    Path("docs/evaluation_auto.md").write_text("\n".join(parts))

    # --- refit best config on all dev data, predict test ---
    final = make_model(**CONFIGS[best_name]).fit(X, y)
    preds = np.clip(final.predict(pre.transform(test)), 0, None)
    out = pd.DataFrame({id_col or "row_id": test[id_col] if id_col else range(len(test)),
                        PRED_COL: preds})
    out.to_csv("predictions.csv", index=False)
    joblib.dump({"pre": pre, "model": final, "model_version": f"{MODEL_VERSION}-{best_name}"},
                "model.joblib")
    metrics = {"target": target, "validation_mae": results, "best_model": best_name,
               "n_features": int(X.shape[1])}
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("wrote predictions.csv (%d rows), model.joblib, metrics.json", len(out))


if __name__ == "__main__":
    main()

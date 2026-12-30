"""Metrics, the threshold rule, saved-model scoring and the test evaluation.

Example (after the deployed predictions exist):
  python src/evaluate.py
It uses only results/test_predictions.csv, which holds the endpoint's own output,
joined to data/test_labels.csv on record_id.
"""
import hashlib
import json
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, fbeta_score, precision_score,
                             recall_score)

if __package__:
    from .client import guard_test_rows
else:
    from client import guard_test_rows

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [round(0.05 * i, 2) for i in range(1, 20)]   # 0.05 to 0.95


def metrics(labels, predicted):
    """Metrics for failure class 1. A model that never raises an alarm has precision 0/0, reported as 0."""
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "f2": float(fbeta_score(labels, predicted, beta=2, zero_division=0)),
        "caught_failures_tp": int(tp),
        "missed_failures_fn": int(fn),
        "false_alarms_fp": int(fp),
        "correct_no_failure_tn": int(tn),
    }


def majority_class(training_labels):
    return int(pd.Series(training_labels).mode()[0])


def search_thresholds(labels, scores):
    """All candidates on the validation rows. Score at or above the threshold = class 1."""
    scores = np.asarray(scores)
    return pd.DataFrame([{"threshold": t, **metrics(labels, (scores >= t).astype(int))} for t in CANDIDATES])


def choose_threshold(table):
    """Highest F2. Ties go to the value nearest 0.50, and then to the lower one."""
    best = table[np.isclose(table["f2"], table["f2"].max())].copy()
    best["distance"] = (best["threshold"] - 0.50).abs().round(2)
    return float(best.sort_values(["distance", "threshold"]).iloc[0]["threshold"])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score_with_saved_model(rows, model_tar, meta, runtime=None):
    """Score rows with the same file that is deployed. Refuses another file, and refuses test rows too early."""
    import xgboost as xgb
    if sha256(model_tar) != meta["model_sha256"]:
        raise ValueError("model.tar.gz is not the recorded model")
    guard_test_rows(rows, meta, runtime)
    with tempfile.TemporaryDirectory() as folder, tarfile.open(model_tar) as tar:
        (Path(folder) / "xgboost-model").write_bytes(tar.extractfile("xgboost-model").read())
        booster = xgb.Booster()
        booster.load_model(str(Path(folder) / "xgboost-model"))
    return booster.predict(xgb.DMatrix(np.asarray(rows, dtype=float))).astype(float).tolist()


def plot_confusion(m, path):
    import matplotlib.pyplot as plt
    cells = [[m["caught_failures_tp"], m["missed_failures_fn"]], [m["false_alarms_fp"], m["correct_no_failure_tn"]]]
    names = [["Caught failures", "Missed failures"], ["False alarms", "Correctly left alone"]]
    share = np.array(cells) / np.array(cells).sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1.15)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cells[i][j]:,}\n{names[i][j]}", ha="center", va="center", fontsize=12,
                    color="white" if share[i, j] > 0.6 else "#191919")
    ax.set_xticks([0, 1], ["Failure (1)", "No failure (0)"])
    ax.set_yticks([0, 1], ["Failure (1)", "No failure (0)"])
    ax.set(xlabel="Predicted by the deployed model", ylabel="Label in the dataset",
           title=f"Test set, {sum(map(sum, cells)):,} records")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.text(0.5, -0.02, "Colour shows the share of each row.", ha="center", fontsize=8, color="#666666")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def evaluate_test():
    predictions = pd.read_csv(ROOT / "results" / "test_predictions.csv")
    labels = pd.read_csv(ROOT / "data" / "test_labels.csv")
    joined = labels.merge(predictions, on="record_id", how="inner", validate="one_to_one")
    assert len(joined) == len(labels) == len(predictions) == 1500, "rows do not match"
    assert joined["machine_failure"].sum() == 51
    train = pd.read_csv(ROOT / "data" / "train.csv", header=None)
    baseline = majority_class(train[0])
    return {
        "source": "test_predictions.csv, returned by the deployed endpoint",
        "endpoint_name": predictions["endpoint_name"].unique().tolist(),
        "rows": len(joined),
        "failures": int(joined["machine_failure"].sum()),
        "zero_division": "precision is reported as 0 when no alarm is raised (0 divided by 0)",
        "baseline": {"always_predicts": baseline, **metrics(joined["machine_failure"], [baseline] * len(joined))},
        "deployed_model": metrics(joined["machine_failure"], joined["predicted_class"]),
    }


if __name__ == "__main__":
    result = evaluate_test()
    (ROOT / "results" / "metrics_test.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot_confusion(result["deployed_model"], ROOT / "docs" / "fig4_confusion_matrix.png")
    print(json.dumps(result, indent=2))

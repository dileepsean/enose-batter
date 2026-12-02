#!/usr/bin/env python3
"""
Train and evaluate the eNose classifiers on the simulated dataset.

The numbers this script writes were computed from data/combined_synthetic.csv.
That file is produced by data/generate_synthetic_dataset.py. It is not a
record of laboratory measurements. Real collection is still pending.

Primary question
----------------
Can the sensor fingerprint tell Fresh, Mild, Moderate and Spoiled apart
when the model has never seen that batch during training?

Elapsed time, pH, Brix, the sensory score and the simulator's hidden gas
curves are not given to the primary model. A separate Random Forest is
fit with elapsed time included only to show how that inflates the score.
That inflated score is stored under "elapsed_time_leak" and is not a result.

Validation
----------
GroupKFold by batch_id, 5 folds. All three replicates and all six clock
times of a batch stay together. Splitting rows at random would let the
model practise on one hour of a batch and sit the exam on the next hour.

MICS-5524 is included in the primary model as a working channel, because
that is the array the study designed. A second forest is trained without
it, because the ESP32 on the bench currently reads 0 on GPIO32.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow `python ml/run_pipeline.py` as well as `python -m ml.run_pipeline`.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ml.cnn1d import CNN1D
from ml.features import (
    CLASSES,
    FEATURE_COLUMNS,
    FEATURE_NOTES,
    MICS_COLUMNS,
    class_index,
    feature_matrix,
    load_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
RESULT_DIR = ROOT / "results"

CLASS_COLORS = {
    "Fresh": "#0c8f7d",
    "Mild": "#2c6bed",
    "Moderate": "#c48a0a",
    "Spoiled": "#d14343",
}


def _builders():
    def majority():
        return DummyClassifier(strategy="most_frequent")

    def logistic():
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )

    def svm():
        # probability=True on SVC is deprecated. Calibration gives the same
        # kind of class probabilities the ROC curves need.
        svc = SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            random_state=42,
        )
        try:
            calibrated = CalibratedClassifierCV(svc, method="sigmoid", cv=3, ensemble=False)
        except TypeError:
            calibrated = CalibratedClassifierCV(svc, method="sigmoid", cv=3)
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", calibrated),
            ]
        )

    def forest():
        return RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

    def xgb():
        return XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=42,
            n_jobs=1,
        )

    def mlp():
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(32, 16),
                        activation="relu",
                        learning_rate_init=0.001,
                        max_iter=500,
                        random_state=42,
                    ),
                ),
            ]
        )

    return [
        {"name": "majority_baseline", "kind": "sklearn", "build": majority},
        {"name": "logistic_regression", "kind": "sklearn", "build": logistic},
        {"name": "svm", "kind": "sklearn", "build": svm},
        {"name": "random_forest", "kind": "sklearn", "build": forest},
        {"name": "xgboost", "kind": "sample_weight", "build": xgb},
        {"name": "mlp", "kind": "pipeline_weight", "build": mlp},
        {"name": "cnn1d", "kind": "cnn", "build": None},
    ]


def _align_proba(model, features):
    proba = model.predict_proba(features)
    classes = [int(label) for label in model.classes_]
    if classes == [0, 1, 2, 3]:
        return proba
    aligned = np.zeros((len(features), 4), dtype=float)
    for source, label in enumerate(classes):
        aligned[:, label] = proba[:, source]
    return aligned


def _fit_predict(spec, x_train, y_train, x_test):
    kind = spec["kind"]
    if kind == "cnn":
        scaler = StandardScaler().fit(x_train)
        network = CNN1D(n_features=x_train.shape[1], filters=12, kernel=3, seed=42)
        network.fit(
            scaler.transform(x_train),
            y_train,
            epochs=45,
            batch_size=64,
            learning_rate=0.015,
            seed=42,
        )
        return network.predict_proba(scaler.transform(x_test)), None

    model = spec["build"]()
    if kind == "sample_weight":
        weights = compute_sample_weight("balanced", y_train)
        model.fit(x_train, y_train, sample_weight=weights)
    elif kind == "pipeline_weight":
        weights = compute_sample_weight("balanced", y_train)
        model.fit(x_train, y_train, model__sample_weight=weights)
    else:
        model.fit(x_train, y_train)
    return _align_proba(model, x_test), model


def _specificity(cm):
    total = cm.sum()
    values = []
    for index in range(len(cm)):
        true_positive = cm[index, index]
        false_positive = cm[:, index].sum() - true_positive
        false_negative = cm[index, :].sum() - true_positive
        true_negative = total - true_positive - false_positive - false_negative
        denom = true_negative + false_positive
        values.append(float(true_negative / denom) if denom else 0.0)
    return values


def _summarise(y_true, proba):
    pred = proba.argmax(axis=1)
    cm = confusion_matrix(y_true, pred, labels=[0, 1, 2, 3])
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, pred, labels=[0, 1, 2, 3], zero_division=0
    )
    specificities = _specificity(cm)
    try:
        auc = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    per_class = {}
    roc = {}
    for index, name in enumerate(CLASSES):
        per_class[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "specificity": specificities[index],
            "support": int(support[index]),
        }
        fpr, tpr, _ = roc_curve(y_true == index, proba[:, index])
        # Keep the curve readable in the dashboard JSON.
        if len(fpr) > 40:
            choose = np.linspace(0, len(fpr) - 1, 40).astype(int)
            fpr, tpr = fpr[choose], tpr[choose]
        roc[name] = {
            "fpr": [round(float(v), 4) for v in fpr],
            "tpr": [round(float(v), 4) for v in tpr],
            "auc": float(roc_auc_score(y_true == index, proba[:, index])),
        }
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "macro_auc_ovr": auc,
        "macro_specificity": float(np.mean(specificities)),
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
        "roc": roc,
        "predictions": pred,
        "probabilities": proba,
    }


def cross_validate(frame, columns, specs, extra_time=False, collect_importance=False):
    """Out-of-fold predictions. Batches never appear on both sides of a fold."""
    features, used_columns = feature_matrix(frame, columns)
    if extra_time:
        features = np.column_stack([features, frame["time_h"].to_numpy(dtype=float)])
        used_columns = used_columns + ["time_h"]
    target = class_index(frame)
    groups = frame["batch_id"].to_numpy()
    folder = __import__("sklearn.model_selection", fromlist=["GroupKFold"]).GroupKFold(n_splits=5)

    reports = {}
    importance = None
    importance_count = 0
    for spec in specs:
        oof = np.zeros((len(frame), 4), dtype=float)
        fold_importance = []
        for train_idx, test_idx in folder.split(features, target, groups):
            proba, model = _fit_predict(
                spec, features[train_idx], target[train_idx], features[test_idx]
            )
            oof[test_idx] = proba
            if collect_importance and spec["name"] == "random_forest" and model is not None:
                scored = permutation_importance(
                    model,
                    features[test_idx],
                    target[test_idx],
                    n_repeats=8,
                    random_state=42,
                    scoring="f1_macro",
                    n_jobs=-1,
                )
                fold_importance.append(scored.importances_mean)
        summary = _summarise(target, oof)
        summary["features"] = used_columns
        summary["elapsed_time_included"] = extra_time
        # Keep the bulky arrays out of the JSON copy; callers read them first.
        reports[spec["name"]] = summary
        if fold_importance:
            stacked = np.vstack(fold_importance)
            importance = [
                {
                    "feature": column,
                    "mean_f1_drop": float(stacked[:, index].mean()),
                }
                for index, column in enumerate(used_columns)
            ]
            importance.sort(key=lambda item: item["mean_f1_drop"], reverse=True)
            importance_count = len(fold_importance)
    return reports, importance, importance_count


def _public_model(summary):
    """Drop numpy prediction vectors before writing JSON."""
    return {
        key: value
        for key, value in summary.items()
        if key not in {"predictions", "probabilities"}
    }


def cross_validate_regression(frame, columns):
    features, _ = feature_matrix(frame, columns)
    target = frame["hours_to_spoilage"].to_numpy(dtype=float)
    groups = frame["batch_id"].to_numpy()
    from sklearn.model_selection import GroupKFold

    folder = GroupKFold(n_splits=5)
    oof = {
        "mean_baseline": np.zeros(len(frame)),
        "ridge": np.zeros(len(frame)),
        "random_forest": np.zeros(len(frame)),
    }
    for train_idx, test_idx in folder.split(features, target, groups):
        oof["mean_baseline"][test_idx] = target[train_idx].mean()
        ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
        ridge.fit(features[train_idx], target[train_idx])
        oof["ridge"][test_idx] = ridge.predict(features[test_idx])
        forest = RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        forest.fit(features[train_idx], target[train_idx])
        oof["random_forest"][test_idx] = forest.predict(features[test_idx])

    metrics = {}
    for name, pred in oof.items():
        metrics[name] = {
            "mae_hours": float(mean_absolute_error(target, pred)),
            "rmse_hours": float(np.sqrt(mean_squared_error(target, pred))),
            "r2": float(r2_score(target, pred)),
        }
    return metrics, oof["random_forest"], target


def _hour_table(frame, predictions):
    labelled = frame.copy()
    labelled["predicted"] = [CLASSES[index] for index in predictions]
    rows = []
    for hour, group in labelled.groupby("time_h"):
        correct = group["predicted"].to_numpy() == group["freshness_class"].to_numpy()
        rows.append(
            {
                "time_h": int(hour),
                "n": int(len(group)),
                "accuracy": float(correct.mean()),
                "time_window": group["time_window"].iloc[0],
                "borderline": bool(group["is_borderline_window"].iloc[0] == 1),
            }
        )
    border = labelled[labelled["is_borderline_window"] == 1]
    outside = labelled[labelled["is_borderline_window"] == 0]
    def _acc(part):
        return float((part["predicted"] == part["freshness_class"]).mean())

    return rows, {
        "hours": [4, 6],
        "n": int(len(border)),
        "accuracy": _acc(border),
        "outside_n": int(len(outside)),
        "outside_accuracy": _acc(outside),
        "note": (
            "Borderline means the 4 h and 6 h samples. "
            "That is the window where ethanol is already up and acetic acid is only starting."
        ),
    }


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
        }
    )


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_kinetics(kinetics):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    hours = kinetics["time_h"]
    axes[0].plot(hours, kinetics["sim_ethanol"], label="Ethanol", color="#2c6bed", lw=2)
    axes[0].plot(hours, kinetics["sim_voc"], label="Other VOCs", color="#0c8f7d", lw=2)
    axes[0].plot(hours, kinetics["sim_acetic"], label="Acetic acid", color="#d14343", lw=2)
    axes[0].axvspan(4, 6, color="#d89a09", alpha=0.15, label="Borderline 4–6 h")
    axes[0].axvline(8, color="#d14343", ls="--", lw=1, label="About 8 h, unsafe")
    axes[0].set_xlabel("Hours from filling")
    axes[0].set_ylabel("Relative intensity (0–1)")
    axes[0].set_title("Simulated data — reference gas timeline")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_xlim(0, 24)

    axes[1].plot(hours, kinetics["freshness_index"], color="#16324f", lw=2)
    axes[1].axhspan(75, 100, color=CLASS_COLORS["Fresh"], alpha=0.12)
    axes[1].axhspan(50, 75, color=CLASS_COLORS["Mild"], alpha=0.12)
    axes[1].axhspan(25, 50, color=CLASS_COLORS["Moderate"], alpha=0.15)
    axes[1].axhspan(0, 25, color=CLASS_COLORS["Spoiled"], alpha=0.12)
    axes[1].axvspan(4, 6, color="#d89a09", alpha=0.18)
    axes[1].set_ylim(0, 100)
    axes[1].set_xlim(0, 24)
    axes[1].set_xlabel("Hours from filling")
    axes[1].set_ylabel("Freshness Index")
    axes[1].set_title("Simulated data — Freshness Index")
    fig.tight_layout()
    _save(fig, "kinetics_simulated.png")


def plot_sensors(coconut):
    _style()
    channels = [
        ("mq3_norm", "MQ-3 alcohol / baseline"),
        ("mq135_norm", "MQ-135 / baseline"),
        ("sgp30_tvoc_norm", "SGP30 TVOC / baseline"),
        ("bme688_gas_norm", "BME688 gas resistance / baseline"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.4), sharex=True)
    for axis, (column, title) in zip(axes.ravel(), channels):
        grouped = coconut.groupby("time_h")[column]
        med = grouped.median()
        q1 = grouped.quantile(0.25)
        q3 = grouped.quantile(0.75)
        axis.fill_between(med.index, q1, q3, color="#2c6bed", alpha=0.18)
        axis.plot(med.index, med, color="#16324f", marker="o", lw=2)
        axis.axvspan(4, 6, color="#d89a09", alpha=0.15)
        axis.set_title(title)
        axis.set_xlabel("Hours")
    fig.suptitle("Simulated data — coconut water, median and interquartile range", y=1.02)
    fig.tight_layout()
    _save(fig, "sensors_by_hour_simulated.png")


def plot_class_by_hour(coconut):
    _style()
    counts = pd.crosstab(coconut["time_h"], coconut["freshness_class"])
    counts = counts.reindex(columns=CLASSES, fill_value=0)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    bottom = np.zeros(len(counts))
    x = np.arange(len(counts))
    for name in CLASSES:
        values = counts[name].to_numpy()
        ax.bar(x, values, bottom=bottom, color=CLASS_COLORS[name], label=name, width=0.72)
        bottom += values
    ax.set_xticks(x, [str(int(h)) for h in counts.index])
    ax.set_xlabel("Hours from filling")
    ax.set_ylabel("Simulated rows")
    ax.set_title("Simulated data — coconut water class counts")
    ax.legend(frameon=False, ncol=4, fontsize=9)
    fig.tight_layout()
    _save(fig, "class_by_hour_simulated.png")


def plot_model_bars(reports):
    _style()
    names = list(reports)
    labels = [name.replace("_", " ") for name in names]
    values = [reports[name]["macro_f1"] * 100 for name in names]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    colors = ["#8aa0b8" if "baseline" in name or name == "logistic_regression" else "#0c8f7d" for name in names]
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1])
    ax.set_xlabel("Macro F1 (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Simulated data — coconut water, 5-fold GroupKFold by batch")
    for bar, value in zip(bars, values[::-1]):
        ax.text(value + 1, bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center", fontsize=9)
    fig.tight_layout()
    _save(fig, "model_comparison_simulated.png")


def plot_confusion(summary, filename, title):
    _style()
    cm = np.array(summary["confusion_matrix"], dtype=float)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046)
    ax.set_xticks(range(4), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Freshness Index class")
    ax.set_title(title)
    peak = float(cm.max()) if cm.size else 1.0
    for row in range(4):
        for col in range(4):
            ink = "white" if cm[row, col] > peak * 0.55 else "#102033"
            ax.text(col, row, int(cm[row, col]), ha="center", va="center", color=ink, fontsize=11)
    fig.tight_layout()
    _save(fig, filename)


def plot_confusion_grid(reports):
    _style()
    names = [name for name in reports if name != "majority_baseline"]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.2))
    for axis, name in zip(axes.ravel(), names):
        cm = np.array(reports[name]["confusion_matrix"], dtype=float)
        axis.imshow(cm, cmap="Blues")
        axis.set_xticks(range(4), ["Fr", "Mi", "Mo", "Sp"])
        axis.set_yticks(range(4), ["Fr", "Mi", "Mo", "Sp"])
        axis.set_title(name.replace("_", " "))
        peak = float(cm.max()) if cm.size else 1.0
        for row in range(4):
            for col in range(4):
                ink = "white" if cm[row, col] > peak * 0.55 else "#102033"
                axis.text(col, row, int(cm[row, col]), ha="center", va="center", color=ink, fontsize=8)
    fig.suptitle("Simulated data — confusion matrices (rows are the Freshness Index class)", y=1.02)
    fig.tight_layout()
    _save(fig, "confusion_all_models_simulated.png")


def plot_roc(summary):
    _style()
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], color="#9aafc4", lw=1)
    for name in CLASSES:
        curve = summary["roc"][name]
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            color=CLASS_COLORS[name],
            lw=2,
            label=f"{name}  AUC {curve['auc']:.2f}",
        )
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Simulated data — Random Forest, one-vs-rest ROC")
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    _save(fig, "roc_random_forest_simulated.png")


def plot_importance(rows):
    _style()
    ordered = list(reversed(rows))
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.barh(
        [row["feature"] for row in ordered],
        [row["mean_f1_drop"] for row in ordered],
        color="#2c6bed",
    )
    ax.set_xlabel("Drop in macro F1 when the column is shuffled")
    ax.set_title("Simulated data — Random Forest permutation importance")
    fig.tight_layout()
    _save(fig, "feature_importance_simulated.png")


def plot_shelf(y_true, y_pred, classes):
    _style()
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for name in CLASSES:
        mask = np.array(classes) == name
        ax.scatter(
            y_true[mask],
            y_pred[mask],
            s=18,
            alpha=0.75,
            color=CLASS_COLORS[name],
            label=name,
        )
    limit = max(float(np.max(y_true)), float(np.max(y_pred))) + 1
    ax.plot([0, limit], [0, limit], color="#9aafc4", lw=1)
    ax.set_xlabel("Hours to Spoiled, from the simulator curve")
    ax.set_ylabel("Random Forest prediction (hours)")
    ax.set_title("Simulated data — shelf-life regression")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, "shelf_life_simulated.png")


def plot_accuracy_by_hour(rows):
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    hours = [row["time_h"] for row in rows]
    acc = [row["accuracy"] * 100 for row in rows]
    colors = ["#d89a09" if row["borderline"] else "#0c8f7d" for row in rows]
    ax.bar([str(h) for h in hours], acc, color=colors)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Hours from filling")
    ax.set_ylabel("Random Forest accuracy (%)")
    ax.set_title("Simulated data — accuracy by clock time (gold = 4–6 h)")
    fig.tight_layout()
    _save(fig, "accuracy_by_hour_simulated.png")


def _pct(value):
    return f"{100 * value:.1f}%"


def write_metrics_markdown(payload):
    primary = payload["primary"]["models"]
    lines = [
        "# Metrics on simulated data",
        "",
        "These figures were computed from `data/combined_synthetic.csv`.",
        "They are not laboratory results. Real collection is pending.",
        "",
        "Scope: tender-coconut rows only. Features are the sensor fingerprint",
        "(baseline-normalised gas channels, two ratios, BME688 temperature and humidity).",
        "Labels are the four Freshness Index classes. Validation is 5-fold GroupKFold",
        "by `batch_id`.",
        "",
        "| Model | Accuracy | Balanced accuracy | Macro F1 | Macro AUC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, summary in primary.items():
        lines.append(
            "| {name} | {acc} | {bal} | {f1} | {auc} |".format(
                name=name.replace("_", " "),
                acc=_pct(summary["accuracy"]),
                bal=_pct(summary["balanced_accuracy"]),
                f1=_pct(summary["macro_f1"]),
                auc=f"{summary['macro_auc_ovr']:.3f}",
            )
        )
    border = payload["primary"]["borderline_window"]
    no_mics = payload["without_mics_random_forest"]
    leak = payload["elapsed_time_leak_random_forest"]
    reg = payload["shelf_life_regression"]["random_forest"]
    lines.extend(
        [
            "",
            f"Random Forest accuracy inside the 4–6 h window: {_pct(border['accuracy'])} "
            f"({border['n']} rows).",
            f"Random Forest accuracy outside that window: {_pct(border['outside_accuracy'])} "
            f"({border['outside_n']} rows).",
            "",
            f"Random Forest without the MICS-5524 feature: accuracy {_pct(no_mics['accuracy'])}, "
            f"macro F1 {_pct(no_mics['macro_f1'])}.",
            "The bench unit currently reads 0 on that pin, so this row is the relevant sensitivity check.",
            "",
            f"Random Forest given elapsed hours as well (inflated, not a result): "
            f"macro F1 {_pct(leak['macro_f1'])}.",
            "",
            f"Shelf-life Random Forest: MAE {reg['mae_hours']:.2f} h, "
            f"RMSE {reg['rmse_hours']:.2f} h, R² {reg['r2']:.3f}.",
            f"Mean-hours baseline MAE: {payload['shelf_life_regression']['mean_baseline']['mae_hours']:.2f} h.",
            "",
        ]
    )
    path = RESULT_DIR / "METRICS.md"
    path.write_text("\n".join(lines))
    return path


def _prediction_frame(frame, summary, scope):
    pred = summary["predictions"]
    proba = summary["probabilities"]
    out = frame[
        [
            "data_source",
            "substrate",
            "batch_id",
            "replicate",
            "container_id",
            "sample_volume_ml",
            "container_volume_ml",
            "equilibration_min",
            "time_h",
            "time_window",
            "is_borderline_window",
            "ph",
            "brix",
            "brix_initial",
            "sensory_1to9",
            "ph_score",
            "brix_score",
            "sensory_score",
            "freshness_index",
            "freshness_class",
            "hours_to_spoilage",
            "sgp30_tvoc_ppb",
            "sgp30_eco2_ppm",
            "bme688_gas_ohm",
            "bme688_pressure_hpa",
            "mq135_adc",
            "mq3_adc",
            "mics5524_adc",
            *FEATURE_COLUMNS,
            "sim_ethanol",
            "sim_voc",
            "sim_acetic",
        ]
    ].copy()
    out["model_scope"] = scope
    out["rf_predicted_class"] = [CLASSES[index] for index in pred]
    for index, name in enumerate(CLASSES):
        out[f"rf_proba_{name}"] = np.round(proba[:, index], 4)
    return out


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if np.isnan(number):
            return None
        return number
    if isinstance(value, np.integer):
        return int(value)
    return value


def main():
    _style()
    frame = load_dataset()
    coconut = frame[frame["substrate"] == "coconut_water"].reset_index(drop=True)
    sugarcane = frame[frame["substrate"] == "sugarcane_juice"].reset_index(drop=True)
    specs = _builders()
    print("Cross-validating coconut-water models…")
    primary, importance, _ = cross_validate(
        coconut, FEATURE_COLUMNS, specs, collect_importance=True
    )
    print("Random Forest without MICS-5524…")
    no_mics_cols = [column for column in FEATURE_COLUMNS if column not in MICS_COLUMNS]
    no_mics, _, _ = cross_validate(
        coconut,
        no_mics_cols,
        [spec for spec in specs if spec["name"] == "random_forest"],
    )
    print("Elapsed-time leak check (not a reported result)…")
    leaked, _, _ = cross_validate(
        coconut,
        FEATURE_COLUMNS,
        [spec for spec in specs if spec["name"] == "random_forest"],
        extra_time=True,
    )
    print("Sugarcane juice Random Forest…")
    sugar_reports, _, _ = cross_validate(
        sugarcane,
        FEATURE_COLUMNS,
        [spec for spec in specs if spec["name"] == "random_forest"],
    )
    print("Shelf-life regression…")
    regression, shelf_pred, shelf_true = cross_validate_regression(coconut, FEATURE_COLUMNS)

    hour_rows, border = _hour_table(coconut, primary["random_forest"]["predictions"])
    kinetics = pd.read_csv(ROOT / "data" / "reference_kinetics_synthetic.csv")

    plot_kinetics(kinetics)
    plot_sensors(coconut)
    plot_class_by_hour(coconut)
    plot_model_bars(primary)
    plot_confusion(
        primary["random_forest"],
        "confusion_random_forest_simulated.png",
        "Simulated data — Random Forest",
    )
    plot_confusion_grid(primary)
    plot_roc(primary["random_forest"])
    plot_importance(importance)
    plot_shelf(shelf_true, shelf_pred, coconut["freshness_class"].to_numpy())
    plot_accuracy_by_hour(hour_rows)

    for name, summary in primary.items():
        plot_confusion(
            summary,
            f"confusion_{name}_simulated.png",
            f"Simulated data — {name.replace('_', ' ')}",
        )

    coconut_preds = _prediction_frame(coconut, primary["random_forest"], "coconut_water_groupkfold")
    coconut_preds["rf_hours_to_spoilage"] = np.round(shelf_pred, 3)
    sugar_preds = _prediction_frame(
        sugarcane, sugar_reports["random_forest"], "sugarcane_juice_groupkfold"
    )
    audit = pd.concat([coconut_preds, sugar_preds], ignore_index=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    audit.to_csv(RESULT_DIR / "oof_predictions_simulated.csv", index=False)

    def slim_rows(table, limit_probs=True):
        records = []
        for row in table.to_dict(orient="records"):
            item = {}
            for key, value in row.items():
                if isinstance(value, float):
                    item[key] = None if np.isnan(value) else round(value, 4)
                elif isinstance(value, np.floating):
                    number = float(value)
                    item[key] = None if np.isnan(number) else round(number, 4)
                elif isinstance(value, np.integer):
                    item[key] = int(value)
                else:
                    item[key] = value
            records.append(item)
        return records

    payload = {
        "data_source": "synthetic",
        "disclaimer": (
            "SIMULATED DATA. Models were trained on the generator in "
            "data/generate_synthetic_dataset.py. They were not trained on "
            "laboratory measurements. Real collection is pending."
        ),
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "classes": CLASSES,
        "features": FEATURE_COLUMNS,
        "feature_notes": FEATURE_NOTES,
        "validation": "GroupKFold, 5 folds, grouped by batch_id",
        "primary_scope": "coconut_water sensor fingerprint, MICS-5524 modelled as working",
        "primary": {
            "models": {name: _public_model(summary) for name, summary in primary.items()},
            "permutation_importance": importance,
            "accuracy_by_hour": hour_rows,
            "borderline_window": border,
        },
        "without_mics_random_forest": _public_model(no_mics["random_forest"]),
        "elapsed_time_leak_random_forest": _public_model(leaked["random_forest"]),
        "sugarcane_random_forest": _public_model(sugar_reports["random_forest"]),
        "shelf_life_regression": regression,
        "class_counts_coconut": coconut["freshness_class"].value_counts().to_dict(),
        "reference_protocol_points": kinetics[kinetics["time_h"].isin([0, 2, 4, 6, 8, 24])][
            ["time_h", "sim_ethanol", "sim_voc", "sim_acetic", "freshness_index", "freshness_class"]
        ].to_dict(orient="records"),
    }
    metrics_path = RESULT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(_json_ready(payload), indent=2) + "\n")

    bundle = dict(payload)
    bundle["rows"] = slim_rows(audit)
    bundle_path = RESULT_DIR / "dashboard_bundle.json"
    bundle_text = json.dumps(_json_ready(bundle))
    bundle_path.write_text(bundle_text + "\n")
    dashboard_dir = ROOT / "dashboard"
    dashboard_dir.mkdir(parents=True, exist_ok=True)
    (dashboard_dir / "bundle.js").write_text("window.ENOSE_BUNDLE = " + bundle_text + ";\n")
    write_metrics_markdown(payload)

    print("\nCoconut water, simulated, GroupKFold by batch")
    for name, summary in primary.items():
        print(
            f"  {name:22}  acc {100 * summary['accuracy']:5.1f}%   "
            f"macro F1 {100 * summary['macro_f1']:5.1f}%   "
            f"AUC {summary['macro_auc_ovr']:.3f}"
        )
    print(
        f"  borderline 4–6 h accuracy {100 * border['accuracy']:.1f}%  "
        f"outside {100 * border['outside_accuracy']:.1f}%"
    )
    print(
        f"  without MICS  acc {100 * no_mics['random_forest']['accuracy']:.1f}%  "
        f"macro F1 {100 * no_mics['random_forest']['macro_f1']:.1f}%"
    )
    print(
        f"  with clock (not a result) macro F1 {100 * leaked['random_forest']['macro_f1']:.1f}%"
    )
    print(
        f"  shelf-life RF MAE {regression['random_forest']['mae_hours']:.2f} h  "
        f"vs mean baseline {regression['mean_baseline']['mae_hours']:.2f} h"
    )
    print(f"Wrote {metrics_path}")
    print(f"Wrote {bundle_path} ({bundle_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Wrote {ROOT / 'dashboard' / 'bundle.js'}")


if __name__ == "__main__":
    main()

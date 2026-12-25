#!/usr/bin/env python3
"""KQC7015 FSA 1 | Credit card default prediction and Q1–Q4 figures.

Data source: I-Cheng Yeh, UCI Default of Credit Card Clients (CC BY 4.0).
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

Install dependencies with python -m pip install pandas numpy scikit-learn matplotlib "xlrd>=2.0.1"
Put the original .xls next to this script and run python KQC7015_Credit_Default.py
Options include --data "path/to/data.xls" and --output "path/to/results"
The script writes CSV results and English charts under the results directory.
Official CSV alternative: https://archive.ics.uci.edu/static/public/350/data.csv
"""

import argparse
from joblib import parallel_backend
from sklearn.model_selection import cross_val_score
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")  # Render figures without a graphical display.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


INK = "#173047"
MUTED = "#52667A"
GRID = "#D9E3EA"
BLUE = "#2B6291"
TEAL = "#277766"
ORANGE = "#B95328"
PURPLE = "#6D5A91"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    }
)


SEED = 42
INPUT_NAME = "default of credit card clients.xls"
TARGET = "DEFAULT PAYMENT NEXT MONTH"
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
NUMERIC = ["LIMIT_BAL", "AGE"] + [
    f"{prefix}{month}"
    for prefix in ("BILL_AMT", "PAY_AMT")
    for month in range(1, 7)
]
FEATURES = NUMERIC + CATEGORICAL
UCI_CSV_FEATURE_ORDER = [NUMERIC[0], *CATEGORICAL[:3], NUMERIC[1], *CATEGORICAL[3:], *NUMERIC[2:]]
MODELS = ["Logistic regression", "Decision tree", "Random forest"]
THRESHOLDS = [i / 100 for i in range(5, 91, 5)]


def load_data(path):
    """Read the original workbook with column names on the second row. Default is class 1."""
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find {path}. Place the UCI .xls beside this script or use --data.")
    if path.suffix.lower() == ".csv":
        # Map X1 to X23 and Y in the UCI CSV to the workbook names.
        csv_columns = {f"X{i}": name for i, name in enumerate(UCI_CSV_FEATURE_ORDER, start=1)}
        data = pd.read_csv(path).rename(columns={**csv_columns, "Y": TARGET})
    else:
        data = pd.read_excel(path, header=1, engine="xlrd")
    data.columns = data.columns.str.strip().str.upper()
    missing_columns = sorted(set(["ID", TARGET, *FEATURES]) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Expected the UCI credit card dataset. Missing columns: {missing_columns}")
    data = data[["ID", *FEATURES, TARGET]].apply(pd.to_numeric)
    if data[TARGET].isna().any() or set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("The target must have both classes (0 and 1) and no missing values.")
    if data["ID"].isna().any() or data["ID"].duplicated().any():
        raise ValueError("Customer IDs must be present and unique for the row-wise split.")
    return data


def audit_data(data, output):
    """Q1. Audit class balance, missing values, undocumented codes and IQR flags."""
    labels = data[TARGET].value_counts().sort_index().rename("count").to_frame()
    labels.index.name = "default"
    labels["share"] = labels["count"] / len(data)
    labels.to_csv(output / "class_distribution.csv")

    audit = pd.DataFrame({"missing_count": data.isna().sum()})
    audit.index.name = "variable"
    audit["type"] = "numeric"
    audit.loc[CATEGORICAL, "type"] = "categorical"
    audit.loc["ID", "type"] = "identifier"
    audit.loc[TARGET, "type"] = "target"
    audit["undocumented_code_count"] = pd.Series(pd.NA, index=audit.index, dtype="Int64")
    for column, documented in {"EDUCATION": [1, 2, 3, 4], "MARRIAGE": [1, 2, 3]}.items():
        values = data[column].dropna()
        audit.loc[column, "undocumented_code_count"] = (~values.isin(documented)).sum()

    numeric_data = data[NUMERIC]
    q1, q3 = (numeric_data.quantile(q) for q in (0.25, 0.75))
    iqr = q3 - q1
    outliers = numeric_data.lt(q1 - 1.5 * iqr) | numeric_data.gt(q3 + 1.5 * iqr)
    # Skip zero-IQR fields. Retain extreme payments and bills for training.
    audit["iqr_outlier_count"] = outliers.sum().where(iqr.gt(0)).astype("Int64")
    audit.to_csv(output / "data_quality.csv")

    fig, ax = plt.subplots(figsize=(5.5, 3.8), layout="constrained")
    bars = ax.bar(["No default (0)", "Default (1)"], labels["count"], color=["#31658a", "#bd553c"])
    ax.bar_label(bars, labels=[f"{n:,} ({p:.1%})" for n, p in zip(labels["count"], labels["share"])])
    ax.margins(y=0.16)
    ax.set(ylabel="Customers", title="Credit card default distribution")
    fig.savefig(output / "class_distribution.png", dpi=180)
    plt.close(fig)
    return labels.reset_index(), audit.reset_index()


def make_pipeline(classifier, scale_numeric=False):
    """Fit imputation, one-hot encoding and numeric scaling inside each training fold."""
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value=-99)),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ]
    preprocessor = ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), NUMERIC),
            ("categorical", Pipeline(categorical_steps), CATEGORICAL),
        ]
    )
    return Pipeline([("preprocess", preprocessor), ("model", classifier)])


def fit_models(x_train, y_train, jobs):
    """Q2 and Q3. Fit two baselines and select a forest by cross-validation."""
    models = {
        "Logistic regression": make_pipeline(
            LogisticRegression(max_iter=1000, random_state=SEED), scale_numeric=True
        ),
        "Decision tree": make_pipeline(DecisionTreeClassifier(max_depth=6, random_state=SEED)),
    }
    fit_times = {}
    for name, model in models.items():
        started = perf_counter()
        model.fit(x_train, y_train)
        fit_times[name] = perf_counter() - started

    # Each tree uses a bootstrap sample and a random feature subset at each split.
    # The forest averages leaf probabilities across trees.
    forest = make_pipeline(RandomForestClassifier(bootstrap=True, max_features="sqrt", random_state=SEED))
    grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [8, 16],
        "model__min_samples_leaf": [2, 8],
    }
    search = GridSearchCV(
        forest,
        grid,
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        n_jobs=jobs,
        refit=True,
        error_score="raise",
    )
    started = perf_counter()
    with parallel_backend("threading", n_jobs=jobs):
        search.fit(x_train, y_train)
    search_seconds = perf_counter() - started
    models["Random forest"] = search.best_estimator_
    fit_times["Random forest"] = search.refit_time_
    print("Q3 | Fitting an untuned forest on the same five folds...", flush=True)
    reference = make_pipeline(RandomForestClassifier(random_state=SEED))
    with parallel_backend("threading", n_jobs=jobs):
        before = cross_val_score(reference, x_train, y_train, scoring="average_precision",
                                 cv=search.cv, n_jobs=jobs, error_score="raise")
    start = perf_counter()
    reference.fit(x_train, y_train)
    elapsed = perf_counter() - start
    return models, fit_times, search, search_seconds, reference, before, elapsed


def measure(y_true, y_pred):
    """Report default-class metrics and the four confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "default_precision": precision_score(y_true, y_pred, zero_division=0),
        "default_recall": recall_score(y_true, y_pred, zero_division=0),
        "default_f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def select_threshold(y_valid, valid_probs):
    """Select cutoffs using validation labels only. Hard voting remains a two-vote rule."""
    all_scores = {name: valid_probs[:, i] for i, name in enumerate(MODELS)}
    all_scores["Equal weights"] = valid_probs.mean(axis=1)
    all_scores["Double forest weight"] = np.average(valid_probs, axis=1, weights=[1, 1, 2])
    rows, selected = [], {}
    for scheme, scores in all_scores.items():
        options = [{"scheme": scheme, "threshold": t, **measure(y_valid, scores >= t)}
                   for t in THRESHOLDS]
        # Ties go to the cutoff closest to 0.50, then to the lower one.
        best = min(options, key=lambda x: (-x["default_f1"], round(abs(x["threshold"] - .5), 3), x["threshold"]))
        selected[scheme] = best["threshold"]
        for row in options:
            row["selected"] = row is best
        rows.extend(options)
    return pd.DataFrame(rows), selected


def save_evaluation_plots(output, y_test, majority, scores, thresholds, selected_threshold):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for name, probability in scores.items():
        PrecisionRecallDisplay.from_predictions(y_test, probability, name=name, ax=axes[0])
    axes[0].axhline(y_test.mean(), linestyle="--", color="gray", label="Default prevalence")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].set_title("Test precision–recall curves")
    ConfusionMatrixDisplay.from_predictions(
        y_test, majority, labels=[0, 1], display_labels=["No default", "Default"], values_format="d",
        ax=axes[1], cmap="Blues", colorbar=False,
    )
    axes[1].set_title("Test confusion matrix: majority voting")
    fig.savefig(output / "test_evaluation.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for scheme, group in thresholds.groupby("scheme", sort=False):
        ax.plot(group["threshold"], group["default_f1"], marker="o", label=f"F1: {scheme}")
    equal = thresholds[thresholds["scheme"].eq("Equal weights")]
    ax.plot(equal["threshold"], equal["default_recall"], linestyle="--", label="Recall: equal weights")
    ax.plot(equal["threshold"], equal["default_precision"], linestyle=":", label="Precision: equal weights")
    ax.axvline(selected_threshold, color="gray", alpha=0.6, label=f"Selected threshold = {selected_threshold:.2f}")
    ax.set(xlabel="Decision threshold", ylabel="Score", title="Validation: voting weights and thresholds")
    ax.legend(fontsize=8)
    fig.savefig(output / "validation_thresholds.png", dpi=180)
    plt.close(fig)


def new_figure(section, title, subtitle, *, shape=(2, 2)):
    """Use consistent typography and spacing in the four summary figures."""
    rows, cols = shape
    fig, axes = plt.subplots(rows, cols, figsize=(15, 9.3 if rows == 2 else 6.4))
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.12 if rows == 2 else 0.17,
                        top=0.78 if rows == 2 else 0.71, wspace=0.38, hspace=0.53)
    fig.text(0.05, 0.955, section, color=BLUE, fontsize=11, weight="bold", va="top")
    fig.text(0.05, 0.905, title, fontsize=26, weight="bold", va="top")
    fig.text(0.05, 0.847 if rows == 2 else 0.825, subtitle, fontsize=11, color=MUTED, va="top")
    return fig, axes


def grid_for(ax, direction):
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color=GRID, linewidth=0.8)


def save(fig, destination, note):
    fig.text(0.05, 0.036, note, fontsize=9.5, color=MUTED)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def plot_data_overview(labels, quality, groups, output):
    """Q1. Show the data audit and test outcomes by recorded sex."""
    sample_size = labels["count"].sum()
    feature_count = quality["type"].isin(["numeric", "categorical"]).sum()
    fig, axes = new_figure(
        "Q1  /  DATA UNDERSTANDING",
        "Credit card default and data quality",
        f"UCI Default of Credit Card Clients  |  {sample_size:,} customers  |  {feature_count} predictors",
    )
    ax = axes[0, 0]
    order = labels.set_index("default").loc[[0, 1]]
    bars = ax.bar(["No default", "Default"], order["count"], color=[BLUE, ORANGE], width=0.56)
    ax.bar_label(bars, labels=[f"{n:,}  ({p:.2%})" for n, p in zip(order["count"], order["share"])],
                 padding=5, fontsize=11, weight="bold")
    ax.set(ylim=(0, max(order["count"]) * 1.23), ylabel="Customers")
    ax.set_title("Next-month default distribution", loc="left", pad=12)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    grid_for(ax, "y")

    ax = axes[0, 1]
    codes = quality.set_index("variable")["undocumented_code_count"]
    categories = ["Education codes", "Marital-status codes", "Missing cells"]
    counts = [int(codes["EDUCATION"]), int(codes["MARRIAGE"]), int(quality["missing_count"].sum())]
    bars = ax.barh(categories, counts, color=[BLUE, BLUE, GRID], height=0.52)
    ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=5, fontsize=11)
    ax.invert_yaxis()
    ax.set(xlim=(0, max(counts) * 1.20 + 1), xlabel="Count")
    ax.set_title("Missing values and undocumented codes", loc="left", pad=12)
    grid_for(ax, "x")

    ax = axes[1, 0]
    largest = quality.nlargest(6, "iqr_outlier_count").sort_values("iqr_outlier_count")
    bars = ax.barh(largest["variable"], largest["iqr_outlier_count"], color=TEAL, height=0.57)
    ax.bar_label(bars, labels=[f"{n:,.0f}" for n in largest["iqr_outlier_count"]], padding=5)
    ax.set(xlim=(0, largest["iqr_outlier_count"].max() * 1.23), xlabel="Customers flagged")
    ax.set_title("Six fields with the most IQR flags", loc="left", pad=12)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    grid_for(ax, "x")

    ax = axes[1, 1]
    x = np.arange(len(groups))
    width = 0.32
    for offset, key, name, color in [
        (-width / 2, "observed_default_share", "Observed default rate", BLUE),
        (width / 2, "default_recall", "Default recall", ORANGE),
    ]:
        bars = ax.bar(x + offset, groups[key], width, color=color, label=name)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in groups[key]], padding=3)
    group_names = groups["group"].str.split(" (", regex=False).str[0]
    ax.set(xticks=x, xticklabels=[f"{name} (n={n:,})" for name, n in zip(group_names, groups["customers"])],
           ylabel="Rate", ylim=(0, max(0.5, groups["default_recall"].max() * 1.45)))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.set_title("Test outcomes by recorded sex", loc="left", pad=12)
    grid_for(ax, "y")
    save(fig, output / "Q1_data_overview.png",
         "IQR flags are screening counts per field. Records were kept. Subgroup recall uses soft voting at the validation-selected cutoff.")


def plot_baselines(metrics, splits, output):
    """Q2. Compare baseline test scores and pipeline fit time."""
    baseline = metrics.loc[["Logistic regression", "Decision tree"]]
    fig, (ax, time_ax) = new_figure(
        "Q2  /  BASELINE MODELS",
        "Baseline performance and training time",
        f"Stratified split  |  Training {splits['train']:,}  ·  Validation {splits['validation']:,}"
        f"  ·  Test {splits['test']:,}",
        shape=(1, 2),
    )
    keys = ["accuracy", "default_precision", "default_recall", "default_f1"]
    x = np.arange(len(keys))
    for offset, (name, row), color in zip([-0.17, 0.17], baseline.iterrows(), [BLUE, TEAL]):
        values = row[keys].astype(float)
        bars = ax.bar(x + offset, values, 0.32, color=color, label=name)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=4, fontsize=9)
    ax.set(xticks=x, xticklabels=["Accuracy", "Precision", "Recall", "F1"],
           ylabel="Test score", ylim=(0, 1.08), yticks=np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Predictive performance", loc="left", pad=12)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    grid_for(ax, "y")

    bars = time_ax.barh(["Logistic regression", "Decision tree"], baseline["fit_seconds"],
                        color=[BLUE, TEAL], height=0.45)
    time_ax.bar_label(bars, labels=[f"{v:.3f} s" for v in baseline["fit_seconds"]], padding=6)
    time_ax.set(xlabel="Fit time (seconds)", xlim=(0, baseline["fit_seconds"].max() * 1.25))
    time_ax.invert_yaxis()
    time_ax.set_title("Training cost", loc="left", pad=12)
    grid_for(time_ax, "x")
    save(fig, output / "Q2_baseline_comparison.png",
         "Precision, recall and F1 refer to the default class. Fit times include preprocessing and reflect this run.")


def plot_forest_tuning(search, settings, metrics, output):
    """Q3. Display the mean AP and one standard deviation across folds."""
    ranked = search.sort_values("rank_test_score", ascending=False).reset_index(drop=True)
    params = settings["random_forest_best_parameters"]
    label = (
        f"Selected configuration  |  {params['model__n_estimators']} trees"
        f"  ·  max depth {params['model__max_depth']}"
        f"  ·  min leaf {params['model__min_samples_leaf']}"
    )
    fig, (ax, test_ax) = new_figure(
        "Q3  /  ENSEMBLE OPTIMIZATION",
        "Random forest grid search",
        label,
        shape=(1, 2),
    )
    fig.subplots_adjust(left=0.16)
    y = np.arange(len(ranked))
    ax.errorbar(ranked["mean_test_score"], y, xerr=ranked["std_test_score"],
                fmt="none", capsize=3, color="#95A9BA", linewidth=1.5)
    best = ranked["rank_test_score"].eq(1)
    ax.scatter(ranked["mean_test_score"], y, color=np.where(best, ORANGE, BLUE),
               s=np.where(best, 75, 36), zorder=3)
    config_labels = [
        f"{trees}  /  {depth}  /  {leaf}"
        for trees, depth, leaf in zip(
            ranked["param_model__n_estimators"], ranked["param_model__max_depth"],
            ranked["param_model__min_samples_leaf"],
        )
    ]
    config_labels = ["  ".join([s, f"{p:.4f}"]) for s, p in zip(config_labels, ranked["mean_test_score"])]
    ax.set(yticks=y, yticklabels=config_labels, xlabel="Mean cross-validated AP")
    ax.set_title("Trees / depth / leaf · mean AP", loc="left", pad=12)
    grid_for(ax, "x")

    compare = metrics.loc[["Logistic regression", "Decision tree", "Random forest"]]
    bars = test_ax.barh(compare.index, compare["average_precision"], color=[BLUE, TEAL, ORANGE], height=0.5)
    test_ax.bar_label(bars, labels=[f"{v:.4f}" for v in compare["average_precision"]], padding=6)
    test_ax.invert_yaxis()
    test_ax.set(xlim=(0, max(compare["average_precision"]) * 1.22), xlabel="Test average precision")
    test_ax.set_title("Test ranking performance", loc="left", pad=12)
    grid_for(test_ax, "x")
    save(fig, output / "Q3_random_forest_tuning.png",
         "The grid used five stratified training folds. Whiskers show one fold standard deviation. The test set was held out.")


def plot_voting(metrics, thresholds, settings, output):
    """Q4. Separate held-out results from validation sensitivity checks."""
    selected = settings["equal_weight_soft_voting_threshold_selected_by_validation_f1"]
    fig, axes = new_figure(
        "Q4  /  PERFORMANCE EVALUATION",
        "Majority voting, weights and decision thresholds",
        f"Validation chose a soft-voting threshold of {selected:.2f} by maximizing F1 for defaults."
        " The held-out test set evaluates the chosen threshold.",
    )
    fig.subplots_adjust(left=0.17, wspace=0.38)
    ax = axes[0, 0]
    y = np.arange(len(metrics))
    metric_labels = [
        "Logistic regression", "Decision tree", "Random forest", "Hard majority", "Soft · 0.50",
        f"Soft · selected {selected:.2f}",
    ]
    for field, name, color, marker, offset in [
        ("default_precision", "Precision", BLUE, "o", -0.14),
        ("default_recall", "Recall", ORANGE, "^", 0),
        ("default_f1", "F1", TEAL, "s", 0.14),
    ]:
        ax.scatter(metrics[field], y + offset, color=color, label=name, marker=marker, s=44)
    ax.set(yticks=y, yticklabels=metric_labels, xlabel="Score")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Default-class metrics on the test set", loc="left", pad=12)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.20), ncol=3, fontsize=9, borderaxespad=0)
    grid_for(ax, "x")

    ax = axes[0, 1]
    chosen_rows = metrics.iloc[-2:]
    x = np.arange(2)
    for offset, key, display, color in [
        (-0.17, "fn", "Missed defaults", ORANGE),
        (0.17, "fp", "False alarms", BLUE),
    ]:
        bars = ax.bar(x + offset, chosen_rows[key], 0.32, color=color, label=display)
        ax.bar_label(bars, labels=[f"{n:,}" for n in chosen_rows[key]], padding=4)
    ax.set(xticks=x, xticklabels=["Default cutoff · 0.50", f"Validation choice · {selected:.2f}"],
           ylim=(0, chosen_rows[["fn", "fp"]].max().max() * 1.23), ylabel="Customers")
    ax.set_title("Test errors from soft voting", loc="left", pad=12)
    ax.legend(loc="upper right", fontsize=9)
    grid_for(ax, "y")

    equal = thresholds[thresholds["scheme"].eq("Equal weights")].sort_values("threshold")
    weighted = thresholds[thresholds["scheme"].eq("Double forest weight")].sort_values("threshold")
    ax = axes[1, 0]
    for field, name, color in [("default_precision", "Precision", BLUE), ("default_recall", "Recall", ORANGE)]:
        values = equal[field]
        if field == "default_precision":
            # Precision is undefined if no review is triggered. Leave the plot blank there.
            values = values.where((equal["tp"] + equal["fp"]) > 0)
        ax.plot(equal["threshold"], values, label=name, color=color, marker="o", markersize=3)
    ax.axvline(selected, linestyle=":", color=MUTED)
    ax.set(xlabel="Threshold", ylabel="Score", ylim=(0, 1.10))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Precision and recall on validation", loc="left", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.54, 1.02), ncol=2, fontsize=8)
    grid_for(ax, "y")

    ax = axes[1, 1]
    ax.plot(equal["threshold"], equal["default_f1"], color=TEAL, marker="o", markersize=4, linewidth=2)
    ax.plot(weighted["threshold"], weighted["default_f1"], color=PURPLE, linestyle="--",
            marker="x", markersize=5, linewidth=1.5)
    ax.set(xlabel="Threshold", ylabel="Default F1", ylim=(0, 0.72))
    ax.axvline(selected, linestyle=":", color=MUTED)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Voting-weight sensitivity on validation", loc="left", pad=12)
    ax.legend(handles=[
        Line2D([], [], color=TEAL, marker="o", markersize=4, label="Equal weights (1, 1, 1)"),
        Line2D([], [], color=PURPLE, marker="x", linestyle="--", label="Forest weighted twice (1, 1, 2)"),
    ], loc="upper right", fontsize=9)
    grid_for(ax, "y")
    save(fig, output / "Q4_voting_and_thresholds.png",
         "Hard voting requires at least two of three votes. Soft voting applies a threshold to the weighted mean default probability.")


def compare_forests(output, reference, tuned, search, before, ref_time, ref_cut,
                    choices, x_test, y_test, scores):
    """Keep the grid objective, class decision and cutoff selection separate."""
    after = np.array([search.cv_results_[f"split{i}_test_score"][search.best_index_]
                      for i in range(search.n_splits_)])
    pd.DataFrame({"fold": np.arange(1, len(before) + 1), "reference_ap": before,
                  "tuned_ap": after, "difference": after - before}).to_csv(
                      output / "forest_folds.csv", index=False)
    y = y_test.to_numpy()
    base = reference.predict_proba(x_test)[:, 1]
    best = scores["Random forest"]
    rows = []
    for name, pipe, cv, prob, cutoff, seconds in [
            ("Untuned", reference, before, base, ref_cut, ref_time),
            ("Tuned", tuned, after, best, choices["Random forest"], search.refit_time_)]:
        rf = pipe.named_steps["model"]
        for rule, t, prediction in [("Standard", .5, pipe.predict(x_test)),
                                     ("Validation F1", cutoff, prob >= cutoff)]:
            rows.append({"model": name, "rule": rule, "cutoff": t,
                         "trees": rf.n_estimators, "max_depth": rf.max_depth or "Unlimited",
                         "min_leaf": rf.min_samples_leaf,
                         "total_nodes": sum(tree.tree_.node_count for tree in rf.estimators_),
                         "mean_depth": np.mean([tree.get_depth() for tree in rf.estimators_]),
                         "mean_cv_ap": cv.mean(), "cv_sd": cv.std(), "fit_seconds": seconds,
                         "test_ap": average_precision_score(y, prob),
                         "roc_auc": roc_auc_score(y, prob),
                         "ties_at_half": int(np.count_nonzero(prob == .5)),
                         **measure(y, prediction)})
    pd.DataFrame(rows).to_csv(output / "forest_comparison.csv", index=False)
    weighted = scores["Double forest weight"]
    equal = scores["Equal weights"]
    decisions = np.array([base > .5, best > .5, base >= ref_cut,
                          best >= choices["Random forest"], equal >= choices["Equal weights"],
                          weighted >= choices["Double forest weight"]])
    assert np.array_equal(decisions[0], reference.predict(x_test))
    assert np.array_equal(decisions[1], tuned.predict(x_test))
    # Each sample uses the same row indices across all models. The models are frozen.
    def deltas(idx):
        truth = y[idx]
        calls = decisions[:, idx]
        f1 = 2 * (calls & (truth == 1)).sum(axis=1) / np.maximum(1, calls.sum(axis=1) + truth.sum())
        return [average_precision_score(truth, best[idx]) - average_precision_score(truth, base[idx]),
                f1[1] - f1[0], f1[3] - f1[2], f1[4] - f1[3], f1[5] - f1[3], f1[5] - f1[4]]
    rng = np.random.default_rng(SEED)
    resamples = np.array([deltas(rng.integers(0, len(y), size=len(y))) for _ in range(2000)])
    low, high = np.quantile(resamples, [.025, .975], axis=0)
    pd.DataFrame({"comparison": ["Tuned - untuned AP", "Tuned - untuned F1 (standard)",
                                 "Tuned - untuned F1 (selected)", "Equal - tuned F1 (selected)",
                                 "Weighted - tuned F1 (selected)", "Weighted - equal F1 (selected)"],
                  "difference": deltas(np.arange(len(y))), "lower_95": low, "upper_95": high
                  }).to_csv(output / "paired_intervals.csv", index=False)
    # Descriptive audit only. Age bands have no role in threshold selection.
    group_rows = []
    age = x_test["AGE"].to_numpy()
    sex = x_test["SEX"].to_numpy()
    bands = [("Age", "Under 30", age < 30), ("Age", "30-49", (age >= 30) & (age < 50)),
             ("Age", "50 or older", age >= 50), ("Sex", "Male", sex == 1), ("Sex", "Female", sex == 2)]
    for attribute, group, mask in bands:
        for model, flag in zip(["Tuned RF", "Equal voting", "Weighted voting"], decisions[3:]):
            r = measure(y[mask], flag[mask])
            group_rows.append({"attribute": attribute, "group": group, "model": model,
                               "customers": mask.sum(), "defaults": y[mask].sum(),
                               "false_positive_rate": r["fp"] / max(1, r["fp"] + r["tn"]), **r})
    pd.DataFrame(group_rows).to_csv(output / "subgroup_audit.csv", index=False)


def plot_forest_comparison(output):
    folds = pd.read_csv(output / "forest_folds.csv")
    results = pd.read_csv(output / "forest_comparison.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for label, key, color, marker in [("Untuned", "reference_ap", BLUE, "o"),
                                      ("Tuned", "tuned_ap", ORANGE, "s")]:
        ax.plot(folds.fold, folds[key], marker=marker, color=color, label=label, lw=2)
    ax.set(xlabel="Training fold", ylabel="Average precision", xticks=folds.fold)
    ax.set_title("Ranking across five folds", fontsize=13, pad=10)
    ax.margins(y=.25)
    ax.legend(ncol=2, loc="lower left", fontsize=9)
    grid_for(ax, "y")
    for j, color in enumerate([BLUE, ORANGE]):
        part = results.iloc[j*2:j*2+2]
        bars = bx.bar(np.arange(2) + (j-.5)*.36, part.default_f1, .34, color=color)
        bx.bar_label(bars, fmt="%.4f", padding=3, fontsize=10)
    bx.set(xticks=[0,1], xticklabels=["Standard rule", "Selected cutoff"], ylabel="Default F1",
           ylim=(0, .64))
    bx.set_title("Test F1 by decision rule", fontsize=13, pad=10)
    grid_for(bx, "y")
    fig.savefig(output / "figures" / "Q3_forest_comparison.png", dpi=190)
    plt.close(fig)



def report_checks(x_train,y_train,x_valid,y_valid,x_test,y_test,models,reference,test_labels,output):
    """Extra checks for the extended report. Hold the grid and the test rules fixed."""
    print("Checking training distributions, model fit and validation importance...",flush=True)
    rows=[]
    for stage,x,y in [('Train',x_train,y_train),('Validation',x_valid,y_valid),('Test',x_test,y_test)]:
        rows.append(dict(split=stage,n=len(y),defaults=int(y.sum()),non_defaults=int((1-y).sum())))
    pd.DataFrame(rows).to_csv(output/'split_counts.csv',index=False)
    x_train[NUMERIC].describe().T.to_csv(output/'training_summary.csv')
    x_train[NUMERIC].corr(method='spearman').to_csv(output/'training_spearman.csv')
    band=pd.cut(x_train['PAY_0'],[-np.inf,0,1,2,np.inf],labels=['At most 0','1','2','3 or higher'])
    by_status=y_train.groupby(band,observed=True).agg(['size','sum','mean'])
    by_status.to_csv(output/'training_status.csv')
    fit=[]
    for name,model in [('Reference',reference),*models.items()]:
        record={'model':name}
        for role,x,y in [('train',x_train,y_train),('validation',x_valid,y_valid),('test',x_test,y_test)]:
            record[role+'_ap']=average_precision_score(y,model.predict_proba(x)[:,1])
        fit.append(record)
    pd.DataFrame(fit).to_csv(output/'ranking_by_split.csv',index=False)
    # Use a common permutation in each block, preserving relationships inside it.
    groups={'Repayment status':['PAY_0',*[f'PAY_{i}' for i in range(2,7)]],
            'Bill amounts':[f'BILL_AMT{i}' for i in range(1,7)],
            'Payment amounts':[f'PAY_AMT{i}' for i in range(1,7)],
            'Credit limit':['LIMIT_BAL'],'Demographics':['AGE','SEX','MARRIAGE','EDUCATION']}
    assert sorted(sum(groups.values(),[]))==sorted(FEATURES)
    rng=np.random.default_rng(SEED)
    tuned=models['Random forest']
    base=fit[-1]['validation_ap']
    results=[]
    for repeat in range(1,11):
        perm=rng.permutation(len(y_valid))
        for group,cols in groups.items():
            z=x_valid.copy()
            z[cols]=x_valid.iloc[perm][cols].to_numpy()
            ap=average_precision_score(y_valid,tuned.predict_proba(z)[:,1])
            results.append(dict(group=group,repeat=repeat,original_ap=base,permuted_ap=ap,drop=base-ap))
    imp=pd.DataFrame(results)
    imp.to_csv(output/'validation_permutations.csv',index=False)
    imp.groupby('group')['drop'].agg(['mean','std','min','max']).sort_values('mean',ascending=False).to_csv(output/'block_importance.csv')
    votes=np.column_stack([test_labels[k] for k in MODELS]).sum(axis=1)
    y_test.groupby(votes).agg(['size','sum','mean']).to_csv(output/'vote_counts.csv',index_label='positive_votes')
    print(by_status,fit,flush=True)




def report_figures(folder):
    """Draw single-purpose figures and compute illustrative error costs from the saved counts."""
    def read(name):
        return pd.read_csv(folder/(name+'.csv'))
    out=folder/'figures'
    out.mkdir(parents=True,exist_ok=True)
    def panel(width=7.6,height=2.6):
        fig,ax=plt.subplots(figsize=(width,height),layout='constrained')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=GRID,lw=.8)
        ax.tick_params(labelsize=10)
        return fig,ax
    def end(fig,key):
        fig.savefig(out/('report_'+key+'.png'),dpi=240)
        plt.close(fig)
    def bars(key,cats,values,decimals=1):
        fig,a=panel()
        rect=a.bar(cats,values,width=.56,color=[BLUE]*(len(values)-1)+[TEAL])
        a.bar_label(rect,labels=[f'{v:.{decimals}f}%' for v in values],padding=4,fontsize=11)
        a.set_ylim(0,1.21*max(values)); a.yaxis.set_major_formatter(PercentFormatter(100,0))
        end(fig,key)
    s=read('training_status')
    bars('history',s.iloc[:,0].astype(str),100*s['mean'])
    d=read('forest_folds')
    f,a=panel()
    for label,col,mark,k in [('Tuned',TEAL,'o','tuned_ap'),('Untuned',BLUE,'s','reference_ap')]:
        a.plot(d.fold,d[k],color=col,marker=mark,lw=2,label=label)
    a.set(xticks=d.fold,xticklabels=['Fold '+str(n) for n in d.fold],ylim=(.5,.60),ylabel='Average precision')
    a.legend(ncol=2,loc='upper right',fontsize=10);end(f,'folds')
    d=read('block_importance').sort_values('mean')
    f,a=panel()
    a.grid(False); a.grid(axis='x',color=GRID)
    a.barh(d.group,d['mean'],color=[BLUE]*4+[TEAL],height=.58)
    for i,v in enumerate(d['mean']):
        a.text(max(v,0)+.005,i,f'{v:.4f}',va='center',fontsize=10)
    a.set(xlim=(-.006,d['mean'].max()*1.29),xlabel='Mean decrease in validation AP')
    end(f,'permutation')
    d=read('vote_counts')
    bars('votes',['No votes','One vote','Two votes','Three votes'],100*d['mean'])
    d=read('validation_thresholds')
    e=d[d.scheme=='Equal weights']
    f,a=panel(height=2.95)
    for name,col,mark in [('Precision',BLUE,'o'),('Recall',ORANGE,'s'),('F1',TEAL,'D')]:
        vals=e['default_'+name.lower()].where((e.tp+e.fp)>0) if name=='Precision' else e['default_'+name.lower()]
        a.plot(e.threshold,vals,color=col,marker=mark,markersize=3.5,lw=1.9,label=name)
    a.axvline(.25,color=MUTED,ls=':',lw=1.3)
    a.set(xlim=(.04,.91),ylim=(0,1.06),xticks=[.05,.15,.25,.35,.45,.55,.65,.75,.85],xlabel='Decision threshold')
    a.yaxis.set_major_formatter(PercentFormatter(1,0))
    a.legend(ncol=3,loc='upper center',fontsize=9,facecolor='white',frameon=True,framealpha=1)
    end(f,'threshold')
    d=read('matched_thresholds_test')
    f,a=panel(height=2.7)
    for i,row in d.iterrows():
        a.scatter(row.fp,row.tp,s=54,color=TEAL if i==2 else BLUE)
        a.annotate(['Logistic regression','Decision tree','Tuned forest','Equal vote','Weighted vote'][i],
                   (row.fp,row.tp),xytext=[(-6,-16),(-7,-16),(7,3),(-9,-1),(9,0)][i],
                   ha='right' if i in [0,1,3] else 'left',textcoords='offset points',fontsize=10)
    a.set(xlim=(460,980),ylim=(660,795),xlabel='False alarms',ylabel='Defaults detected')
    end(f,'workload')
    b=read('paired_intervals').iloc[::-1]
    f,a=panel(height=3.2)
    a.grid(False); a.grid(axis='x',color=GRID)
    a.axvline(0,ls='--',color=MUTED,lw=1)
    names=['Weighted vs equal','Weighted vs tuned','Equal vs tuned','Tuned vs untuned','Tuned vs untuned, fixed','AP, tuned vs untuned']
    for i,row in enumerate(b.itertuples()):
        shade=BLUE if row.lower_95<=0<=row.upper_95 else TEAL
        a.hlines(i,row.lower_95,row.upper_95,color=shade,lw=2)
        a.plot(row.difference,i,'o',color=shade)
    a.set(yticks=range(6),yticklabels=names,xlabel='Difference in score with 95% paired intervals',ylim=(-.65,5.65))
    end(f,'intervals')
    records=[]
    for _,row in d.iterrows():
        records.append({'model':row.model,'alerts':row.tp+row.fp,'fp':row.fp,'fn':row.fn,
                        **{f'cost_ratio_{r}':row.fp+r*row.fn for r in (1,2,3,5)}})
    pd.DataFrame(records).to_csv(folder/'illustrative_costs.csv',index=False)
    f,a=panel()
    x=np.linspace(1,4,100)
    for j,(name,c,ls) in enumerate([('Tuned forest',BLUE,'-'),('Equal vote',ORANGE,'--'),('Weighted vote',TEAL,':')]):
        a.plot(x,records[j+2]['fp']+x*records[j+2]['fn'],color=c,lw=2,ls=ls,label=name)
    a.set(xlabel='Cost of one missed default in units of one false alarm',ylabel='Total cost units')
    a.legend(loc='upper left',fontsize=9)
    end(f,'cost')



def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    script_directory = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=script_directory / INPUT_NAME)
    parser.add_argument("--output", type=Path, default=script_directory / "results")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel grid-search workers.")
    args = parser.parse_args()
    data = load_data(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    labels, quality = audit_data(data, args.output)
    print(f"Q1 | Dataset: {len(data):,} customers and {len(FEATURES)} input features", flush=True)
    print(labels.to_string(index=False, float_format=lambda value: f"{value:.4f}"), flush=True)

    # Map categories outside the two documented ranges to a missing-value marker.
    # Use ID for the audit only.
    x = data[FEATURES].copy()
    x["EDUCATION"] = x["EDUCATION"].where(x["EDUCATION"].isin([1, 2, 3, 4]))
    x["MARRIAGE"] = x["MARRIAGE"].where(x["MARRIAGE"].isin([1, 2, 3]))
    y = data[TARGET].astype(int)

    # Reserve 20% for testing and 20% for validation. Fit on the remaining 60%.
    x_develop, x_test, y_develop, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=SEED
    )
    x_train, x_valid, y_train, y_valid = train_test_split(
        x_develop, y_develop, test_size=0.25, stratify=y_develop, random_state=SEED
    )
    print("Q2–Q3 | Training baselines and tuning 8 forest configurations with 5-fold CV...", flush=True)
    models, fit_times, search, search_seconds, reference, before, ref_time = fit_models(x_train, y_train, args.jobs)
    print("Q4 | Evaluating voting and thresholds, then generating figures...", flush=True)
    valid_probs = np.column_stack([models[name].predict_proba(x_valid)[:, 1] for name in MODELS])
    threshold_table, choices = select_threshold(y_valid, valid_probs)
    threshold = choices["Equal weights"]
    voting_grid = threshold_table[threshold_table["scheme"].isin(["Equal weights", "Double forest weight"])]
    threshold_table.to_csv(args.output / "validation_thresholds.csv", index=False)

    # The reference is kept outside the three-member ensemble.
    reference_validation = reference.predict_proba(x_valid)[:, 1]
    ref_grid = pd.DataFrame([{"threshold": t, **measure(y_valid, reference_validation >= t)}
                             for t in THRESHOLDS])
    ref_grid["distance"] = (ref_grid.threshold - .50).abs().round(3)
    ref_cut = float(ref_grid.sort_values(["default_f1", "distance", "threshold"],
                         ascending=[False, True, True]).iloc[0]["threshold"])
    ref_grid["selected"] = ref_grid.threshold == ref_cut
    ref_grid.drop(columns="distance").to_csv(args.output / "reference_validation.csv", index=False)
    # The hard vote requires two or more positive predictions.
    # Soft voting averages probabilities before applying the cutoff.
    test_probs = {name: models[name].predict_proba(x_test)[:, 1] for name in MODELS}
    test_labels = {name: models[name].predict(x_test) for name in MODELS}
    vote_share = np.column_stack(list(test_labels.values())).mean(axis=1)
    majority = (vote_share > 0.50).astype(int)
    soft_scores = np.column_stack(list(test_probs.values())).mean(axis=1)
    test_labels["Majority voting"] = majority
    test_labels["Soft voting (0.50)"] = soft_scores >= 0.50
    test_labels[f"Soft voting (validation threshold {threshold:.2f})"] = soft_scores >= threshold

    rows = []
    for name, prediction in test_labels.items():
        # Hard voting uses vote share for ranking. Both soft cutoffs use the same scores.
        scores = test_probs.get(name, vote_share if name == "Majority voting" else soft_scores)
        rows.append(
            {
                "model": name,
                **measure(y_test, prediction),
                "roc_auc": roc_auc_score(y_test, scores),
                "average_precision": average_precision_score(y_test, scores),
                "fit_seconds": fit_times.get(name, np.nan),
            }
        )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.output / "test_metrics.csv", index=False)
    grid_results = pd.DataFrame(search.cv_results_)
    grid_results.to_csv(args.output / "random_forest_grid_search.csv", index=False)

    # Compare continuous scores under an identical cutoff-selection protocol.
    matched = []
    extended_scores = {**test_probs, "Equal weights": soft_scores,
                       "Double forest weight": np.average(np.column_stack(list(test_probs.values())), axis=1, weights=[1, 1, 2])}
    for name, prob in extended_scores.items():
        cutoff = choices[name]
        matched.append({"model": name, "threshold": cutoff,
                        **measure(y_test, prob >= cutoff),
                        "average_precision": average_precision_score(y_test, prob),
                        "roc_auc": roc_auc_score(y_test, prob)})
    pd.DataFrame(matched).to_csv(args.output / "matched_thresholds_test.csv", index=False)

    report_checks(x_train,y_train,x_valid,y_valid,x_test,y_test,models,reference,test_labels,args.output)
    # Compare errors by recorded sex for both voting rules.
    # Observed differences do not identify causes.
    groups = []
    for code, group_name in {1: "Male (UCI code 1)", 2: "Female (UCI code 2)"}.items():
        mask = x_test["SEX"].eq(code).to_numpy()
        if mask.any():
            group_y = y_test.iloc[mask]
            for rule, pred in [("Hard majority", majority), ("Equal weights", soft_scores >= threshold)]:
                stats = measure(group_y, pred[mask])
                groups.append({"rule": rule, "group": group_name, "customers": len(group_y),
                               "observed_default_share": group_y.mean(),
                               "false_positive_rate": stats["fp"] / (stats["fp"] + stats["tn"]), **stats})
    group_metrics = pd.DataFrame(groups)
    group_metrics.to_csv(args.output / "test_group_metrics.csv", index=False)

    print("Q3 and Q4 | Comparing forests and computing paired intervals...", flush=True)
    compare_forests(args.output, reference, models["Random forest"], search, before,
                    ref_time, ref_cut, choices, x_test, y_test, extended_scores)
    settings = {
        "forest_reference": {"n_estimators": reference.named_steps["model"].n_estimators,
                             "max_depth": reference.named_steps["model"].max_depth,
                             "min_samples_leaf": reference.named_steps["model"].min_samples_leaf,
                             "validation_cutoff": ref_cut},
        "paired_bootstrap": {"resamples": 2000, "seed": SEED, "unit": "test customer",
                             "method": "paired percentile 95%, fixed scores and cutoffs"},
        "grid_workers": args.jobs,
        "data_source": "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients",
        "random_seed": SEED,
        "split_sizes": {"train": len(y_train), "validation": len(y_valid), "test": len(y_test)},
        "cross_validation": "5-fold stratified CV on training data, scored by average precision",
        "random_forest_best_parameters": search.best_params_,
        "random_forest_mean_cv_average_precision": search.best_score_,
        "random_forest_search_total_seconds_including_refit": search_seconds,
        "equal_weight_soft_voting_threshold_selected_by_validation_f1": threshold,
        "ensemble_member_order": MODELS,
        "validation_selected_thresholds": choices,
        "threshold_grid": THRESHOLDS,
    }
    (args.output / "experiment_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    save_evaluation_plots(args.output, y_test, majority, {**test_probs, "Equal-weight soft voting": soft_scores}, voting_grid, threshold)

    # Use the same run for all figures and result tables.
    figures = args.output / "figures"
    figures.mkdir(exist_ok=True)
    indexed_metrics = metrics.set_index("model")
    plot_data_overview(labels, quality, group_metrics[group_metrics["rule"] == "Equal weights"].reset_index(drop=True), figures)
    plot_baselines(indexed_metrics, settings["split_sizes"], figures)
    plot_forest_tuning(grid_results, settings, indexed_metrics, figures)
    plot_voting(indexed_metrics, voting_grid, settings, figures)
    plot_forest_comparison(args.output)
    report_figures(args.output)
    print("\nTest results")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nResults saved to {args.output.resolve()}")
    print(f"Q1–Q4 figures saved to {figures.resolve()}")


if __name__ == "__main__":
    main()

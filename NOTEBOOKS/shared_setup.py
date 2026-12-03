"""Shared data, folds and metrics for all three individual notebooks.

Usage, from a notebook in NOTEBOOKS/:

    from shared_setup import load_training_data, get_folds, score

    X, y, event_ids = load_training_data()
    X = X.drop(columns="question")  # all three models leave out the question text
    for fit_rows, validation_rows in get_folds(event_ids):
        ...  # fit preprocessing and the model on fit_rows only

Scaling and filling missing values are left to each notebook, and must be fit on
the training part of each fold only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold

SEED = 42
N_FOLDS = 5
MAIN_METRIC = "roc_auc"  # Used to pick the best model
TRAIN_CSV = Path(__file__).resolve().parent.parent / "data" / "train_data.csv"

TARGET = "outcome_yes"
EVENT_ID = "event_id"

# How a market was set up, plus how much was traded on it. Prices and resolution
# details are left out because they give away the answer.
SOURCE_COLUMNS = [
    "question",
    "startDate",
    "endDate",
    "gameStartTime",
    "negRisk",
    "groupItemThreshold",
    "volumeNum",
    "volume1wk",
    "volume1mo",
]


def _to_datetime(column):
    return pd.to_datetime(column, format="mixed", utc=True, errors="coerce")


def _log_dollars(column):
    """Use a log scale because a few markets trade far more than the rest."""
    return np.log1p(column.astype(float).clip(lower=0))


def build_inputs(df):
    """Build the shared input columns.

    Each row is handled on its own and nothing is learned from the data, so this
    gives the same result on any set of markets. Missing values stay missing.
    """
    opened = _to_datetime(df["startDate"])
    planned_end = _to_datetime(df["endDate"])
    planned_days = (planned_end - opened).dt.total_seconds() / 86400
    month_angle = 2 * np.pi * (opened.dt.month - 1) / 12
    weekday_angle = 2 * np.pi * opened.dt.dayofweek / 7

    return pd.DataFrame(
        {
            "question": df["question"].fillna(""),
            "opened_day": (opened - pd.Timestamp("2020-01-01", tz="UTC")).dt.total_seconds() / 86400,
            # Sine and cosine keep December next to January, and Sunday next to Monday.
            "month_sin": np.sin(month_angle),
            "month_cos": np.cos(month_angle),
            "weekday_sin": np.sin(weekday_angle),
            "weekday_cos": np.cos(weekday_angle),
            # An end date before the opening date is an error, so treat it as missing.
            "planned_days": planned_days.where(planned_days >= 0),
            "has_game_time": df["gameStartTime"].notna().astype(float),
            "one_yes_group": df["negRisk"].astype(str).map({"True": 1.0, "False": 0.0}),
            "group_position": df["groupItemThreshold"].astype(float),
            "volume_total": _log_dollars(df["volumeNum"]),
            "volume_week": _log_dollars(df["volume1wk"]),
            "volume_month": _log_dollars(df["volume1mo"]),
        },
        index=df.index,
    )


def load_training_data():
    """Return the inputs, the target (1 = YES, 0 = NO) and the event IDs."""
    df = pd.read_csv(TRAIN_CSV, usecols=SOURCE_COLUMNS + [TARGET, EVENT_ID], low_memory=False)
    return build_inputs(df), df[TARGET], df[EVENT_ID]


def get_folds(event_ids):
    """Return the shared (fit rows, validation rows) pairs. Each event stays in one fold."""
    events = event_ids.unique()
    splitter = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = []
    for fit_index, _ in splitter.split(events):
        in_fit = event_ids.isin(events[fit_index])
        folds.append((np.where(in_fit)[0], np.where(~in_fit)[0]))
    return folds


def score(y_true, yes_score, cutoff=0.5):
    """Return the shared metrics.

    yes_score is the predicted probability of YES. For an SVM, pass the
    decision_function output with cutoff=0.
    """
    yes_score = np.asarray(yes_score)
    predicted = (yes_score > cutoff).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, yes_score),
        "accuracy": accuracy_score(y_true, predicted),
        "balanced_accuracy": balanced_accuracy_score(y_true, predicted),
        "yes_precision": precision_score(y_true, predicted, zero_division=0),
        "yes_recall": recall_score(y_true, predicted),
    }

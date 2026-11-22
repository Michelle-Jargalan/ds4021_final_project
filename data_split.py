import json
import os

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
SOURCE_CSV = os.path.join(DATA_DIR, "polymarket_markets.csv")
TRAIN_CSV = os.path.join(DATA_DIR, "train_data.csv")
REPORT_CSV = os.path.join(DATA_DIR, "report_data.csv")
REPORT_SIZE = 0.20
RANDOM_STATE = 42

TARGET_COL = "outcome_yes"
YES_NO_OUTCOMES = ["Yes", "No"]
YES_PRICES = ["1", "0"]
NO_PRICES = ["0", "1"]


def parse_json_list(value):
    """Parse a JSON-encoded list string; return None for missing/invalid values."""
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def filter_resolved_yes_no(df):
    """Keep closed Yes/No markets that resolved cleanly, and add the 1/0 target."""
    outcomes = df["outcomes"].map(parse_json_list)
    prices = df["outcomePrices"].map(parse_json_list)
    closed = df["closed"].astype(str) == "True"

    is_yes_no = outcomes.map(lambda o: o == YES_NO_OUTCOMES)
    is_yes = prices.map(lambda p: p == YES_PRICES)
    is_no = prices.map(lambda p: p == NO_PRICES)

    mask = is_yes_no & closed & (is_yes | is_no)
    filtered = df[mask].copy()
    filtered[TARGET_COL] = is_yes[mask].astype(int)
    return filtered


if not (os.path.exists(TRAIN_CSV) and os.path.exists(REPORT_CSV)):
    df = pd.read_csv(SOURCE_CSV, low_memory=False)
    df = filter_resolved_yes_no(df)

    train_df, report_df = train_test_split(
        df,
        test_size=REPORT_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COL],
    )

    if not os.path.exists(TRAIN_CSV):
        train_df.to_csv(TRAIN_CSV, index=False)
    if not os.path.exists(REPORT_CSV):
        report_df.to_csv(REPORT_CSV, index=False)

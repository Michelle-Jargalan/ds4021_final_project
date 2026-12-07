"""Build the corrected reporting set used in the final evaluation.

Our instructor asked us to use the original reporting set from the prerequisite,
keep only the eligible Yes/No markets, and exclude every market that any group
member used for training or model selection. This script does exactly that:

1. Read the original reporting set (20% of all markets, split on November 17)
   directly from the commit that first added it to the repository.
2. Keep the eligible Yes/No markets, using the same rule that built the
   training set (filter_resolved_yes_no in data_split.py).
3. Drop every market whose id appears in the current training set.

It saves the corrected set and a log of every excluded market with the reason.

Run from the repository root: python build_corrected_reporting_set.py
It needs git and the repository's full history (a git clone).
"""
import io
import subprocess

import pandas as pd

from data_split import TARGET_COL, YES_NO_OUTCOMES, filter_resolved_yes_no, parse_json_list

ORIGINAL_COMMIT = "d73b69a"  # "report data", November 17
ORIGINAL_PATH = "data/report_data.csv"
ORIGINAL_BLOB = "017ea340d21f75414fc19174e61211f02c42ce39"  # git object ID of that file
TRAIN_CSV = "data/train_data.csv"
CORRECTED_CSV = "data/report_data_corrected.csv"
EXCLUSIONS_CSV = "OUTPUT/reporting_set_exclusions.csv"


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


# 1. Read the original reporting set from the commit history
blob = git("rev-parse", f"{ORIGINAL_COMMIT}:{ORIGINAL_PATH}").decode().strip()
if blob != ORIGINAL_BLOB:
    raise RuntimeError(f"Expected file {ORIGINAL_BLOB} at {ORIGINAL_COMMIT}, found {blob}")
original = pd.read_csv(io.BytesIO(git("show", f"{ORIGINAL_COMMIT}:{ORIGINAL_PATH}")), low_memory=False)
train_ids = pd.read_csv(TRAIN_CSV, usecols=["id"])["id"]

# 2. Keep the eligible Yes/No markets
eligible = filter_resolved_yes_no(original)

# 3. Drop markets that are in the training set
in_training = eligible["id"].isin(train_ids)
corrected = eligible[~in_training]

# Reason each excluded market was removed, checked in the same order as the rule
outcomes = original["outcomes"].map(parse_json_list)
reason = pd.Series("", index=original.index)
reason.loc[outcomes.map(lambda o: o != YES_NO_OUTCOMES)] = "not_yes_no"
reason.loc[(reason == "") & (original["closed"].astype(str) != "True")] = "not_closed"
reason.loc[(reason == "") & ~original.index.isin(eligible.index)] = "not_resolved_cleanly"
reason.loc[eligible.index[in_training.to_numpy()]] = "in_training_set"

exclusions = original.loc[reason != "", ["id", "event_id", "question"]].assign(reason=reason[reason != ""])

# Checks: every market is kept or logged once, and none of the kept ones are in training
assert len(corrected) + len(exclusions) == len(original)
assert not corrected["id"].isin(train_ids).any()

corrected.to_csv(CORRECTED_CSV, index=False)
exclusions.to_csv(EXCLUSIONS_CSV, index=False)

print(f"Original reporting set (commit {ORIGINAL_COMMIT}): {len(original):,} markets")
print(exclusions["reason"].value_counts().to_string())
print(f"Eligible Yes/No markets: {len(eligible):,}")
print(f"Corrected reporting set: {len(corrected):,} markets "
      f"({corrected[TARGET_COL].mean():.1%} YES), saved to {CORRECTED_CSV}")
print(f"Excluded markets with reasons saved to {EXCLUSIONS_CSV}")

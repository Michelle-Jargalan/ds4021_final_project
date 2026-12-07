# DS4021 Machine Learning Final Project

### Authors: Max Guryan, Michelle Jargalan, and Kavan Wills

[CLICK HERE ](https://docs.google.com/document/d/1P2uIGn_ojo2I9igLyMkE7bxGcoA1xyxvQNXMytXRNTU/edit?usp=sharing) to view our project pre-req file.

## Repository contents

This repository holds our DS 4021 final project: predicting whether a closed Yes/No Polymarket market resolved YES, using market timing, market setup and trading volume.

## Software and platform

- Python 3.12 or newer required (notebooks were run on Python 3.12.11 and 3.13)
- Jupyter notebooks, run in VS Code with the Jupyter extension and an ipykernel kernel
- Packages (pinned in `requirements.txt`): pandas, numpy, scikit-learn, matplotlib, PyTorch (`torch`), kagglehub, ipykernel, ipython
- Operating system: macOS (all three members); the code has no OS-specific steps

## Map of the repository

```
ds4021_final_project/
├── README.md
├── final_report.pdf                  # 2-page final report
├── requirements.txt                  # package versions
├── kaggle_download.py                # downloads the raw data to data/polymarket_markets.csv (not in git, 202 MB)
├── data_split.py                     # creates the training and reporting sets from the raw data
├── build_corrected_reporting_set.py  # builds the corrected reporting set from the original (Nov 17) reporting set
├── data/
│   ├── train_data.csv                # training set (16,459 markets)
│   ├── report_data_corrected.csv     # reporting set used in the final evaluation (837 markets)
│   └── report_data.csv               # November 22 reporting set (4,115 markets, kept for reference, not used)
├── NOTEBOOKS/
│   ├── shared_setup.py               # shared inputs, CV folds and metrics for all models
│   ├── descriptive_analysis.ipynb    # exploratory plots and summary statistics
│   ├── nn_model_guryan.ipynb         # neural network (Max)
│   ├── ds4021_final_project_michelle.ipynb                 # random forest and gradient boosting (Michelle)
│   ├── DS4021-Final-Project-Individual-Component(7).ipynb  # logistic regression and SVM (Kavan)
│   └── final_reporting_set_evaluation.ipynb                # best model fit on all training data, scored on the reporting set
└── OUTPUT/
    ├── README.md                     # what is in this folder
    ├── cv_results.csv                # cross-validated scores of each group member's chosen model
    └── reporting_set_exclusions.csv  # every excluded original reporting market and the reason
```

The raw dataset, `polymarket_markets.csv` (202 MB), is too large to push to GitHub, so it is not in this repository. It can be downloaded from the [Polymarket Prediction Markets](https://www.kaggle.com/datasets/ismetsemedov/polymarket-prediction-markets) dataset on Kaggle. `kaggle_download.py` downloads it and saves it to `data/polymarket_markets.csv`. The training and reporting sets that the notebooks use are already in `data/`, so the raw dataset is only needed to rerun `data_split.py`.

## Group member responsibilities

| Member | Modeling task (Individual Component option) | Notebook |
|---|---|---|
| Max Guryan | Option 3: neural network in PyTorch | `nn_model_guryan.ipynb` |
| Michelle Jargalan | Option 2: bagging (random forest) and boosting (histogram gradient boosting) | `ds4021_final_project_michelle.ipynb` |
| Kavan Wills | Option 1: L2-penalized logistic regression and linear SVM | `DS4021-Final-Project-Individual-Component(7).ipynb` |

## Setup

Requires Python 3.12 or newer (developed on Python 3.13). Check your version with `python3 --version`.

1. Create a virtual environment: `python3 -m venv .venv` (Windows: `python -m venv .venv`)
2. Activate it:
   - macOS/Linux: `source .venv/bin/activate`
   - Windows: `.venv\Scripts\activate`
3. Install packages: `pip install -r requirements.txt`
4. Open the notebook and select the `.venv` kernel.

## Split history and final evaluation

This is a section to explain some discrepancies regarding our original holdout set. We are aware that retaining the original holdout set is important to this project, so this section along with our discussion with Professor Rasero is here for documentation and grading context.

Our submitted prerequisite document from November 17 describes the original 80/20 split of all 100,795 markets, with 20,159 markets reserved for reporting. Professor Rasero did not approve this original submission because our dataset (both the training and reporting sets) did not have a proper outcome feature. The outcome feature needed to be created, and the dataset needed to be reduced to only Yes/No markets. 

On November 22, when we updated the outcome variable as per Professor Rasero's request, we restarted the split from scratch instead of filtering the existing November 17 training and reporting sets. We filtered the full dataset to 20,574 eligible Yes/No markets and made a new 80/20 split. That split contained 16,459 training markets and 4,115 reporting markets. The revised reporting set was created before Professor Rasero marked the prerequisite complete on November 22, and we did not use it for training or model selection. 

The prerequisite PDF still describes the November 17 split. We didn't realize the discrepancy until Dec 3 when we were working on our individual components. All three individual notebooks ended up using the November 22 training set. The November 22 training and reporting sets had no market IDs in common with each other. 3,279 markets from the November 17 reporting set were assigned to training in the November 22 split. These 3,279 markets were part of the training set for every model, so they cannot be used to evaluate the final model.

We disclosed this issue to Professor Rasero on Dec 5. To stay as close to the prerequisite as possible while avoiding data leakage, he asked us to evaluate the final model on the original November 17 reporting set, keep only the eligible Yes/No markets, and exclude every market that any group member used for training or model selection. `build_corrected_reporting_set.py` builds this set from the original file in the repository's history (commit d73b69a). Of the 20,159 original reporting markets, 4,116 are eligible Yes/No markets. 3,279 of those are in the training set and were removed, which leaves 837 markets in `data/report_data_corrected.csv`. `OUTPUT/reporting_set_exclusions.csv` lists every excluded market and the reason. The final evaluation notebook uses only this corrected set. The November 22 reporting set (`data/report_data.csv`) is kept for reference but is not used. 

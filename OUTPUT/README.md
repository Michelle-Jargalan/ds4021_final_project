# OUTPUT

Saved outputs from the notebooks in `NOTEBOOKS/`. All other figures and tables are shown inline in the notebooks.

- `cv_results.csv`: mean 5-fold cross-validated scores and chosen settings of each group member's model, saved by `final_reporting_set_evaluation.ipynb` (section 2). Table 1 of `final_report.pdf` comes from this file.
- `reporting_set_exclusions.csv`: every market in the original (November 17) reporting set that was left out of the corrected reporting set, with the reason (`not_yes_no`, `not_closed`, `not_resolved_cleanly` or `in_training_set`). Saved by `build_corrected_reporting_set.py`.

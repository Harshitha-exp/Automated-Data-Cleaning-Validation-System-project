> **Note:** after integration the code moved to `modules/module2_cleaning/src/` and the tests to `modules/module2_cleaning/tests/`. Where this file says repo root, read that folder. The whole pipeline is described in `../README.md`.

# ML-Based Imputation (Module 2, Person 3)

Fills missing values by learning from the other columns, and checks which method works best
for each column. The statistical fill from Person 2 (`impute_stats.py`) is the baseline.

## Files
- `impute_ml.py`
  - `impute_ml(df, schema, method, config, columns, evaluation)` -> `(cleaned_df, log)`
  - `evaluate_imputers(df, schema, config, columns, methods, ...)` -> `{column: result}`
  - `comparison_section(evaluation)` -> plain dict for the imputer comparison part of the log
  - `comparison_table(evaluation)` -> small table for reading
- `tests/test_impute_ml.py`: 29 tests
- `ds_config.yaml` / `ds_config.py`: new `ml_imputation:` section (additive, checked on load)
- `requirements.txt`: adds scikit-learn

## Setup and tests
    pip install -r requirements.txt pytest
    pytest

## Use
    import impute_ml as iml
    from ds_schema_stub import basic_schema

    schema = basic_schema(df)
    evaluation = iml.evaluate_imputers(df, schema)       # hide known values, fill, measure
    print(iml.comparison_table(evaluation))              # which method wins, per column
    cleaned, log = iml.impute_ml(df, schema, method="auto", evaluation=evaluation)

Quick look from the terminal: `python impute_ml.py data.csv`

## The three methods
| Method | How it fills | Numbers | Categories |
|---|---|---|---|
| knn | copies from the most similar rows (`KNNImputer`, 5 neighbours, closer rows count more) | yes | nearest rows vote (`KNeighborsClassifier`) |
| regression | one model per column on the other columns | Ridge regression | logistic regression |
| iterative | columns predict each other in rounds (`IterativeImputer` with `BayesianRidge`) | yes | gaps in the predictors are filled this way, then logistic regression |

`method="auto"` (the default) fills each column with its winner. The statistical baseline is
one of the candidates, so ML is only used where it earns its place.

## How a column is checked
1. Hide 10% of its known values (same hidden values for every method, using Person 2's `mask_known_values`).
2. Fill them with the statistical baseline and with each ML method.
3. Measure the error: MAE (or RMSE, `selection_metric`) for numbers, accuracy for categories.
4. Lowest error wins. Anything within 1% (`tie_tolerance`) of the best counts as a tie and the
   simpler method wins (statistical, regression, knn, iterative, in that order).
The check runs on a random sample of at most 20,000 rows, so it stays quick on big files.

## Behaviour
- Never changes the input. Returns a cleaned copy and a log.
- Known values are never touched. No identifiers, personal data, dates or free text are
  filled, and none are used as predictors.
- Predictions stay inside the known range (and the schema min/max if given), whole-number
  columns are rounded, categories come from the known categories.
- Skewed non-negative columns (money, acres) are modelled on a log scale, so the model
  cannot predict negative money.
- A category column with more than 50 values (`max_target_levels`) is left to the statistical fill.
- Fill values are never written to the log, only counts and method names.
- One broken column is logged as an `error` and the rest carry on.

## Log entries (step `impute_ml`)
Same shape as Person 2's: `{"step", "column", "action", ...}`.
- `marker_to_null`: values like N/A turned into real gaps
- `imputer_comparison`: per column, the scores of every method, the winner, `improvement_vs_baseline`
- `imputer_comparison_summary` (column `null`): how many columns each method won
- `method_selected`: only when the statistical fill was used instead of ML (with `selected_by`)
- `filled_missing`: `n_changed`, `method`, `selected_by` (evaluation | requested | fallback), `n_features`,
  `features`, `train_rows`, `log_scale`, `n_clipped`
- `skipped` (with `reason`) and `error`

## Result on the RMA Cause-of-Loss data (first 100,000 rows)
Error when hiding known values (lower is better; categories show accuracy, higher is better):

| Column | Statistical | KNN | Regression | Iterative | Winner |
|---|---|---|---|---|---|
| Payment acreage (MAE) | 7,857 | 2,827 | 7,443 | 7,454 | knn (64% less error) |
| Payment indemnity (MAE) | 87,853 | 58,700 | 73,785 | 73,683 | knn (33% less) |
| Liability (MAE) | 157,900 | 93,781 | 177,123 | 176,998 | knn (41% less) |
| Subsidy (MAE) | 21,825 | 10,042 | 18,969 | 18,952 | knn (54% less) |
| Cause of loss (accuracy) | 33% | 39% | 41% | 41% | regression |
| Month (accuracy) | 13% | 14% | 16% | 16% | regression (barely better than chance) |
| State name (accuracy) | 45% | 97% | 99.9% | 99.9% | regression |
| County name (152 values), Commodity (84 values) | 7%, 20% | not tried | not tried | not tried | statistical (more than 50 values) |

Notes:
- The only real gaps in this file are in County name (375 rows, all County code 999). ML cannot
  fill it (152 different names in these rows, above the limit of 50), so the statistical fill does it. The table above shows what the
  ML methods do on columns where known values are hidden.
- Regression loses to the statistical fill on Liability: the relationship is not linear. KNN does
  well on the money columns because similar rows (same crop, cause, year) have similar amounts.
- State and State name predict each other almost perfectly; that is a real relationship in the data, not leakage.
- Run time on 100,000 rows: about 24 seconds for the comparison plus the fill.

## Assumptions to confirm with the team
- **Schema** (Person 1): this follows the stub in `ds_schema_stub.py` (`type`, `semantic`, `min`, `max`). If the real schema changes those keys, only `col_info` use in `_prepare` needs updating.
- **Log format** (Person 4): this follows Person 2's entries. If `cleaning_log.json` wants a different shape, change `_log_entry` and `comparison_section`.
- **Order in the orchestrator**: `impute_ml(method="auto")` already falls back to the statistical fill
  for columns ML cannot do, so the orchestrator can call it alone. Calling `impute_statistical` first would leave nothing for ML to fill.
- **Config**: the `ml_imputation` section was added to the shared `ds_config.yaml` / `ds_config.py` (additive; no existing setting changed).

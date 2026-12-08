> **Note:** after integration the code moved to `modules/module2_cleaning/src/` and the tests to `modules/module2_cleaning/tests/`. Where this file says repo root, read that folder. The whole pipeline is described in `../README.md`.

# ML-Based Imputation: Module 2, Person 3 (ML Engineer)

Branch: `ML-Based-Imputation` (created from `takyituffourd-creator-person2-module2`)

This document explains what was added on this branch, how to run it, and what the
other files in the repository are, so a new reader can find their way around.

---

## 1. What this branch adds

Module 2 cleans a dataset. Person 3's part is the machine-learning way of filling
missing values, and a check of whether it actually beats the simple statistical fill.

| Spec item | Where it is |
|---|---|
| KNN imputer, regression imputer, iterative imputer | `impute_ml.py` |
| Choose the method per column | `impute_ml(..., method="auto")` |
| Check it works: hide known values, impute them, measure the error | `evaluate_imputers(...)` |
| Compare against the statistical baseline and report which wins | `scores`, `winner`, `improvement_vs_baseline` per column |
| Output: imputed dataset + comparison section for the log | `impute_ml` returns `(cleaned_df, log)`; `comparison_section(...)` |
| Key functions `impute_ml(df, schema, method)` and `evaluate_imputers(df, schema)` | both in `impute_ml.py` |

### Files added or changed

| File | Change | What it is |
|---|---|---|
| `impute_ml.py` | new | The ML imputers, the evaluation and the log output |
| `tests/test_impute_ml.py` | new | 29 tests |
| `person3_mod2.md` | new | Short technical notes and the results on the RMA data |
| `README_ML_IMPUTATION.md` | new | This file |
| `ds_config.yaml` | changed (added) | New `ml_imputation:` section with every ML setting |
| `ds_config.py` | changed (added) | Accepts and checks the new section; unknown or wrong settings give a clear error |
| `requirements.txt` | changed (added) | `pandas`, `numpy`, `pyyaml`, `scikit-learn` |

Nothing Person 2 wrote was edited except the additive config lines above.

---

## 2. How it works

### The three methods
- **knn**: copies the value from the most similar rows (5 neighbours; closer rows count more).
  For categories, the nearest rows vote.
- **regression**: one model per column, learned from the other columns (Ridge for numbers,
  logistic regression for categories).
- **iterative**: columns predict each other in repeated rounds (scikit-learn `IterativeImputer`).

### Choosing the method per column (`method="auto"`, the default)
1. Hide 10% of the column's known values. Every method gets the same hidden values.
2. Fill them with the statistical baseline (Person 2) and with each ML method.
3. Measure the error: MAE for numbers (or RMSE, see `selection_metric`), accuracy for categories.
4. The lowest error wins. A near-tie (within 1%) goes to the simpler method.
5. The real gaps are then filled with each column's winner. If the baseline wins, the
   statistical fill is used.

The check uses a random sample of at most 20,000 rows, so it stays quick on big files.

### Safety rules
- The input dataframe is never changed; you get a cleaned copy and a log.
- Known values are never touched.
- Identifiers, personal data, dates and free text are not filled and not used as predictors.
- Predictions stay inside the known range (and the schema's min/max if given); whole-number
  columns are rounded; categories only come from categories already in the column.
- Skewed non-negative columns (money, acres) are modelled on a log scale, so negative money is impossible.
- A category column with more than 50 values is left to the statistical fill.
- Filled values are never written to the log, only counts and method names.
- One broken column is logged as an `error`; the others carry on.

---

## 3. How to run it

```bash
pip install -r requirements.txt pytest
pytest                                     # 73 tests (44 from Person 2, 29 new)
python impute_ml.py path/to/data.csv       # prints the comparison table and fills the gaps
```

In code:

```python
import pandas as pd
import impute_ml as iml
from ds_schema_stub import basic_schema

df = pd.read_csv("data.csv")
schema = basic_schema(df)

evaluation = iml.evaluate_imputers(df, schema)        # which method works best, per column
print(iml.comparison_table(evaluation))

cleaned, log = iml.impute_ml(df, schema, method="auto", evaluation=evaluation)
section = iml.comparison_section(evaluation)          # plain dict for cleaning_log.json
```

`method` can also be `"knn"`, `"regression"` or `"iterative"` to force one method.
All settings are in the `ml_imputation:` section of `ds_config.yaml`, or can be passed as
`config={"ml_imputation": {"n_neighbors": 3}}`.

### What the log contains (step `impute_ml`)
Same shape as Person 2's entries: `{"step", "column", "action", ...}`

| action | Meaning |
|---|---|
| `marker_to_null` | Values like `N/A` turned into real gaps |
| `imputer_comparison` | Per column: scores of every method, the winner, improvement over the baseline |
| `imputer_comparison_summary` | How many columns each method won |
| `method_selected` | The statistical fill was used instead of ML (and why) |
| `filled_missing` | Number filled, method, how it was chosen, predictors used, log scale |
| `skipped` / `error` | Column left alone, with the reason |

---

## 4. Results on the RMA Cause-of-Loss data (first 100,000 rows)

| Column | Statistical | KNN | Regression | Iterative | Winner |
|---|---|---|---|---|---|
| Payment acreage (MAE) | 7,857 | 2,827 | 7,443 | 7,454 | KNN, 64% less error |
| Payment indemnity (MAE) | 87,853 | 58,700 | 73,785 | 73,683 | KNN, 33% less |
| Liability (MAE) | 157,900 | 93,781 | 177,123 | 176,998 | KNN, 41% less |
| Subsidy (MAE) | 21,825 | 10,042 | 18,969 | 18,952 | KNN, 54% less |
| Cause of loss (accuracy) | 33% | 39% | 41% | 41% | Regression |
| Month (accuracy) | 13% | 14% | 16% | 16% | Regression (barely above chance) |
| State name (accuracy) | 45% | 97% | 99.9% | 99.9% | Regression |

Honest notes:
- The only real gaps in this file are in `County name` (375 rows). It has 152 different values,
  above the limit of 50, so the statistical fill handles it. The table shows what ML achieves on
  columns where known values are hidden.
- Run time for 100,000 rows: about 24 seconds, comparison included.

---

## 5. The rest of the repository

### Module 2 files from Person 2 (the base of this branch)
| File | What it is |
|---|---|
| `impute_stats.py` | Statistical imputation (median/mean, most frequent value, group-based). This is the **baseline** that ML has to beat. Also `mask_known_values`, used for fair testing |
| `quality_score.py` | Scores data quality (completeness, uniqueness, validity, consistency) before and after cleaning |
| `ds_config.py`, `ds_config.yaml` | One settings file for Module 2, checked when loaded |
| `ds_schema_stub.py` | A stand-in schema (column types, meanings) until Person 1's real schema inference exists |
| `person2_mod2.md` | Person 2's notes |
| `tests/test_impute_stats.py`, `tests/test_quality_scores.py` | Person 2's tests |

### Module 1: profiling (finished, 76 tests): `modules/module1_profiling/`
| Folder | What it does |
|---|---|
| `src/person1_metadata/` | Reads a dataset and works out each column's type, meaning and basic facts |
| `src/person2_profiling/` | Missing-value statistics, correlations and charts |
| `src/person3_rules/` | Rule engine, format checks (email, phone and similar) and personal-data detection |
| `src/orchestrator.py`, `src/api.py` | Runs the three parts together as one report; FastAPI service |
| `tests/` | Tests for each part and for the whole pipeline |

Module 1's output is `profiling_report.json`; its contract is `schemas/profiling_report.schema.json`.

### Project plan and shared files
| Path | What it is |
|---|---|
| `README.md` | Project overview and repo layout |
| `CONTRIBUTING.md` | How we work: branch per task, pull request into `main`, one review, CI must pass |
| `modules/module2_cleaning/` (also 3 and 4) | Planned homes for each module (currently README only; Module 2 files live at the repo root for now) |
| `sample_data/` | Small demo CSVs (2,000-row RMA sample, a personal-data test file) |
| `.github/` | CI workflow, CODEOWNERS, pull request template |
| `Cadetx.ipynb` | Exploration notebook |

### Module 2 team split
| Person | Part |
|---|---|
| 1 | Schema inference and normalisation |
| 2 | Statistical imputation, transformation, quality scoring |
| **3 (this branch)** | **KNN, regression and iterative imputation; method choice per column; comparison with the baseline** |
| 4 | Duplicates, the `clean(df)` orchestrator, `cleaning_log.json` format, `POST /clean`, integration tests |

---

## 6. Open points for the team
- **Schema (Person 1):** this code reads `type`, `semantic`, `min`, `max` from the stub schema.
  If the real schema differs, only the way columns are described to `impute_ml` needs adjusting.
- **Log format (Person 4):** entries follow Person 2's shape. If `cleaning_log.json` needs another
  layout, change `_log_entry` and `comparison_section` in `impute_ml.py`.
- **Orchestrator order:** `impute_ml(method="auto")` falls back to the statistical fill by itself,
  so the orchestrator can call it on its own instead of calling `impute_statistical` first.
- **Placement:** Module 2 files are at the repo root; they should move to `modules/module2_cleaning/`
  once the four parts are merged, and Module 2 needs its own CI job.
- **Housekeeping on `main`:** a leftover `module1_final` entry (a broken submodule link) should be removed.

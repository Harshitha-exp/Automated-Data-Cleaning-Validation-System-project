# Module 2: Advanced Data Cleaning Pipeline

Cleans a dataset in one call and writes the two outputs from the brief:

- **Input:** a raw dataset (`.csv`, `.tsv`, `.xlsx`, `.parquet`)
- **Output:** `cleaned_data.csv` + `cleaning_log.json` (format: [`schemas/cleaning_log.schema.json`](../../schemas/cleaning_log.schema.json))

```python
import pandas as pd
from clean import clean, write_outputs      # run from modules/module2_cleaning/src

cleaned, log = clean(pd.read_csv("data.csv"))
write_outputs(cleaned, log, "results")
```

## The pipeline

`clean(df)` runs these steps in order. Each can be switched off in `src/ds_config.yaml` under `pipeline`.

| # | Step | What it does | Built by | File |
|---|---|---|---|---|
| 1 | null markers | `N/A`, `NA`, `null` become real gaps | Person 2 | `impute_stats.py` |
| 2 | schema | type, meaning and ranges of each column | Person 1 | `schema_infer.py` |
| 3 | normalise | tidy text, convert numbers/dates/booleans, align category spellings | Person 1 | `normalise.py`, `parsing.py` |
| 4 | duplicates | remove exact duplicates, flag near-duplicates | Person 4 | `dedup.py` |
| 5 | impute | fill gaps with the best method per column: KNN, regression, iterative, or the statistical baseline | Person 3 (ML), Person 2 (baseline) | `impute_ml.py`, `impute_stats.py` |
| 6 | transform | scaling / encoding, off by default; used only if a `transform.py` exists | Person 2 | not yet written (hook ready) |
| 7 | quality | score before and after cleaning (0 to 100) | Person 2 | `quality_score.py` |
| | orchestrator, log, API | runs the steps, isolates failures, builds the log, `POST /clean` | Person 4 | `clean.py`, `api.py` |

One failing step never stops the others: the error goes in the log and the data from before that step carries on.

## Use it

**Command line** (from `modules/module2_cleaning/src`):
```
python clean.py ../../../sample_data/sample_rma_cause_of_loss.csv --out results
python clean.py data.csv --out results --config ../configs/rma.yaml
```

**API:**
```
uvicorn api:app --app-dir src          # then POST a file to http://127.0.0.1:8000/clean
```
`POST /clean?output=json|csv|zip&imputation=auto|statistical|knn|regression|iterative|none&preview_rows=20`.
`json` (default) returns the log and a preview of the cleaned rows, `csv` the cleaned file, `zip` both files.
Open `http://127.0.0.1:8000/docs` for an interactive page.

**Tests:**
```
pip install -r requirements.txt
pytest
```

## Settings

Everything is in `src/ds_config.yaml`, checked on load (a misspelt or invalid setting gives a clear error). Pass changes as a dict:
`clean(df, config={"pipeline": {"imputation": "statistical"}, "duplicates": {"fuzzy_action": "drop"}})`.

| Section | Owner | What it controls |
|---|---|---|
| `null_markers` | Person 2 | which values count as missing |
| `schema_inference` | Person 1 | how types and categories are decided; which names mean "cannot be negative" |
| `normalisation` | Person 1 | text tidying, category spelling (`most_common`, `lower`, `upper`, `title`, `none`), day-first dates |
| `duplicates` | Person 4 | which columns define a duplicate, keep first/last, fuzzy matching, flag or drop |
| `imputation` | Person 2 | statistical fill rules, columns never to fill, group-based fill |
| `ml_imputation` | Person 3 | KNN/regression/iterative settings, how the winner is chosen |
| `quality` | Person 2 | score weights and sampling |
| `pipeline` | Person 4 | which steps run, which imputation method |

Dataset-specific settings live in `configs/` (see `configs/rma.yaml`).

## The log (`cleaning_log.json`)

Counts, column names and row labels only; never cell values of personal columns.

| Key | Content |
|---|---|
| `dataset`, `summary` | rows and columns in and out, duplicates removed, values imputed, gaps before and after |
| `steps` | one record per step: ok / skipped / error, seconds |
| `entries` | every change or decision: `{"step", "column", "action", ...}` |
| `imputer_comparison` | for each column with gaps: error of every method on hidden known values, the winner, the improvement over the baseline |
| `quality` | score before, after and the difference |
| `schema` | the schema used |
| `warnings` | anything the team should look at |

## Results on the RMA Cause-of-Loss data

| Run | Rows | Gaps before to after | Time |
|---|---|---|---|
| First 100,000 rows | 100,000 | 375 to 0 | 4 s |
| Full file | 1,048,575 | 3,031 to 0 | 16 s |

The only real gaps are in `County name`. ML cannot fill it (more than 50 distinct values), so the statistical fill does.
**Do not use the default for it:** the most frequent county of the whole file would be written onto rows from other states
(the default gave an Alabama row "Fresno"). `configs/rma.yaml` fills from rows with the same State and County code, and otherwise
with "Unknown county". On the ML side, KNN cut the error on the four money columns by 33 to 64 percent against the statistical baseline
(details: `docs/person3_ml_imputation_readme.md`).

## Folder layout

```
modules/module2_cleaning/
  src/        the code (flat imports: `import clean`, `import impute_ml`, ...)
  tests/      171 tests: unit tests per part + integration + API
  configs/    dataset-specific settings
  docs/       each person's notes
  requirements.txt, pytest.ini
```

## Known limits and open points

- **`transform` (Person 2) is not written yet.** The step is wired in (`pipeline.transform: true`) and is skipped with a warning until a
  `transform.py` with `transform(df, schema, config) -> (df, log)` exists in `src/`.
- **Person 1 should review `normalise.py` and `schema_infer.py`.** They were converted from the notebook (`Cadetx.ipynb`) and follow its four function names.
  Differences: columns come from the schema, not fixed RMA names; category spellings are merged to the most common one instead of lower-casing
  (the notebook's behaviour is `category_case: lower`); a word in a number-like column (the `Unspecified` in `Month`) stays a value instead of
  becoming a gap. To treat it as missing, add it to `null_markers`.
- **Two gaps count as equal when finding duplicates**, so two rows that are empty in the same columns and equal elsewhere are treated as duplicates.
- **The fuzzy duplicate check is skipped above 50,000 rows** (it compares pairs of rows). It flags and keeps by default.
- **Random hiding assumes gaps are random.** If the real gaps follow a pattern, the comparison scores are optimistic.
- **No Dockerfile yet** (Module 4 owns packaging).

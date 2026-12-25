# Testing (Module 2, Person 2: statistical imputation, quality scoring and transformation)

Run from `modules/module2_cleaning`:

    pytest tests -v

Last run: [N] tests passed. Replace [N] with the number pytest prints (44 for imputation and scoring, plus the transform tests).

## Test files

| File | What it tests |
|---|---|
| tests/test_impute_stats.py | median, mean, mode and constant fills; group-based fill, its fallback to the overall value and to a constant (group_fallback); null markers; skipped columns; integer columns; coercion of text to numbers; input never changed; JSON-safe log; settings errors; hiding known values; baseline scoring |
| tests/test_quality_scores.py | completeness, uniqueness (including duplicate_subset), validity (ranges, text in number columns, allowed values, formats), consistency, weights, empty table, sampling, quality delta, before/after on cleaned data, settings errors |
| tests/test_transform.py | standard, minmax and robust scaling; log1p on skewed columns; one-hot, ordinal and frequency encoding; true/false columns; date parts; optional text length; skipped ID and personal columns; replace mode; name clashes; one failing column; JSON-safe log; settings errors; the different shapes of config the pipeline can pass; transform after imputation; an RMA-shaped table |

## Approach

- Each behaviour is tested on a tiny hand-made table where the right answer is known.
- Imputation: numbers get the median or mean, categories get the most frequent value or a constant, and group-based fill uses similar rows. A group with no known value falls back to the overall value or to a constant (group_fallback), and the fallback count is logged.
- Skips: ID columns, personal-data columns, dates, free text, columns with too much missing and columns that are entirely missing are left alone, and each skip is logged.
- Safety: the input dataframe is never changed, and the log contains only plain values that can be written to JSON.
- Missing values: markers such as N/A, NA and -999 count as missing, and the number converted is logged.
- Scoring: completeness, uniqueness, validity and consistency are each checked against a table with a known number of problems. A dimension with nothing to check is reported as None and left out of the overall score, never counted as perfect.
- Transform, scaling: standard scaling gives mean 0 and standard deviation 1, minmax runs from 0 to 1, robust scaling puts the median at 0. A constant column is skipped instead of dividing by zero, and missing values stay missing.
- Transform, normalisation: log1p is only applied to non-negative columns whose skew is above the threshold, and it can be switched off.
- Transform, encoding: one-hot rows add up to 1 (a missing category gives all zeros), many categories fall back to frequency encoding, ordinal order is alphabetical and logged, and long category lists are counted instead of listed.
- Transform, features: date parts come from real dates and from text dates when the schema says date. Text that is not dates is skipped.
- Transform, default mode keeps the original columns and adds new ones, so real units are not lost. Replace mode overwrites them, and an existing column name is never overwritten.
- Settings: a misspelt setting, an unknown strategy or method, a bad group_fallback, an unknown quality dimension, a negative weight, a bad date part and a bare no/yes in a word list each raise a clear error. The shipped ds_config.yaml is checked to be valid.
- Config shapes: transform accepts the whole pipeline config, just its own section, or none. A pipeline switch such as `transform: true` is not mistaken for settings.
- Tests build their own small settings and tables, so they do not depend on any data file.

## Results on real and synthetic data

| Dataset | Result |
|---|---|
| Synthetic table shaped like RMA, 2,714,521 rows (made by the author, not the real file) | Imputation about 4 seconds, scoring before and after about 6 seconds, transform about 2 seconds (7 columns became 19). |
| RMA, first 100,000 rows | 375 missing County names, all with County code 999 (a placeholder). The group fill found no named row for any of them, so all 375 used the fallback. First run: filled with the overall most common name ("Fresno"), which is wrong. After adding group_fallback they are filled with "Unknown county". Quality score 99.88 to 99.89, completeness +0.0003, 0 errors (the fallback fix does not change completeness, because the same cells are filled). |
| RMA, transform | [not run yet: add the columns created and the run time] |
| RMA, full file (2,714,521 rows) | [not run yet: add run time and score before and after] |

### Statistical baseline on RMA (evaluate_statistical, first 100,000 rows)

10% of known values hidden, filled with the median (numbers) or most frequent value (categories), and compared with the truth.

| Column | Kind | MAE | RMSE | Accuracy |
|---|---|---|---|---|
| Payment acreage | numeric | 6,387 | 48,430 | |
| Payment indemnity (US$) | numeric | 101,054 | 553,300 | |
| Liability (US$) | numeric | 198,683 | 1,179,800 | |
| Subsidy (US$) | numeric | 22,351 | 108,395 | |
| Commodity | categorical | | | 20.0% |
| Cause of loss | categorical | | | 33.9% |

How to read it: for the money columns the error is about as large as the column's average, and the RMSE is far above the MAE because a few very large values dominate. One median per column is a weak fill for skewed data. For the categories, accuracy is just how common the most frequent value is. These are the numbers the ML imputers should beat, scored on the same hidden values by using the same seed and mask_share. The sample is the first 100,000 rows (Alabama to Arkansas) and one seed, so repeat on a random sample of the full file before quoting final figures.

## Risk assessment

| # | Risk | Likelihood | Impact | Mitigation / status |
|---|---|---|---|---|
| 1 | The schema was a stand-in while this was written: types are guessed from the data | Medium | Medium | The integrated pipeline supplies the real schema. Only the col_info helper reads it. Unknown type names fall back to the column's data type. |
| 2 | Completeness rises after imputation by construction, so the score can look better than the data is. On clean data such as RMA the score barely moves | High | Medium | The report shows every dimension, the number of cells imputed and the log, not only the overall score. |
| 3 | A statistical fill puts a wrong value in | Medium | Medium | Found on RMA: the County 999 placeholder rows were first filled with "Fresno". Fixed with group_fallback ("Unknown county"). n_fallback in the log shows when a group fill found nothing to copy: if it equals n_changed, the group fill did nothing. |
| 4 | Inventing identifiers, personal data, dates or free text; transforming them | Low | High | These columns are skipped by imputation and by transform, and the skip is logged. Fill values are never logged for personal columns. Covered by tests. |
| 5 | The log format does not match the cleaning log schema | Medium | Low | Entries are plain dicts and are tested as JSON-safe. Open: check them against schemas/cleaning_log.schema.json. |
| 6 | null_markers differ between modules, so they disagree on what is missing | Medium | Medium | The same list is used by the rule engine and the imputation. Open: keep them in sync. |
| 7 | Sampling misses rare invalid or inconsistent values | Low | Medium | Validity and consistency use a random sample (quality.sample_size). Completeness and uniqueness use every row. |
| 8 | The quality weights (completeness 0.35, uniqueness 0.20, validity 0.30, consistency 0.15) are judgement calls | Medium | Low | They are settings, and a test shows they change the result. Report the dimensions, not only the overall number. |
| 9 | Legitimate repeated rows (for example all-zero rows in RMA) lower the uniqueness score | Medium | Low | duplicate_subset chooses which columns define a duplicate. |
| 10 | Slow on very large files | Low | Medium | About 12 seconds in total on a 2.7M-row synthetic table. Open: time it on the real file. |
| 11 | Settings mistakes (typos, YAML reads a bare no as false) | Medium | Medium | Settings are validated when loaded and give a clear error. Covered by tests. |
| 12 | One column fails during imputation or transform | Low | Medium | Each column runs separately. A failure is written to the log as an error entry and the other columns continue. Transform has a test for this. Imputation does not yet. |
| 13 | Different pandas version | Low | Medium | Written and tested on pandas 3.x. Older versions are untested. |
| 14 | The statistical baseline is weak on skewed money columns, so it should not be the final imputer for them | High | Medium | Measured on RMA (see the baseline table). It is the baseline for the ML imputers. |
| 15 | A notebook keeps an old copy of the code after the files change, so results do not match the files | Medium | Low | Restart the kernel after editing a .py file. Re-running pytest always uses the current files. |
| 16 | Transform makes the table much wider (one-hot columns) | Medium | Medium | One-hot is only used up to max_onehot_categories (default 10). Above that, frequency encoding adds a single column. |
| 17 | Scaling and encoding are fitted on the data given. There is no separate fit and apply step, so the same transformation cannot be re-applied to new data except by using the numbers saved in the log | Medium | Medium | The log records the mean, std, min, max, median, IQR and category lists. Open: add fit and apply if later modules need it. |
| 18 | log1p is skipped for columns with negative values (in RMA, indemnity, liability and subsidy have negative minimums), so their outliers keep their weight after scaling | High | Low | Use robust scaling for those columns (scaling_per_column). Negative payouts are also a candidate validation rule. |
| 19 | Transformed columns in cleaned_data.csv could surprise a user who expects real units | Medium | Medium | The default mode keeps the original columns and adds new ones. Open: confirm with the pipeline owner whether transformed columns go into cleaned_data.csv or a separate file. |
| 20 | The way the pipeline passes schema and config to transform is assumed | Medium | Medium | Transform accepts the whole config, just its own section, or none, and works with a schema in the shared format or without one. Open: confirm with a pipeline run. |

## Known limitations

- Statistical imputation uses one value per column (or per group). It ignores relationships between columns, which is what the ML imputers are for.
- Validity is only scored for columns that have something to check: text declared as a number or date, a min or max, allowed values, or a format.
- Consistency only looks at stray spaces and casing variants. Mixed date formats and phone patterns are reported by the rule engine (Module 1).
- Dates and free text are not imputed.
- Scores from different datasets are not comparable, because the columns and rules differ. Use them to compare one dataset before and after cleaning.
- The baseline figures come from one sample of 100,000 rows and one random seed.
- Transform does not touch ID or personal columns. Ordinal encoding is alphabetical, so it does not imply a real order.
- Transform has not yet been run on the real RMA file.
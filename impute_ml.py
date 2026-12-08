"""ML-based imputation (Person 3, Module 2: the ML engineer's part).

Fills missing values by learning from the other columns: a KNN imputer (copy from the most
similar rows), a regression imputer (a model per column) and an iterative imputer (columns
predict each other in rounds). For every column it can also CHECK which method works best:
hide some known values, fill them with each method, measure the error, and compare with the
statistical baseline from impute_stats.py. The best method wins, per column.

Rules this file follows (same as impute_stats.py, so the two can be chained):
- It never changes the dataframe you give it. It returns a cleaned copy plus a log.
- It does not invent identifiers, personal data, dates or free text: those columns are not
  filled and are not used as predictors either.
- It never invents a value outside what the column has shown (predictions are clipped to the
  known range, whole-number columns are rounded, categories come from known categories).
- Every change goes into the log as a plain dict, so the orchestrator can add it to
  cleaning_log.json. Fill values are never logged, only counts and method names.
- If one column fails, the others are still processed and the failure is logged.
- Columns the ML methods cannot or should not fill get the statistical fill (method "auto").

Key functions:
    impute_ml(df, schema=None, method=None, config=None, columns=None, evaluation=None)
        -> (cleaned_df, log)
    evaluate_imputers(df, schema=None, config=None, columns=None, ...) -> {column: result}
    comparison_section(evaluation) -> dict for the "imputer comparison" part of the log
    comparison_table(evaluation)   -> small pandas table for reading

Try it:  python impute_ml.py path/to/data.csv
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (needed before the import below)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier

from ds_config import get_config, ML_METHODS
from ds_schema_stub import basic_schema, col_info
from impute_stats import (_clean, _kind, apply_null_markers,
                          impute_statistical, mask_known_values)

STEP = "impute_ml"
STATISTICAL = "statistical"
# When two methods are tied, the simpler one wins. Simplest first.
SIMPLEST_FIRST = [STATISTICAL, "regression", "knn", "iterative"]
MIN_KNOWN_TO_FIT = 20      # fewer known values than this: nothing reliable to learn from
MAX_FEATURES = 60          # at most this many predictor columns per model (keeps big files quick)


class CannotFill(Exception):
    """This method cannot fill this column (the message says why). Not a bug."""


def _log_entry(column, action, **detail):
    """One line of the cleaning log. Same shape as impute_stats; step is 'impute_ml'."""
    return {"step": STEP, "column": column, "action": action, **detail}


# ---------------------------------------------------------------- preparing the data

def _column_reason(col, kind, info, icfg):
    """Why this column must not be imputed or used as a predictor (None if it is fine)."""
    semantic = info.get("semantic")
    if col in icfg["skip_columns"]:
        return "column is in skip_columns"
    if semantic in icfg["skip_semantics"]:
        return f"{semantic} column: not imputed"
    if kind == "datetime":
        return "date column: dates are not invented"
    if kind == "text":
        return "free-text column: not imputed"
    return None


def _skewed(values, threshold):
    """True for non-negative numbers with a long right tail (money, counts, acres)."""
    if len(values) < 3 or (values < 0).any():
        return False
    skew = pd.Series(values).skew()
    return bool(np.isfinite(skew) and skew > threshold)


def _prepare(df, schema, cfg):
    """Everything the models share, built once: a numeric copy of the data, the kind of
    each column, and a matrix X of predictor columns (numbers standardised, categories
    one-hot, missing stays missing). X does not depend on any target column, so a target's
    own predictors are simply the columns of X that do not come from it."""
    icfg, ml = cfg["imputation"], cfg["ml_imputation"]
    work = df.copy()
    kinds, infos, coerced = {}, {}, {}
    for col in work.columns:
        info = col_info(schema, col)
        kind = _kind(work[col], info)
        infos[col], kinds[col] = info, kind
        if kind == "numeric" and not pd.api.types.is_numeric_dtype(work[col]):
            before = int(work[col].notna().sum())
            work[col] = pd.to_numeric(work[col], errors="coerce")
            coerced[col] = before - int(work[col].notna().sum())
        elif isinstance(work[col].dtype, pd.CategoricalDtype):
            work[col] = work[col].astype(object)

    blocks = []     # (origin column, missing share, DataFrame of feature columns)
    for col in work.columns:
        kind, s = kinds[col], work[col]
        if _column_reason(col, kind, infos[col], icfg) or kind not in ("numeric", "categorical", "boolean"):
            continue
        share = float(s.isna().mean())
        if share > ml["max_missing_share"] or s.notna().sum() < 2:
            continue
        if kind == "numeric":
            x = s.astype("float64")
            known = x.dropna().to_numpy()
            if len(np.unique(known)) < 2:
                continue
            if _skewed(known, ml["log_skew_threshold"]):
                x = np.log1p(x)
            sd = x.std()
            if not np.isfinite(sd) or sd == 0:
                continue
            blocks.append((col, share, pd.DataFrame({col: (x - x.mean()) / sd})))
        else:
            levels = s.dropna().unique()
            if len(levels) < 2 or len(levels) > ml["max_feature_levels"]:
                continue
            dummies = pd.get_dummies(s.astype(object), dtype="float64")
            dummies.columns = [f"{col}={lvl}" for lvl in dummies.columns]
            dummies[s.isna().to_numpy()] = np.nan      # a missing category is missing, not "all zero"
            blocks.append((col, share, dummies))

    blocks.sort(key=lambda b: b[1])                     # least-missing columns first
    kept, total = [], 0
    for block in blocks:
        if total + block[2].shape[1] > MAX_FEATURES:
            continue
        kept.append(block)
        total += block[2].shape[1]
    if kept:
        X = pd.concat([b[2] for b in kept], axis=1)
        origin = {c: b[0] for b in kept for c in b[2].columns}
    else:
        X, origin = pd.DataFrame(index=work.index), {}
    return {"work": work, "kinds": kinds, "infos": infos, "coerced": coerced,
            "X": X, "origin": origin}


def _target_features(prep, col):
    """(matrix, names of the original columns it was built from) for predicting `col`."""
    cols = [c for c in prep["X"].columns if prep["origin"][c] != col]
    used = list(dict.fromkeys(prep["origin"][c] for c in cols))
    return prep["X"][cols].to_numpy(dtype="float64"), used


# ---------------------------------------------------------------- the three imputers

def _quiet(fn, *args, **kwargs):
    """Run a scikit-learn call without its convergence chatter (the evaluation says what matters)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _iterative(ml, seed):
    return IterativeImputer(estimator=BayesianRidge(), max_iter=ml["max_iter"], random_state=seed,
                            skip_complete=True, keep_empty_features=True, initial_strategy="median")


def _numeric_predictions(method, Xa, y, fit_pos, pred_pos, ml, seed):
    """Predict y (already on its modelling scale) at pred_pos, learning from fit_pos."""
    if method == "regression":
        imp = SimpleImputer(strategy="median", keep_empty_features=True)
        model = _quiet(Ridge(alpha=1.0).fit, imp.fit_transform(Xa[fit_pos]), y[fit_pos])
        return model.predict(imp.transform(Xa[pred_pos]))
    # KNN and iterative both fill the NaN target cells of rows stacked under the training rows
    rows = np.concatenate([fit_pos, pred_pos])
    target = np.concatenate([y[fit_pos], np.full(len(pred_pos), np.nan)])
    stacked = np.column_stack([Xa[rows], target])
    if method == "knn":
        imputer = KNNImputer(n_neighbors=min(ml["n_neighbors"], len(fit_pos)), weights="distance",
                             keep_empty_features=True)
    else:
        imputer = _iterative(ml, seed)
    filled = _quiet(imputer.fit_transform, stacked)
    return filled[len(fit_pos):, -1]


def _category_predictions(method, Xa, codes, fit_pos, pred_pos, ml, seed):
    """Predict category codes at pred_pos. KNN: nearest rows vote. Regression: logistic
    regression. Iterative: gaps in the predictor columns are filled by the iterative
    imputer first, then logistic regression."""
    classes = np.unique(codes[fit_pos])
    if len(classes) == 1:
        return np.full(len(pred_pos), classes[0])
    if method == "iterative":
        rows = np.concatenate([fit_pos, pred_pos])
        filled = _quiet(_iterative(ml, seed).fit_transform, Xa[rows])
        Xfit, Xpred = filled[:len(fit_pos)], filled[len(fit_pos):]
    else:
        imp = SimpleImputer(strategy="median", keep_empty_features=True)
        Xfit, Xpred = imp.fit_transform(Xa[fit_pos]), imp.transform(Xa[pred_pos])
    if method == "knn":
        model = KNeighborsClassifier(n_neighbors=min(ml["n_neighbors"], len(fit_pos)), weights="distance")
    else:
        model = LogisticRegression(max_iter=300)
    _quiet(model.fit, Xfit, codes[fit_pos])
    return model.predict(Xpred)


def _predict_column(prep, col, method, ml, seed, pred_pos):
    """Predict `col` at the row positions pred_pos with one method.

    Returns (values, detail). Raises CannotFill when this column is not a fit for ML.
    Positions are row numbers (0..n-1), not index labels."""
    work, info, kind = prep["work"], prep["infos"][col], prep["kinds"][col]
    s = work[col]
    known_pos = np.flatnonzero(s.notna().to_numpy())
    if len(known_pos) < MIN_KNOWN_TO_FIT:
        raise CannotFill(f"fewer than {MIN_KNOWN_TO_FIT} known values to learn from")
    Xa, used = _target_features(prep, col)
    if Xa.shape[1] == 0:
        raise CannotFill("no usable predictor columns")
    rng = np.random.default_rng(seed)
    fit_pos = known_pos
    if len(known_pos) > ml["max_train_rows"]:
        fit_pos = np.sort(rng.choice(known_pos, ml["max_train_rows"], replace=False))
    detail = {"n_features": len(used), "features": used, "train_rows": int(len(fit_pos))}

    if kind == "numeric":
        y = s.astype("float64").to_numpy()
        known = y[known_pos]
        use_log = _skewed(known, ml["log_skew_threshold"])
        pred = _numeric_predictions(method, Xa, np.log1p(y) if use_log else y,
                                    fit_pos, pred_pos, ml, seed)
        if use_log:
            pred = np.expm1(pred)
        bad = ~np.isfinite(pred)
        if bad.any():                                  # a method that could not decide: use the median
            pred = np.where(bad, np.median(known), pred)
        lo, hi = float(known.min()), float(known.max())
        if info.get("min") is not None:
            lo = max(lo, float(info["min"]))
        if info.get("max") is not None:
            hi = min(hi, float(info["max"]))
        if lo > hi:
            lo, hi = float(known.min()), float(known.max())
        clipped = int(((pred < lo) | (pred > hi)).sum())
        pred = np.clip(pred, lo, hi)
        if info.get("type") == "integer":
            pred = np.round(pred)
        detail.update({"log_scale": bool(use_log), "n_clipped": clipped})
        if bad.any():
            detail["n_median_fallback"] = int(bad.sum())
        return pred, detail

    codes, uniques = pd.factorize(s.astype(object))
    if len(uniques) > ml["max_target_levels"]:
        raise CannotFill(f"{len(uniques)} distinct values, above max_target_levels "
                         f"({ml['max_target_levels']})")
    pred_codes = _category_predictions(method, Xa, codes, fit_pos, pred_pos, ml, seed)
    return np.asarray(uniques, dtype=object)[pred_codes], detail


# ---------------------------------------------------------------- checking which one wins

def _score(kind, predicted, truth):
    """Error of the predictions against the hidden truth."""
    if kind == "numeric":
        err = np.abs(np.asarray(predicted, dtype=float) - np.asarray(truth, dtype=float))
        return {"mae": float(err.mean()), "rmse": float(np.sqrt((err ** 2).mean()))}
    same = np.asarray(predicted).astype(str) == np.asarray(truth).astype(str)
    return {"accuracy": float(same.mean())}


def _error(kind, score, metric):
    """One number where lower is better."""
    return score[metric] if kind == "numeric" else 1.0 - score["accuracy"]


def _choose(kind, scores, ml):
    """Winner among the methods that produced a score. Near-ties go to the simpler method."""
    metric = ml["selection_metric"]
    errors = {m: _error(kind, sc, metric) for m, sc in scores.items() if "skipped" not in sc and "error" not in sc}
    if not errors:
        return None
    best = min(errors.values())
    close = [m for m, e in errors.items() if e <= best * (1 + ml["tie_tolerance"]) + 1e-12]
    return min(close, key=SIMPLEST_FIRST.index)


def evaluate_imputers(df, schema=None, config=None, columns=None, methods=None,
                      mask_share=None, seed=None, max_rows=None, min_known=None):
    """Which imputer works best, per column? Hide known values, fill them, measure the error.

    Every method (the statistical baseline and each ML method) is scored on exactly the same
    hidden values. Returns {column: result} where result is either
        {"kind": "numeric" | "categorical", "metric": "mae" | "rmse" | "accuracy",
         "n_hidden": int, "scores": {method: {...}}, "winner": method,
         "beats_baseline": bool, "improvement_vs_baseline": share or None, "log_scale": bool}
    or {"kind": "skipped", "reason": text}. scores[method] holds mae and rmse (numbers) or
    accuracy (categories), or {"skipped": reason} / {"error": text} for a method that could
    not run. improvement_vs_baseline is how much smaller the winner's error is than the
    baseline's (0.25 = 25% less error; 0 when the baseline itself wins).
    """
    cfg = get_config(config)
    ml = cfg["ml_imputation"]
    schema = schema or basic_schema(df)
    methods = list(methods if methods is not None else ml["methods"])
    unknown = set(methods) - ML_METHODS
    if unknown:
        raise ValueError(f"unknown method(s) {sorted(unknown)}; choose from {sorted(ML_METHODS)}")
    mask_share = ml["eval_mask_share"] if mask_share is None else mask_share
    seed = ml["seed"] if seed is None else seed
    max_rows = ml["eval_max_rows"] if max_rows is None else max_rows
    min_known = ml["eval_min_known"] if min_known is None else min_known

    data = apply_null_markers(df, cfg["null_markers"])
    if len(data) > max_rows:
        data = data.sample(max_rows, random_state=seed)
    data = data.reset_index(drop=True)
    prep = _prepare(data, schema, cfg)
    work, results = prep["work"], {}
    metric = ml["selection_metric"]

    for col in (columns if columns is not None else list(data.columns)):
        if col not in data.columns:
            results[col] = {"kind": "skipped", "reason": "column not in dataset"}
            continue
        kind = prep["kinds"][col]
        reason = _column_reason(col, kind, prep["infos"][col], cfg["imputation"])
        if reason:
            results[col] = {"kind": "skipped", "reason": reason}
            continue
        if work[col].notna().sum() < min_known:
            results[col] = {"kind": "skipped", "reason": f"fewer than {min_known} known values"}
            continue
        try:
            masked, truth, idx = mask_known_values(work, col, mask_share, seed)
            pos = np.asarray(idx, dtype=int)            # work has a 0..n-1 index, so labels are positions
            masked_prep = dict(prep, work=masked)       # same predictors; only the target has holes
            scores = {}
            try:
                filled, _ = impute_statistical(masked, schema, config, columns=[col])
                predicted = filled.loc[idx, col]
                scores[STATISTICAL] = ({"skipped": "baseline left hidden values empty"}
                                       if predicted.isna().any() else _score(kind, predicted, truth))
            except Exception as exc:
                scores[STATISTICAL] = {"error": f"{type(exc).__name__}: {exc}"}
            log_scale = False
            for method in methods:
                try:
                    values, detail = _predict_column(masked_prep, col, method, ml, seed, pos)
                    scores[method] = _score(kind, values, truth)
                    log_scale = log_scale or detail.get("log_scale", False)
                except CannotFill as why:
                    scores[method] = {"skipped": str(why)}
                except Exception as exc:
                    scores[method] = {"error": f"{type(exc).__name__}: {exc}"}
            winner = _choose(kind, scores, ml)
            if winner is None:
                results[col] = {"kind": "skipped", "reason": "no method could be scored",
                                "scores": scores}
                continue
            improvement = None
            if "skipped" not in scores[STATISTICAL] and "error" not in scores[STATISTICAL]:
                base = _error(kind, scores[STATISTICAL], metric)
                won = _error(kind, scores[winner], metric)
                improvement = float((base - won) / base) if base > 0 else 0.0
            results[col] = {"kind": kind,
                            "metric": metric if kind == "numeric" else "accuracy",
                            "n_hidden": int(len(pos)), "scores": scores, "winner": winner,
                            "beats_baseline": winner != STATISTICAL,
                            "improvement_vs_baseline": improvement, "log_scale": log_scale}
        except Exception as exc:   # one broken column must not stop the others
            results[col] = {"kind": "skipped", "reason": f"{type(exc).__name__}: {exc}"}
    return results


def comparison_section(evaluation):
    """The 'imputer comparison' part of the cleaning log, as plain JSON-safe data.

    {"columns": {col: {...}}, "summary": {"evaluated": n, "wins": {method: n},
                                           "ml_beats_baseline": [columns]}}
    """
    columns, wins, ml_wins = {}, {}, []
    for col, res in evaluation.items():
        if res.get("kind") == "skipped":
            columns[col] = {"status": "skipped", "reason": res["reason"]}
            continue
        columns[col] = {"status": "evaluated", "kind": res["kind"], "metric": res["metric"],
                        "n_hidden": res["n_hidden"], "winner": res["winner"],
                        "beats_baseline": res["beats_baseline"],
                        "improvement_vs_baseline": (None if res["improvement_vs_baseline"] is None
                                                    else round(res["improvement_vs_baseline"], 4)),
                        "scores": {m: {k: (round(_clean(v), 6) if isinstance(v, (int, float, np.floating)) else v)
                                       for k, v in sc.items()} for m, sc in res["scores"].items()}}
        wins[res["winner"]] = wins.get(res["winner"], 0) + 1
        if res["beats_baseline"]:
            ml_wins.append(col)
    evaluated = sum(1 for c in columns.values() if c["status"] == "evaluated")
    return {"columns": columns,
            "summary": {"evaluated": evaluated, "wins": wins, "ml_beats_baseline": ml_wins}}


def comparison_table(evaluation):
    """One row per column: the error of each method and the winner (for reading, not for the log)."""
    rows = []
    for col, res in evaluation.items():
        if res.get("kind") == "skipped":
            rows.append({"column": col, "kind": "skipped", "metric": "", "winner": res["reason"]})
            continue
        row = {"column": col, "kind": res["kind"], "metric": res["metric"]}
        for method, sc in res["scores"].items():
            if "skipped" in sc or "error" in sc:
                row[method] = None
            else:
                row[method] = sc["accuracy"] if res["kind"] == "categorical" else sc[
                    "rmse" if res["metric"] == "rmse" else "mae"]
        row["winner"] = res["winner"]
        row["improvement"] = res["improvement_vs_baseline"]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- filling the real gaps

def _fill_with_ml(out, prep, col, method, ml, seed):
    """Fill the gaps of one column in `out` with one ML method. Returns the log detail."""
    work = prep["work"]
    miss_pos = np.flatnonzero(work[col].isna().to_numpy())
    n_before = int(len(miss_pos))
    values, detail = _predict_column(prep, col, method, ml, seed, miss_pos)
    if prep["kinds"][col] == "numeric":
        full = work[col].astype("float64").to_numpy().copy()
        full[miss_pos] = values
        result = pd.Series(full, index=out.index)
        if prep["infos"][col].get("type") == "integer":
            try:
                result = result.round().astype("int64")
            except (ValueError, TypeError):
                pass
    else:
        full = work[col].astype(object).to_numpy().copy()
        full[miss_pos] = values
        result = pd.Series(full, index=out.index)
        if prep["kinds"][col] == "boolean":
            result = result.infer_objects()
    out[col] = result
    return n_before, detail


def impute_ml(df, schema=None, method=None, config=None, columns=None, evaluation=None):
    """Fill missing values with KNN, regression or iterative imputation.

    df         : the dataset (not changed)
    schema     : column types and meaning (Person 1's schema; a basic stand-in is built if None)
    method     : "knn" | "regression" | "iterative" | "auto" (default: ml_imputation.method).
                 "auto" runs evaluate_imputers and fills each column with its winner, which
                 may be the statistical baseline.
    config     : optional dict of settings to change (see ds_config.yaml)
    columns    : optional list of columns to work on (default: all)
    evaluation : a result of evaluate_imputers to reuse (saves running it again)
    Returns (cleaned_df, log). The log also holds an "imputer_comparison" entry per column
    and one "imputer_comparison_summary" entry whenever an evaluation was used.
    """
    cfg = get_config(config)
    icfg, ml = cfg["imputation"], cfg["ml_imputation"]
    method = method or ml["method"]
    if method not in ML_METHODS | {"auto"}:
        raise ValueError(f"method must be one of {sorted(ML_METHODS | {'auto'})}, not {method!r}")
    schema = schema or basic_schema(df)
    out = apply_null_markers(df, cfg["null_markers"])
    log = []
    for col in out.columns:
        n_new = int(out[col].isna().sum()) - int(df[col].isna().sum())
        if n_new > 0:
            log.append(_log_entry(col, "marker_to_null", n_changed=n_new))

    prep = _prepare(out, schema, cfg)
    n_rows = len(out)
    targets = []
    for col in (columns if columns is not None else list(out.columns)):
        if col not in out.columns:
            log.append(_log_entry(col, "skipped", reason="column not in dataset"))
            continue
        n_missing = int(prep["work"][col].isna().sum())
        if n_missing > 0:
            targets.append((col, n_missing))

    if method == "auto" and evaluation is None and targets:
        evaluation = evaluate_imputers(df, schema, config, columns=[c for c, _ in targets])
    if evaluation:
        section = comparison_section(evaluation)
        for col, _ in targets:
            if col in section["columns"]:
                log.append(_log_entry(col, "imputer_comparison", **section["columns"][col]))
        log.append(_log_entry(None, "imputer_comparison_summary", **section["summary"]))

    for col, n_missing in targets:
        try:
            kind, info = prep["kinds"][col], prep["infos"][col]
            reason = _column_reason(col, kind, info, icfg)
            if reason is None and n_missing == n_rows:
                reason = "every value is missing"
            elif reason is None and n_missing / n_rows > ml["max_missing_share"]:
                reason = (f"{n_missing / n_rows:.0%} missing, above max_missing_share "
                          f"({ml['max_missing_share']:.0%})")
            if reason:
                log.append(_log_entry(col, "skipped", reason=reason, n_missing=n_missing))
                continue

            chosen, selected_by = method, "requested"
            if method == "auto":
                selected_by = "evaluation"
                verdict = (evaluation or {}).get(col, {})
                chosen = verdict.get("winner") if verdict.get("kind") != "skipped" else None
                ml_scores = [sc for m, sc in verdict.get("scores", {}).items() if m != STATISTICAL]
                ml_unavailable = chosen == STATISTICAL and not any("skipped" not in sc and "error" not in sc
                                                                   for sc in ml_scores)
                if chosen is None or ml_unavailable:       # no ML method could be tried: not a win on merit
                    selected_by = "fallback"
                    chosen = STATISTICAL if ml["auto_fallback_to_statistical"] else None
                    if chosen is None:
                        why = verdict.get("reason") or next(
                            (sc.get("skipped") or sc.get("error") for sc in ml_scores), None)
                        log.append(_log_entry(col, "skipped", n_missing=n_missing,
                                              reason=why or "no evaluation for this column"))
                        continue

            if chosen == STATISTICAL:
                filled, stat_log = impute_statistical(out, schema, config, columns=[col])
                out[col] = filled[col]
                log.append(_log_entry(col, "method_selected", method=STATISTICAL, selected_by=selected_by))
                log.extend(e for e in stat_log if e["action"] != "marker_to_null")
                continue

            try:
                n_before, detail = _fill_with_ml(out, prep, col, chosen, ml, ml["seed"])
            except CannotFill as why:
                if method == "auto" and ml["auto_fallback_to_statistical"]:
                    filled, stat_log = impute_statistical(out, schema, config, columns=[col])
                    out[col] = filled[col]
                    log.append(_log_entry(col, "method_selected", method=STATISTICAL,
                                          selected_by="fallback", reason=str(why)))
                    log.extend(e for e in stat_log if e["action"] != "marker_to_null")
                else:
                    log.append(_log_entry(col, "skipped", reason=str(why), n_missing=n_missing))
                continue
            extra = {}
            if prep["coerced"].get(col):
                extra["coerced_to_missing"] = prep["coerced"][col]
            log.append(_log_entry(col, "filled_missing", n_changed=n_before - int(out[col].isna().sum()),
                                  n_missing_before=n_before, strategy=f"ml_{chosen}", method=chosen,
                                  selected_by=selected_by, **detail, **extra))
        except Exception as exc:   # one broken column must not stop the others
            log.append(_log_entry(col, "error", error=f"{type(exc).__name__}: {exc}"))
    return out, log


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        sys.exit("usage: python impute_ml.py data.csv [knn|regression|iterative|auto]")
    frame = pd.read_csv(sys.argv[1])
    chosen_method = sys.argv[2] if len(sys.argv) > 2 else "auto"
    result = evaluate_imputers(frame)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(comparison_table(result).to_string(index=False))
    cleaned, run_log = impute_ml(frame, method=chosen_method, evaluation=result)
    print(f"\nmissing values before: {int(frame.isna().sum().sum())}, after: {int(cleaned.isna().sum().sum())}")

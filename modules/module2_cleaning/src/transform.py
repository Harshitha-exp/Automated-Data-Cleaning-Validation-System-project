"""Transformation engine (Person 2, Module 2: the data scientist's part).

Turns a cleaned dataset into model-ready columns:
    scaling       : standard, minmax or robust scaling of number columns
    normalisation : log1p on very skewed, non-negative number columns (reduces the skew that the
                    rule engine reports as extreme_skew), applied before scaling
    encoding      : one-hot, ordinal or frequency encoding of category columns
    features      : date parts (year, month, ...) from date columns, optional text length

By default the ORIGINAL columns are kept and the new ones are added next to them
(mode: add_columns), so a cleaned_data.csv written from the result still has real units.
Use mode: replace to overwrite scaled and encoded columns instead.

Rules this file follows:
- It never changes the dataframe you give it. It returns a new one plus a log.
- It does not transform ID or personal-data columns: they are skipped and the skip is logged.
- Missing values stay missing (scaling ignores them). Run imputation first.
- Every change is a plain dict in the log, with the output columns and the fitted numbers
  (mean, std, min, max, categories), so a transformation can be repeated or reversed.
  Category values are only logged when there are few of them.
- If one column fails, the others are still processed and the failure is logged.

Settings come from the "transform" section of the config, or from built-in defaults. The pipeline
calls   transform(df, schema, config) -> (df, log)   and may pass either the whole config or just
the transform section.
"""
import numpy as np
import pandas as pd
from ds_schema_stub import basic_schema, col_info

STEP = "transform"
NUMERIC_TYPES = {"integer", "float"}
SCALING_METHODS = {"standard", "minmax", "robust", "none"}
ENCODINGS = {"auto", "onehot", "ordinal", "frequency", "none"}
DATETIME_PARTS = {"year", "month", "day", "dayofweek", "quarter", "dayofyear", "hour"}
MODES = {"add_columns", "replace"}
MAX_LOGGED_CATEGORIES = 20
TRUE_FALSE = {"true": 1, "false": 0, "1": 1, "0": 0, "yes": 1, "no": 0, "y": 1, "n": 0, "t": 1, "f": 0}

DEFAULTS = {
    "mode": "add_columns",
    "scaling": "standard",
    "scaling_per_column": {},
    "log_skewed": True,
    "skew_threshold": 5.0,
    "encoding": "auto",
    "encoding_per_column": {},
    "max_onehot_categories": 10,
    "skip_columns": [],
    "skip_semantics": ["id", "person_name", "email", "phone", "national_id", "credit_card",
                       "address", "ip_address", "date_of_birth", "zip"],
    "datetime_parts": ["year", "month", "day", "dayofweek"],
    "text_length": False,
}

# settings
def _check_text_list(name, value):
    if not isinstance(value, list):
        raise ValueError(f"'{name}' must be a list")
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"'{name}' has a non-text item ({item!r}). "
                             f"In YAML, put quotes around words like no, yes, on, off, y, n.")

def validate_transform_settings(settings):
    """Stop early, with a clear message, if the transform settings have a mistake."""
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"'transform' has unknown setting(s): {sorted(unknown)}")
    if settings["mode"] not in MODES:
        raise ValueError(f"'mode' must be one of {sorted(MODES)}")
    if settings["scaling"] not in SCALING_METHODS:
        raise ValueError(f"'scaling' must be one of {sorted(SCALING_METHODS)}")
    if settings["encoding"] not in ENCODINGS:
        raise ValueError(f"'encoding' must be one of {sorted(ENCODINGS)}")
    for key, allowed in (("scaling_per_column", SCALING_METHODS), ("encoding_per_column", ENCODINGS)):
        mapping = settings[key]
        if not isinstance(mapping, dict):
            raise ValueError(f"'{key}' must be a mapping of column -> method")
        for col, method in mapping.items():
            if method not in allowed:
                raise ValueError(f"'{key}' column {col!r}: {method!r} is not one of {sorted(allowed)}")
    if not isinstance(settings["skew_threshold"], (int, float)) or settings["skew_threshold"] <= 0:
        raise ValueError("'skew_threshold' must be a number above 0")
    if not isinstance(settings["max_onehot_categories"], int) or settings["max_onehot_categories"] < 1:
        raise ValueError("'max_onehot_categories' must be a whole number of at least 1")
    for key in ("skip_columns", "skip_semantics", "datetime_parts"):
        _check_text_list(key, settings[key])
    bad = set(settings["datetime_parts"]) - DATETIME_PARTS
    if bad:
        raise ValueError(f"'datetime_parts' has unknown part(s): {sorted(bad)}; allowed: {sorted(DATETIME_PARTS)}")
    for key in ("log_skewed", "text_length"):
        if not isinstance(settings[key], bool):
            raise ValueError(f"'{key}' must be true or false")

def get_transform_settings(config=None):
    """Settings for this step: defaults, with the transform settings in `config` laid on top.

    config can be None, the whole pipeline config (with a 'transform' section), or just the
    transform section itself. A pipeline switch such as `transform: true` is not a section.
    """
    section = {}
    if isinstance(config, dict):
        if isinstance(config.get("transform"), dict):
            section = config["transform"]
        elif set(config) & set(DEFAULTS):
            section = config
    settings = {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v)
                for k, v in DEFAULTS.items()}
    settings.update(section)
    validate_transform_settings(settings)
    return settings

# helpers
def _py(value):
    """Plain Python number (or None) so the log can be written to JSON."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None

def _entry(column, action, **detail):
    """One line of the cleaning log (same shape as the imputation log)."""
    return {"step": STEP, "column": column, "action": action, **detail}

def _kind(series, info):
    """numeric | categorical | boolean | datetime | text for one column."""
    declared = info.get("type")
    if declared in NUMERIC_TYPES:
        return "numeric"
    if declared in ("categorical", "boolean", "datetime", "text"):
        return declared
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "categorical"

def _scale(values, method):
    """Returns (scaled_series, params) or (None, reason)."""
    if method == "standard":
        mean, std = values.mean(), values.std(ddof=0)
        if not np.isfinite(std) or std == 0:
            return None, "all values are the same (standard deviation is 0)"
        return (values - mean) / std, {"mean": _py(mean), "std": _py(std)}
    if method == "minmax":
        lo, hi = values.min(), values.max()
        if not np.isfinite(hi - lo) or hi == lo:
            return None, "all values are the same (max equals min)"
        return (values - lo) / (hi - lo), {"min": _py(lo), "max": _py(hi)}
    if method == "robust":
        median = values.median()
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr == 0:
            return None, "interquartile range is 0: try standard or minmax scaling"
        return (values - median) / iqr, {"median": _py(median), "iqr": _py(iqr)}
    return None, f"unknown method {method}"

# per-kind work
class _Work:
    """Collects the changes for one call so the input is never touched."""

    def __init__(self, df, replace):
        self.out = df.copy()
        self.replace = replace
        self.new = {}          # new column name -> Series
        self.drop = set()      # original columns to drop (replace mode, one-hot)

    def taken(self, name):
        return name in self.out.columns or name in self.new

    def put(self, col, suffix, series):
        """Write one output column. Returns its name, or None if the name is already used."""
        if self.replace:
            self.out[col] = series
            return col
        name = f"{col}__{suffix}"
        if self.taken(name):
            return None
        self.new[name] = series
        return name

def _numeric(work, df, col, settings, log):
    x = df[col]
    if not pd.api.types.is_numeric_dtype(x):
        coerced = pd.to_numeric(x, errors="coerce")
        lost = int(x.notna().sum() - coerced.notna().sum())
        if lost > 0.1 * max(int(x.notna().sum()), 1):
            log.append(_entry(col, "skipped", reason=f"{lost} values are not numbers"))
            return
        x = coerced
    x = x.astype("float64")
    if x.notna().sum() == 0:
        log.append(_entry(col, "skipped", reason="no values"))
        return

    method = settings["scaling_per_column"].get(col, settings["scaling"])
    steps, params, values = [], {}, x

    if settings["log_skewed"] and x.notna().sum() >= 3 and x.min() >= 0:
        skew = x.skew()
        if np.isfinite(skew) and abs(skew) > settings["skew_threshold"]:
            values = np.log1p(x)
            steps.append("log1p")
            params["skew_before"] = _py(skew)
            params["skew_after"] = _py(values.skew())

    scaled, scale_info = (None, None)
    if method != "none":
        scaled, scale_info = _scale(values, method)
        if scaled is not None:
            steps.append(method)
            params.update(scale_info)

    if not steps:
        if method != "none":
            log.append(_entry(col, "skipped", reason=scale_info))
        return
    result = scaled if scaled is not None else values
    suffix = "scaled" if scaled is not None else "log1p"
    name = work.put(col, suffix, result)
    if name is None:
        log.append(_entry(col, "skipped", reason="output column name already exists"))
        return
    action = "scaled" if steps == [method] else "_".join(steps)
    extra = {}
    if scaled is None and method != "none":
        extra["not_scaled_because"] = scale_info
    log.append(_entry(col, action, method=method, steps=steps, output_columns=[name],
                      params=params, **extra))

def _boolean(work, df, col, log):
    s = df[col]
    if pd.api.types.is_bool_dtype(s):
        values = s.astype("int8")
    else:
        values = s.astype("string").str.strip().str.lower().map(TRUE_FALSE).astype("Int8")
    name = work.put(col, "int", values)
    if name is None:
        log.append(_entry(col, "skipped", reason="output column name already exists"))
        return
    log.append(_entry(col, "boolean_to_int", output_columns=[name]))

def _categorical(work, df, col, settings, log):
    s = df[col].astype(object)
    categories = s.dropna().unique()
    n = len(categories)
    if n == 0:
        log.append(_entry(col, "skipped", reason="no values"))
        return
    how = settings["encoding_per_column"].get(col, settings["encoding"])
    if how == "none":
        return
    if how == "auto":
        how = "onehot" if n <= settings["max_onehot_categories"] else "frequency"
    ordered = sorted(categories, key=str)
    shown = {"categories": [str(c) for c in ordered]} if n <= MAX_LOGGED_CATEGORIES else {}

    if how == "onehot":
        dummies = pd.get_dummies(s, prefix=col, prefix_sep="__", dtype="int8")
        names = list(dummies.columns)
        if any(work.taken(c) for c in names):
            log.append(_entry(col, "skipped", reason="output column name already exists"))
            return
        for c in names:
            work.new[c] = dummies[c]
        if work.replace:
            work.drop.add(col)
        log.append(_entry(col, "one_hot_encoded", output_columns=names, n_categories=n, **shown))
    elif how == "ordinal":
        mapping = {c: i for i, c in enumerate(ordered)}
        name = work.put(col, "ordinal", s.map(mapping).astype("Int64"))
        if name is None:
            log.append(_entry(col, "skipped", reason="output column name already exists"))
            return
        log.append(_entry(col, "ordinal_encoded", output_columns=[name], n_categories=n,
                          order="alphabetical", **shown))
    else:
        freq = s.value_counts(normalize=True)
        name = work.put(col, "freq", s.map(freq).astype("float64"))
        if name is None:
            log.append(_entry(col, "skipped", reason="output column name already exists"))
            return
        log.append(_entry(col, "frequency_encoded", output_columns=[name], n_categories=n))

def _datetime(work, df, col, settings, log):
    parts = settings["datetime_parts"]
    if not parts:
        return
    s = df[col]
    if pd.api.types.is_datetime64_any_dtype(s):
        parsed = s
    else:
        try:
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            parsed = pd.to_datetime(s, errors="coerce")
        if parsed.notna().sum() < 0.9 * max(int(s.notna().sum()), 1):
            log.append(_entry(col, "skipped", reason="values do not parse as dates"))
            return
    added = []
    for part in parts:
        name = f"{col}__{part}"
        if work.taken(name):
            continue
        work.new[name] = getattr(parsed.dt, part).astype("Int64")
        added.append(name)
    if added:
        log.append(_entry(col, "datetime_features", output_columns=added, parts=list(parts)))

def _text_length(work, df, col, log):
    name = f"{col}__len"
    if work.taken(name):
        return
    work.new[name] = df[col].astype("string").str.len().astype("Int64")
    log.append(_entry(col, "text_length", output_columns=[name]))

# main function
def transform(df, schema=None, config=None, columns=None):
    """Scale, encode and extract features. Returns (new_df, log).

    df      : the cleaned dataset (not changed)
    schema  : column types and meaning (a basic stand-in is built if None)
    config  : whole pipeline config, just the transform section, or None for defaults
    columns : optional list of columns to work on (default: all)
    """
    settings = get_transform_settings(config)
    schema = schema or basic_schema(df)
    work = _Work(df, replace=settings["mode"] == "replace")
    log = []

    for col in (list(columns) if columns is not None else list(df.columns)):
        if col not in df.columns:
            log.append(_entry(col, "skipped", reason="column not in dataset"))
            continue
        try:
            info = col_info(schema, col)
            semantic = info.get("semantic")
            reason = None
            if col in settings["skip_columns"]:
                reason = "column is in skip_columns"
            elif semantic in settings["skip_semantics"]:
                reason = f"{semantic} column: not transformed"
            elif df[col].notna().sum() == 0:
                reason = "every value is missing"
            if reason:
                log.append(_entry(col, "skipped", reason=reason))
                continue

            kind = _kind(df[col], info)
            if kind == "numeric":
                _numeric(work, df, col, settings, log)
            elif kind == "boolean":
                _boolean(work, df, col, log)
            elif kind == "categorical":
                _categorical(work, df, col, settings, log)
            elif kind == "datetime":
                _datetime(work, df, col, settings, log)
            elif kind == "text" and settings["text_length"]:
                _text_length(work, df, col, log)
        except Exception as exc:   # one broken column must not stop the others
            log.append(_entry(col, "error", error=f"{type(exc).__name__}: {exc}"))

    out = work.out.drop(columns=sorted(work.drop)) if work.drop else work.out
    if work.new:
        out = pd.concat([out, pd.DataFrame(work.new, index=out.index)], axis=1)
    return out, log
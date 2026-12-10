"""Normalisation (Module 2, Person 1): tidy types, text, dates and categories.

This is Person 1's notebook (Cadetx.ipynb: normalise_types, normalise_strings,
normalise_dates, normalise_categories) turned into reusable code. The four functions keep
their names, but instead of fixed RMA column names they follow the schema, so they work on
any dataset.

Rules this file follows:
- It never changes the dataframe you give it. Every function returns (new_df, log).
- Every change is logged as a plain dict (see _log_entry), as counts, never as values of
  personal columns.
- A value that cannot be read as the column's type becomes missing and is counted in the log
  (coerced_to_missing). It is never silently dropped or guessed. Words in a category column
  (like "Unspecified" in Month) stay as they are.
- Settings are in ds_config.yaml under normalisation.

Key functions:
    normalise(df, schema=None, config=None) -> (cleaned_df, log)     all four, in order
    normalise_strings / normalise_types / normalise_dates / normalise_categories
        (df, schema=None, config=None) -> (df, log)
"""
import numpy as np
import pandas as pd

from ds_config import get_config
from modules.module2_cleaning.src.parsing import to_boolean, to_datetime, to_number
from modules.module2_cleaning.src.schema_infer import infer_schema

STEP = "normalise"
NUMERIC_TYPES = {"integer", "float"}


def _log_entry(column, action, **detail):
    """One line of the cleaning log. Same shape as impute_stats; step is 'normalise'."""
    return {"step": STEP, "column": column, "action": action, **detail}


def _is_text(series):
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def _prepare(df, schema, config):
    cfg = get_config(config)
    schema = schema or infer_schema(df, config=config)
    return cfg, schema, ((schema or {}).get("columns") or {})


def _text_like_back(new, original):
    """Strings as an object Series with real NaN for missing, in the original's dtype family."""
    out = pd.Series(new.to_numpy(dtype=object, na_value=np.nan), index=new.index)
    if pd.api.types.is_string_dtype(original) and not pd.api.types.is_object_dtype(original):
        return out.astype(original.dtype)
    return out


# ------------------------------------------------------------------ strings

def normalise_strings(df, schema=None, config=None):
    """Remove spaces at the ends of text and collapse repeated spaces (per ds_config normalisation)."""
    cfg, schema, cols = _prepare(df, schema, config)
    norm = cfg["normalisation"]
    out, log = df.copy(), []
    for col in out.columns:
        s = out[col]
        if not _is_text(s) or isinstance(s.dtype, pd.CategoricalDtype):
            continue
        text = s.astype("string")
        new = text
        if norm["strip_text"]:
            new = new.str.strip()
        if norm["collapse_spaces"]:
            new = new.str.replace(r"\s+", " ", regex=True)
        changed = int(((new != text) & text.notna()).fillna(False).sum())
        if changed:
            out[col] = _text_like_back(new, s)
            log.append(_log_entry(col, "text_tidied", n_changed=changed))
    return out, log


# ------------------------------------------------------------------ types

def normalise_types(df, schema=None, config=None):
    """Numbers and true/false stored as text become real numbers and booleans, following the schema."""
    cfg, schema, cols = _prepare(df, schema, config)
    out, log = df.copy(), []
    for col in out.columns:
        s = out[col]
        col_type = (cols.get(col) or {}).get("type")
        if col_type in NUMERIC_TYPES and not pd.api.types.is_numeric_dtype(s):
            before = int(s.notna().sum())
            numbers = to_number(s)
            coerced = before - int(numbers.notna().sum())
            if col_type == "integer" and numbers.notna().all() and (numbers % 1 == 0).all():
                numbers = numbers.astype("int64")
            out[col] = numbers
            detail = {"to_type": col_type, "from_dtype": str(s.dtype)}
            if coerced:
                detail["coerced_to_missing"] = coerced
            log.append(_log_entry(col, "converted_type", **detail))
        elif col_type == "boolean" and not pd.api.types.is_bool_dtype(s):
            before = int(s.notna().sum())
            flags = to_boolean(s)
            coerced = before - int(flags.notna().sum())
            out[col] = flags.astype(bool) if flags.notna().all() else flags
            detail = {"to_type": "boolean", "from_dtype": str(s.dtype)}
            if coerced:
                detail["coerced_to_missing"] = coerced
            log.append(_log_entry(col, "converted_type", **detail))
    return out, log


# ------------------------------------------------------------------ dates

def normalise_dates(df, schema=None, config=None):
    """Dates stored as text become real dates (mixed formats allowed, per the schema)."""
    cfg, schema, cols = _prepare(df, schema, config)
    out, log = df.copy(), []
    for col in out.columns:
        s = out[col]
        if (cols.get(col) or {}).get("type") != "datetime" or pd.api.types.is_datetime64_any_dtype(s):
            continue
        before = int(s.notna().sum())
        dates = to_datetime(s, dayfirst=cfg["normalisation"]["dayfirst"])
        coerced = before - int(dates.notna().sum())
        out[col] = dates
        detail = {"to_type": "datetime", "from_dtype": str(s.dtype)}
        if coerced:
            detail["coerced_to_missing"] = coerced
        log.append(_log_entry(col, "converted_type", **detail))
    return out, log


# ------------------------------------------------------------------ categories

def _spelling_key(value):
    return " ".join(str(value).lower().split())


def normalise_categories(df, schema=None, config=None):
    """Make the spellings of a category consistent (per ds_config normalisation.category_case).

    most_common (default): 'corn', 'Corn ' and 'CORN' become the most frequent of those spellings.
    lower / upper / title: every value gets that case (Person 1's notebook used lower).
    none: leave the categories alone.
    """
    cfg, schema, cols = _prepare(df, schema, config)
    mode = cfg["normalisation"]["category_case"]
    hide = set(cfg["imputation"]["skip_semantics"])
    out, log = df.copy(), []
    if mode == "none":
        return out, log
    for col in out.columns:
        info = cols.get(col) or {}
        s = out[col]
        if info.get("type") != "categorical" or not _is_text(s) or isinstance(s.dtype, pd.CategoricalDtype):
            continue
        text = s.astype("string")
        if mode == "most_common":
            counts = text.value_counts()
            first_seen = {v: i for i, v in enumerate(text.dropna().unique())}
            ranked = sorted(counts.items(), key=lambda item: (-item[1], first_seen[item[0]]))   # ties: first seen
            best = {}
            for value, n in ranked:                              # most frequent first
                best.setdefault(_spelling_key(value), value)
            mapping = {value: best[_spelling_key(value)] for value in counts.index
                       if best[_spelling_key(value)] != value}
            if not mapping:
                continue
            new = text.map(lambda v: mapping.get(v, v) if pd.notna(v) else v)
            n_changed = int(text.isin(list(mapping)).sum())
            detail = {"mode": mode, "n_changed": n_changed, "n_spellings_merged": len(mapping)}
            if info.get("semantic") not in hide:
                detail["examples"] = [{"from": k, "to": v} for k, v in list(mapping.items())[:5]]
        else:
            new = {"lower": text.str.lower, "upper": text.str.upper, "title": text.str.title}[mode]()
            n_changed = int(((new != text) & text.notna()).fillna(False).sum())
            if not n_changed:
                continue
            detail = {"mode": mode, "n_changed": n_changed}
        out[col] = _text_like_back(new, s)
        log.append(_log_entry(col, "categories_standardised", **detail))
    return out, log


# ------------------------------------------------------------------ all four

def normalise(df, schema=None, config=None):
    """Tidy text, then types, dates and categories. Returns (cleaned_df, log).

    schema : Person 1's schema from infer_schema (inferred from df if None). Infer it from the
             raw data, before normalising, because types are judged on the raw text.
    """
    cfg, schema, _ = _prepare(df, schema, config)
    out, log = df, []
    for step in (normalise_strings, normalise_types, normalise_dates, normalise_categories):
        out, step_log = step(out, schema, config)
        log.extend(step_log)
    if out is df:
        out = df.copy()
    return out, log

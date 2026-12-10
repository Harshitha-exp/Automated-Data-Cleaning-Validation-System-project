"""Schema inference (Module 2, Person 1): work out what each column is.

infer_schema(df) returns a schema in the shape the rest of Module 2 reads:

    {"schema_version": "infer-1",
     "columns": {col: {"type": "integer|float|boolean|datetime|categorical|text",
                       "semantic": "id|email|phone|person_name|...|None",
                       "min": number or None, "max": number or None,
                       "allowed_values": list or None, "format_regex": text or None,
                       "nullable": True/False,
                       "observed": {"n_unique": int, "min": ..., "max": ...}}}}

Only "type" and "semantic" are needed for imputation; min, max, allowed_values and
format_regex are the rules that quality scoring checks values against.

Rules this file follows:
- It never changes the dataframe. It works on a random sample (default 50,000 values per column).
- Ranges are never copied from the data (that would make every value look valid). min is only
  set to 0 for columns that cannot be negative by their meaning (amounts, counts, acreage...)
  and have no negatives, and a year column gets 1900 to 2100. Pass overrides for anything else.
- A text column that is mostly numbers but also holds a few words (like Month with
  "Unspecified") is a category column, so those words are kept, not turned into gaps.
- Settings are in ds_config.yaml under schema_inference.
"""
import re

import numpy as np
import pandas as pd

from ds_config import get_config
from modules.module2_cleaning.src.parsing import boolean_share, looks_like_date, to_datetime, to_number

SCHEMA_VERSION = "infer-1"
SAMPLE_SIZE = 50_000

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PHONE = re.compile(r"^\+?[0-9][0-9 ()\-]{6,18}[0-9]$")
_IPV4 = re.compile(r"^(\d{1,3}\.){3}\d{1,3}$")
EMAIL_REGEX = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
PHONE_REGEX = r"^\+?[0-9][0-9 ()\-]{6,18}[0-9]$"

ID_WORDS = {"id", "uuid", "guid", "key", "fips"}
NAME_WORDS = {"first", "last", "full", "given", "sur", "forename", "surname", "customer", "employee",
              "person", "patient", "student", "user", "client"}


def _tokens(name):
    """Lower-case words in a column name: 'CustomerName', 'customer_name' and 'Customer name' all give {customer, name}."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return {w for w in re.split(r"[\s_\-./()]+", text.lower()) if w}


def _share(series, pattern):
    text = series.dropna().astype(str).str.strip()
    return float(text.str.match(pattern).mean()) if len(text) else 0.0


def _semantic(name, series, col_type, n_rows):
    """What the column means, from its name and, for a few kinds, from its values (None if unclear)."""
    tokens = _tokens(name)
    if tokens & {"email", "mail"} or (col_type in ("text", "categorical") and _share(series, _EMAIL) >= 0.9):
        return "email"
    if tokens & {"phone", "mobile", "telephone", "tel"}:
        return "phone"
    if tokens & {"dob", "birth", "birthday"}:
        return "date_of_birth"
    if tokens & {"ssn", "nin", "passport"} or (tokens & {"national"} and tokens & {"id", "number", "no", "insurance"}):
        return "national_id"
    if tokens & {"card", "credit", "iban"} and tokens & {"number", "no", "card", "iban"}:
        return "credit_card"
    if tokens & {"ip"} and (tokens & {"address", "addr"} or _share(series, _IPV4) >= 0.9):
        return "ip_address"
    if col_type in ("text", "categorical") and _share(series, _IPV4) >= 0.9:
        return "ip_address"
    if tokens & {"address", "street"}:
        return "address"
    if tokens & {"zip", "zipcode", "postcode", "postal"}:
        return "zip"
    if "name" in tokens and tokens & NAME_WORDS:
        return "person_name"
    if tokens & ID_WORDS:
        return "id"
    known = series.dropna()
    if col_type == "integer" and len(known) >= 20 and known.nunique() / len(known) >= 0.99:
        return "id"                       # a whole-number column where nearly every value is different
    return None


def _column_type(series, cfg):
    """(type, notes) for one column, judged on a sample."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    known = series.dropna()
    if pd.api.types.is_numeric_dtype(series):
        if pd.api.types.is_integer_dtype(series):
            return "integer"
        if len(known) and (known % 1 == 0).all() and np.isfinite(known).all():
            return "integer"              # whole numbers stored as float because of gaps
        return "float"
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(object)
        known = series.dropna()
    if known.empty:
        return "text"
    si = cfg["schema_inference"]
    if boolean_share(known) >= si["type_parse_share"]:
        return "boolean"
    n_unique = known.nunique()
    numbers = to_number(known)
    parsed = float(numbers.notna().mean())
    n_failed = int(numbers.isna().sum())
    if parsed >= si["type_parse_share"] and (n_failed == 0 or n_unique > si["categorical_max_unique"]):
        values = numbers.dropna()
        whole = bool((values % 1 == 0).all()) and not known.astype(str).str.contains(r"\.", regex=True).any()
        return "integer" if whole else "float"
    if looks_like_date(known) >= si["type_parse_share"]:
        if float(to_datetime(known).notna().mean()) >= si["type_parse_share"]:
            return "datetime"
    if n_unique <= si["categorical_max_unique"] or n_unique / len(known) <= si["categorical_max_ratio"]:
        return "categorical"
    return "text"


def infer_schema(df, overrides=None, config=None, sample_size=SAMPLE_SIZE):
    """Work out the schema of a dataframe.

    df        : the dataset (not changed)
    overrides : {column: {key: value}} laid on top, e.g. {"Liability (US$)": {"min": 0}}
    config    : optional dict of settings to change (see ds_config.yaml)
    """
    cfg = get_config(config)
    si = cfg["schema_inference"]
    non_negative = set(si["non_negative_words"])
    columns = {}
    for col in df.columns:
        series = df[col]
        if len(series) > sample_size:
            series = series.sample(sample_size, random_state=0)
        col_type = _column_type(series, cfg)
        semantic = _semantic(col, series, col_type, len(series))
        tokens = _tokens(col)
        lo = hi = None
        numeric_values = None
        if col_type in ("integer", "float"):
            numeric_values = series if pd.api.types.is_numeric_dtype(series) else to_number(series)
            numeric_values = numeric_values.dropna()
            if "year" in tokens and col_type == "integer":
                lo, hi = 1900, 2100
            elif tokens & non_negative and len(numeric_values) and (numeric_values >= 0).all():
                lo = 0
        observed = {"n_unique": int(series.nunique())}
        if numeric_values is not None and len(numeric_values):
            observed.update({"min": float(numeric_values.min()), "max": float(numeric_values.max())})
        columns[col] = {
            "type": col_type, "semantic": semantic, "min": lo, "max": hi,
            "allowed_values": None,
            "format_regex": {"email": EMAIL_REGEX, "phone": PHONE_REGEX}.get(semantic),
            "nullable": bool(df[col].isna().any()),
            "observed": observed,
        }
    for col, extra in (overrides or {}).items():
        if col in columns:
            columns[col].update(extra)
    return {"schema_version": SCHEMA_VERSION, "columns": columns}

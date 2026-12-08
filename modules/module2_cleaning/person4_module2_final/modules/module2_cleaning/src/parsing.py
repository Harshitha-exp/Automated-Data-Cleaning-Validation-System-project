"""Small shared helpers for reading numbers, dates and booleans out of text.

Used by schema_infer.py (to decide a column's type) and normalise.py (to convert it), so
both always agree on what counts as a number or a date.
"""
import re

import numpy as np
import pandas as pd

TRUE_WORDS = {"true", "t", "yes", "y"}
FALSE_WORDS = {"false", "f", "no", "n"}
_DATE_LIKE = re.compile(
    r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2})?)?"      # 2024-03-15, 2024-03-15 10:30
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"                                     # 15/03/2024
    r"|\d{1,2}[ -](jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[ -,]*\d{2,4}"   # 15 Mar 2024
    r"|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2},? \d{2,4})\s*$",  # Mar 15, 2024
    re.IGNORECASE)


def _as_object(series):
    """Text values as an object array with real NaN for missing (works for str, string and object dtypes)."""
    return pd.Series(series.astype("string").to_numpy(dtype=object, na_value=np.nan), index=series.index)


def to_number(series):
    """Numbers read from text: handles spaces, a leading currency sign and thousands commas.
    Anything that is not a number becomes NaN. Returns a float64 Series."""
    text = _as_object(series)
    text = text.str.strip().str.replace(r"^[£$€]\s*", "", regex=True)
    text = text.str.replace(r"(?<=\d),(?=\d{3}(?:\D|$))", "", regex=True)
    return pd.to_numeric(text, errors="coerce").astype("float64")


def looks_like_date(series):
    """Share of the non-missing values that are written like a date (2024-03-15, 15/03/2024, 15 Mar 2024)."""
    text = _as_object(series).dropna()
    if text.empty:
        return 0.0
    return float(text.str.match(_DATE_LIKE).mean())


def to_datetime(series, dayfirst=False):
    """Dates read from text (mixed formats allowed). Anything that is not a date becomes NaT."""
    return pd.to_datetime(_as_object(series), errors="coerce", format="mixed", dayfirst=dayfirst)


def to_boolean(series):
    """True/False read from text (true/false, yes/no, y/n, t/f). Other values become missing.
    Returns an object Series holding True, False and NaN."""
    text = _as_object(series).str.strip().str.lower()
    out = pd.Series(np.nan, index=series.index, dtype=object)
    out[text.isin(TRUE_WORDS)] = True
    out[text.isin(FALSE_WORDS)] = False
    return out


def boolean_share(series):
    """Share of non-missing values that are true/false words (0/1 are left to the number rule)."""
    text = _as_object(series).dropna().str.strip().str.lower()
    if text.empty:
        return 0.0
    return float(text.isin(TRUE_WORDS | FALSE_WORDS).mean())

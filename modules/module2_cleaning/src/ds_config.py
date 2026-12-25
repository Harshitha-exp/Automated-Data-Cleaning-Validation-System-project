"""Settings loader for Module 2 (schema, normalisation, duplicates, imputation, quality, pipeline).

Settings live in ds_config.yaml. A misspelt or invalid setting raises a clear
error when the settings are loaded, the same way the rule engine does.
"""
import copy
from pathlib import Path
import yaml

DEFAULT_PATH = Path(__file__).parent / "ds_config.yaml"
SUPPORTED_VERSION = 1

ALLOWED_KEYS = {
    "top": {"version", "null_markers", "schema_inference", "normalisation", "duplicates",
            "imputation", "quality", "ml_imputation", "pipeline", "transform"},
    "schema_inference": {"type_parse_share", "categorical_max_unique", "categorical_max_ratio",
                         "non_negative_words"},
    "normalisation": {"strip_text", "collapse_spaces", "category_case", "dayfirst"},
    "duplicates": {"subset", "keep", "fuzzy", "fuzzy_action", "fuzzy_columns", "fuzzy_threshold",
                   "fuzzy_max_rows", "fuzzy_max_block"},
    "pipeline": {"normalise", "deduplicate", "imputation", "transform", "score_quality"},
    "imputation": {"max_missing_share", "numeric_strategy", "categorical_strategy",
                   "categorical_constant", "group_fallback", "boolean_strategy", "impute_text",
                   "skip_semantics", "skip_columns", "group_by"},
    "quality": {"weights", "sample_size", "duplicate_subset", "categorical_max_ratio"},
    "ml_imputation": {"method", "methods", "n_neighbors", "max_iter", "max_train_rows",
                      "max_feature_levels", "max_target_levels", "max_missing_share",
                      "log_skew_threshold", "eval_mask_share", "eval_max_rows", "eval_min_known",
                      "selection_metric", "tie_tolerance", "auto_fallback_to_statistical", "seed"},
}
NUMERIC_STRATEGIES = {"mean", "median"}
CATEGORICAL_STRATEGIES = {"mode", "constant"}
QUALITY_DIMENSIONS = {"completeness", "uniqueness", "validity", "consistency"}
ML_METHODS = {"knn", "regression", "iterative"}
ML_SELECTION_METRICS = {"mae", "rmse"}
CATEGORY_CASES = {"none", "lower", "upper", "title", "most_common"}
KEEP_CHOICES = {"first", "last"}
FUZZY_ACTIONS = {"flag", "drop"}
PIPELINE_IMPUTATION = ML_METHODS | {"auto", "statistical", "none"}

def _merge(base, override):
    """Copy of base with the values from override laid on top (sections are merged)."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict) and key != "group_by":
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out

def _check_text_list(name, value):
    if not isinstance(value, list):
        raise ValueError(f"'{name}' must be a list")
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"'{name}' has a non-text item ({item!r}). "
                             f"In YAML, put quotes around words like no, yes, on, off, y, n.")

def validate_ds_config(config):
    """Stop early, with a clear message, if the settings have a mistake."""
    if not isinstance(config, dict):
        raise ValueError("settings must be a mapping")
    if config.get("version", SUPPORTED_VERSION) != SUPPORTED_VERSION:
        raise ValueError(f"unsupported config version: {config.get('version')}")

    unknown = set(config) - ALLOWED_KEYS["top"]
    if unknown:
        raise ValueError(f"unknown setting(s): {sorted(unknown)}")
    for section in ("schema_inference", "normalisation", "duplicates", "imputation", "quality",
                    "ml_imputation", "pipeline"):
        unknown = set(config.get(section, {})) - ALLOWED_KEYS[section]
        if unknown:
            raise ValueError(f"'{section}' has unknown setting(s): {sorted(unknown)}")

    _check_text_list("null_markers", config.get("null_markers", []))

    imp = config.get("imputation", {})
    if not 0 < imp.get("max_missing_share", 0.6) <= 1:
        raise ValueError("'max_missing_share' must be above 0 and at most 1")
    if imp.get("numeric_strategy", "median") not in NUMERIC_STRATEGIES:
        raise ValueError(f"'numeric_strategy' must be one of {sorted(NUMERIC_STRATEGIES)}")
    for key in ("categorical_strategy", "boolean_strategy"):
        if imp.get(key, "mode") not in CATEGORICAL_STRATEGIES:
            raise ValueError(f"'{key}' must be one of {sorted(CATEGORICAL_STRATEGIES)}")
    if imp.get("group_fallback", "mode") not in CATEGORICAL_STRATEGIES:
        raise ValueError(f"'group_fallback' must be one of {sorted(CATEGORICAL_STRATEGIES)}")
    _check_text_list("skip_semantics", imp.get("skip_semantics", []))
    _check_text_list("skip_columns", imp.get("skip_columns", []))
    group_by = imp.get("group_by", {})
    if not isinstance(group_by, dict):
        raise ValueError("'group_by' must be a mapping of column -> list of columns")
    for col, keys in group_by.items():
        if not isinstance(col, str):
            raise ValueError(f"'group_by' column name {col!r} must be text")
        _check_text_list(f"group_by[{col}]", keys)

    qual = config.get("quality", {})
    weights = qual.get("weights", {})
    if set(weights) - QUALITY_DIMENSIONS:
        raise ValueError(f"'weights' has unknown dimension(s): {sorted(set(weights) - QUALITY_DIMENSIONS)}")
    if any((not isinstance(w, (int, float))) or w < 0 for w in weights.values()):
        raise ValueError("'weights' must be numbers that are 0 or more")
    if weights and sum(weights.values()) <= 0:
        raise ValueError("'weights' must not all be zero")
    if qual.get("sample_size", 1) < 1:
        raise ValueError("'sample_size' must be at least 1")
    subset = qual.get("duplicate_subset")
    if subset is not None:
        _check_text_list("duplicate_subset", subset)
    if not 0 < qual.get("categorical_max_ratio", 0.5) <= 1:
        raise ValueError("'categorical_max_ratio' must be above 0 and at most 1")

    validate_ml_section(config.get("ml_imputation", {}))
    validate_cleaning_sections(config)

def _check_number(name, value, low=None, high=None, integer=False, low_open=False):
    """Raise a clear error unless value is a number (an int if integer=True) inside the range."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    if integer:
        ok = isinstance(value, int) and not isinstance(value, bool)
    if ok and low is not None:
        ok = value > low if low_open else value >= low
    if ok and high is not None:
        ok = value <= high
    if not ok:
        kind = "a whole number" if integer else "a number"
        bounds = ""
        if low is not None:
            bounds += f" {'above' if low_open else 'of at least'} {low}"
        if high is not None:
            bounds += f"{' and' if bounds else ''} of at most {high}"
        raise ValueError(f"'{name}' must be {kind}{bounds}")

def validate_ml_section(ml):
    """Checks for the ml_imputation settings (used by validate_ds_config)."""
    if ml.get("method", "auto") not in ML_METHODS | {"auto"}:
        raise ValueError(f"'method' must be one of {sorted(ML_METHODS | {'auto'})}")
    methods = ml.get("methods", sorted(ML_METHODS))
    _check_text_list("methods", methods)
    if not methods or set(methods) - ML_METHODS:
        raise ValueError(f"'methods' must be a non-empty list from {sorted(ML_METHODS)}")
    _check_number("n_neighbors", ml.get("n_neighbors", 5), low=1, integer=True)
    _check_number("max_iter", ml.get("max_iter", 10), low=1, integer=True)
    _check_number("max_train_rows", ml.get("max_train_rows", 20000), low=50, integer=True)
    _check_number("max_feature_levels", ml.get("max_feature_levels", 20), low=2, integer=True)
    _check_number("max_target_levels", ml.get("max_target_levels", 50), low=2, integer=True)
    _check_number("max_missing_share", ml.get("max_missing_share", 0.9), low=0, high=1, low_open=True)
    _check_number("log_skew_threshold", ml.get("log_skew_threshold", 2.0), low=0, low_open=True)
    _check_number("eval_mask_share", ml.get("eval_mask_share", 0.1), low=0, high=0.9, low_open=True)
    _check_number("eval_max_rows", ml.get("eval_max_rows", 20000), low=100, integer=True)
    _check_number("eval_min_known", ml.get("eval_min_known", 50), low=10, integer=True)
    if ml.get("selection_metric", "mae") not in ML_SELECTION_METRICS:
        raise ValueError(f"'selection_metric' must be one of {sorted(ML_SELECTION_METRICS)}")
    _check_number("tie_tolerance", ml.get("tie_tolerance", 0.01), low=0, high=0.5)
    if not isinstance(ml.get("auto_fallback_to_statistical", True), bool):
        raise ValueError("'auto_fallback_to_statistical' must be true or false")
    _check_number("seed", ml.get("seed", 0), integer=True)

def _check_bool(name, value):
    if not isinstance(value, bool):
        raise ValueError(f"'{name}' must be true or false")

def validate_cleaning_sections(config):
    """Checks for schema_inference, normalisation, duplicates and pipeline (Person 1 and 4)."""
    si = config.get("schema_inference", {})
    _check_number("type_parse_share", si.get("type_parse_share", 0.95), low=0.5, high=1)
    _check_number("categorical_max_unique", si.get("categorical_max_unique", 50), low=2, integer=True)
    _check_number("categorical_max_ratio", si.get("categorical_max_ratio", 0.2), low=0, high=1, low_open=True)
    _check_text_list("non_negative_words", si.get("non_negative_words", []))

    norm = config.get("normalisation", {})
    _check_bool("strip_text", norm.get("strip_text", True))
    _check_bool("collapse_spaces", norm.get("collapse_spaces", True))
    _check_bool("dayfirst", norm.get("dayfirst", False))
    if norm.get("category_case", "most_common") not in CATEGORY_CASES:
        raise ValueError(f"'category_case' must be one of {sorted(CATEGORY_CASES)}")

    dup = config.get("duplicates", {})
    for name in ("subset", "fuzzy_columns"):
        if dup.get(name) is not None:
            _check_text_list(name, dup[name])
    if dup.get("keep", "first") not in KEEP_CHOICES:
        raise ValueError(f"'keep' must be one of {sorted(KEEP_CHOICES)}")
    _check_bool("fuzzy", dup.get("fuzzy", True))
    if dup.get("fuzzy_action", "flag") not in FUZZY_ACTIONS:
        raise ValueError(f"'fuzzy_action' must be one of {sorted(FUZZY_ACTIONS)}")
    _check_number("fuzzy_threshold", dup.get("fuzzy_threshold", 0.9), low=0.5, high=1)
    _check_number("fuzzy_max_rows", dup.get("fuzzy_max_rows", 50000), low=2, integer=True)
    _check_number("fuzzy_max_block", dup.get("fuzzy_max_block", 200), low=2, integer=True)

    pipe = config.get("pipeline", {})
    for name in ("normalise", "deduplicate", "transform", "score_quality"):
        _check_bool(name, pipe.get(name, True))
    if pipe.get("imputation", "auto") not in PIPELINE_IMPUTATION:
        raise ValueError(f"pipeline 'imputation' must be one of {sorted(PIPELINE_IMPUTATION)}")

def get_config(config=None, path=None):
    """Settings from ds_config.yaml, with any values in `config` laid on top.

    config : optional dict with only the settings you want to change
    path   : optional other YAML file to use instead of ds_config.yaml
    """
    with open(path or DEFAULT_PATH, encoding="utf-8") as f:
        base = yaml.safe_load(f)
    merged = _merge(base, config)
    validate_ds_config(merged)
    return merged
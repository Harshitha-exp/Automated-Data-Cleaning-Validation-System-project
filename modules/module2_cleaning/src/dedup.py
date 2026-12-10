"""Duplicate detection (Module 2, Person 4): exact and fuzzy duplicate rows.

- Exact duplicates: rows that are identical (in all columns, or in the columns listed in
  ds_config.yaml duplicates.subset). One copy stays (keep: first | last), the rest are removed.
- Fuzzy duplicates: rows that agree on every other column but whose text differs by a typo or
  a spelling variant ("Jon Smith" and "John Smith", "Alabma" and "Alabama"). Rows are compared
  only inside groups that match exactly on all non-text columns (identifier columns are
  ignored, since duplicate records usually have different ids), so the check stays fast.
  By default they are FLAGGED in the log and kept (duplicates.fuzzy_action: flag), because
  near-matches can be genuinely different records. Set fuzzy_action: drop to remove them.

Rules this file follows:
- It never changes the dataframe you give it. It returns a cleaned copy plus a log.
- The log has counts and row labels (the dataframe's index), never cell values.
- Row labels are kept as they were, so every removed row can be traced to the original data.

Key functions:
    remove_duplicates(df, schema=None, config=None) -> (cleaned_df, log)
    find_fuzzy_duplicates(df, schema=None, config=None) -> (clusters, info)
"""
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from ds_config import get_config
from modules.module2_cleaning.src.schema_infer import infer_schema

STEP = "deduplicate"
MAX_COMPARISONS = 500_000      # stop comparing pairs of rows after this many (keeps run time bounded)
EXAMPLE_LIMIT = 10


def _log_entry(column, action, **detail):
    """One line of the cleaning log. Same shape as the other steps; step is 'deduplicate'."""
    return {"step": STEP, "column": column, "action": action, **detail}


def _labels(index_values):
    """Row labels as plain JSON-safe values."""
    return [v.item() if isinstance(v, np.generic) else v for v in index_values]


def _text_columns(df, cols, hide):
    """Columns to compare as text when duplicates.fuzzy_columns is not set."""
    picked = []
    for col in df.columns:
        info = cols.get(col) or {}
        is_text = pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])
        if is_text and info.get("type") in ("text", "categorical") and info.get("semantic") not in (hide - {"person_name", "address"}):
            picked.append(col)
    return picked


def _similarity(a, b):
    """0 to 1: how alike two text values are (case ignored). Two missing values are alike; one missing is not."""
    a_missing, b_missing = pd.isna(a), pd.isna(b)
    if a_missing and b_missing:
        return 1.0
    if a_missing or b_missing:
        return 0.0
    a, b = str(a).lower(), str(b).lower()
    if a == b:
        return 1.0
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    if matcher.real_quick_ratio() < 0.5 or matcher.quick_ratio() < 0.5:
        return 0.0
    return matcher.ratio()


class _Groups:
    """Tiny union-find, to join pairs of similar rows into clusters."""
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def find_fuzzy_duplicates(df, schema=None, config=None):
    """Clusters of near-duplicate rows.

    Returns (clusters, info). clusters is a list of lists of row labels (each list has at least
    two rows, in the order they appear); info says what was compared or why nothing was.
    """
    cfg = get_config(config)
    dup = cfg["duplicates"]
    schema = schema or infer_schema(df, config=config)
    cols = (schema or {}).get("columns") or {}
    info = {"columns": None, "threshold": dup["fuzzy_threshold"]}
    if len(df) < 2:
        return [], dict(info, skipped="fewer than two rows")
    if len(df) > dup["fuzzy_max_rows"]:
        return [], dict(info, skipped=f"{len(df)} rows is above fuzzy_max_rows ({dup['fuzzy_max_rows']})")
    hide = set(cfg["imputation"]["skip_semantics"])
    fuzzy_cols = dup["fuzzy_columns"] if dup["fuzzy_columns"] is not None else _text_columns(df, cols, hide)
    fuzzy_cols = [c for c in fuzzy_cols if c in df.columns]
    # identifier columns (a different id on every record) cannot be used to decide that two rows match
    block_cols = [c for c in df.columns if c not in fuzzy_cols and (cols.get(c) or {}).get("semantic") != "id"]
    info["columns"] = fuzzy_cols
    if not fuzzy_cols:
        return [], dict(info, skipped="no text columns to compare")
    if not block_cols:
        return [], dict(info, skipped="no other columns to group rows by")

    # rows that agree on every non-text column are compared with each other
    keys = pd.util.hash_pandas_object(df[block_cols].astype(object).where(df[block_cols].notna(), "<NA>"),
                                      index=False)
    groups = df.groupby(keys.to_numpy(), sort=False).indices
    union, budget, compared, truncated = _Groups(), MAX_COMPARISONS, 0, False
    for positions in groups.values():
        if len(positions) < 2:
            continue
        if len(positions) > dup["fuzzy_max_block"]:
            info.setdefault("oversized_groups_skipped", 0)
            info["oversized_groups_skipped"] += 1
            continue
        block = df.iloc[positions]
        values = block[fuzzy_cols].to_numpy(dtype=object)
        labels = list(block.index)
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if compared >= budget:
                    truncated = True
                    break
                compared += 1
                if all(_similarity(values[i][k], values[j][k]) >= dup["fuzzy_threshold"]
                       for k in range(len(fuzzy_cols))):
                    union.union(labels[i], labels[j])
            if truncated:
                break
        if truncated:
            break
    info["pairs_compared"] = compared
    if truncated:
        info["stopped_early"] = f"stopped after {MAX_COMPARISONS} comparisons"
    clusters = {}
    for label in list(union.parent):
        clusters.setdefault(union.find(label), []).append(label)
    order = {label: n for n, label in enumerate(df.index)}
    result = [sorted(members, key=order.get) for members in clusters.values() if len(members) > 1]
    result.sort(key=lambda members: order[members[0]])
    return result, info


def remove_duplicates(df, schema=None, config=None):
    """Remove exact duplicates, and flag (or remove) near-duplicates. Returns (cleaned_df, log)."""
    cfg = get_config(config)
    dup = cfg["duplicates"]
    schema = schema or infer_schema(df, config=config)
    out, log = df.copy(), []

    subset = dup["subset"]
    if subset is not None:
        missing = [c for c in subset if c not in out.columns]
        if missing:
            log.append(_log_entry(None, "skipped", reason=f"duplicate columns not in dataset: {missing}"))
            subset = None
    exact = out.duplicated(subset=subset, keep=dup["keep"])
    n_exact = int(exact.sum())
    if n_exact:
        log.append(_log_entry(None, "removed_exact_duplicates", n_removed=n_exact, keep=dup["keep"],
                              subset=subset, n_rows_before=len(out), n_rows_after=len(out) - n_exact,
                              example_rows=_labels(out.index[exact][:EXAMPLE_LIMIT])))
        out = out[~exact]
    else:
        log.append(_log_entry(None, "no_exact_duplicates", subset=subset, n_rows=len(out)))

    if dup["fuzzy"]:
        clusters, info = find_fuzzy_duplicates(out, schema, config)
        if "skipped" in info:
            log.append(_log_entry(None, "fuzzy_check_skipped", reason=info["skipped"]))
        else:
            extra = {k: v for k, v in info.items() if k in ("oversized_groups_skipped", "stopped_early")}
            if not clusters:
                log.append(_log_entry(None, "no_fuzzy_duplicates", compared_columns=info["columns"],
                                      threshold=info["threshold"], pairs_compared=info["pairs_compared"], **extra))
            else:
                n_extra_rows = sum(len(c) - 1 for c in clusters)
                detail = {"n_clusters": len(clusters), "n_rows_extra": n_extra_rows,
                          "compared_columns": info["columns"], "threshold": info["threshold"],
                          "example_clusters": [_labels(c) for c in clusters[:EXAMPLE_LIMIT]], **extra}
                if dup["fuzzy_action"] == "drop":
                    # all but one row per cluster; keep: first keeps the earliest, last the latest
                    drop = [label for c in clusters for label in (c[1:] if dup["keep"] == "first" else c[:-1])]
                    out = out.drop(index=drop)
                    log.append(_log_entry(None, "removed_fuzzy_duplicates", n_removed=len(drop),
                                          n_rows_after=len(out), **detail))
                else:
                    log.append(_log_entry(None, "flagged_fuzzy_duplicates", **detail))
    return out, log

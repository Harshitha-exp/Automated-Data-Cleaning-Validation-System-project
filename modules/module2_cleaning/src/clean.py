"""The Module 2 cleaning pipeline (Person 4): one call that runs everyone's part.

    clean(df) -> (cleaned_df, log)

The steps, in order (each can be switched off in ds_config.yaml under pipeline):

    1. null markers   values like N/A, NA, null become real gaps            (Person 2's apply_null_markers)
    2. schema         what each column is: type, meaning, ranges             (Person 1: schema_infer.py)
    3. quality before score the raw data                                     (Person 2: quality_score.py)
    4. normalise      tidy text, convert types and dates, align categories   (Person 1: normalise.py)
    5. duplicates     remove exact duplicates, flag near-duplicates          (Person 4: dedup.py)
    6. impute         fill gaps with the best method per column              (Person 3: impute_ml.py, with
                      and, where ML cannot or should not, the statistical     Person 2: impute_stats.py)
                      fill
    7. transform      scaling / encoding, only when asked and available      (Person 2: transform, optional)
    8. quality after  score the cleaned data and the change                  (Person 2: quality_score.py)

Rules this file follows:
- It never changes the dataframe you give it.
- One failing step does not stop the others: the error is logged and the data from before that
  step carries on. A step that fails never loses data.
- The log is plain JSON-safe data in the format of schemas/cleaning_log.schema.json (the
  contract with the other modules). It holds counts, column names and row labels, never cell
  values of personal columns.
- clean() writes nothing to disk; write_outputs() writes cleaned_data.csv and cleaning_log.json.

Key functions:
    clean(df, schema=None, config=None, overrides=None) -> (cleaned_df, log)
    write_outputs(cleaned_df, log, out_dir) -> (csv_path, log_path)
    read_dataframe(filename, raw_bytes) -> df        (csv, tsv, xlsx, parquet)

From a terminal:  python clean.py input.csv --out results/
"""
import argparse
import io
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ds_config import get_config
from modules.module2_cleaning.src.dedup import remove_duplicates
from impute_ml import comparison_section, evaluate_imputers, impute_ml
from impute_stats import apply_null_markers, impute_statistical
from modules.module2_cleaning.src.normalise import normalise
from quality_score import score_before_after
from modules.module2_cleaning.src.schema_infer import infer_schema

LOG_VERSION = "1.0"
STEP = "pipeline"
SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xlsm", ".parquet"}


# ---------------------------------------------------------------- reading and writing

def read_dataframe(filename, raw):
    """A dataframe from uploaded bytes. Raises ValueError with a plain message if it cannot be read."""
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    buf = io.BytesIO(raw)
    try:
        if ext in (".csv", ".tsv"):
            return pd.read_csv(buf, sep="\t" if ext == ".tsv" else ",", low_memory=False)
        if ext in (".xlsx", ".xlsm"):
            return pd.read_excel(buf, engine="openpyxl")
        return pd.read_parquet(buf)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not parse file: {exc}") from exc


def to_jsonable(value):
    """Plain Python data that json.dumps accepts (numpy numbers, NaN, dates and sets converted)."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if value is pd.NaT or value is pd.NA:
        return None
    return value


def write_outputs(cleaned_df, log, out_dir):
    """Write cleaned_data.csv and cleaning_log.json into out_dir. Returns their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, log_path = out_dir / "cleaned_data.csv", out_dir / "cleaning_log.json"
    cleaned_df.to_csv(csv_path, index=False)
    log_path.write_text(json.dumps(to_jsonable(log), indent=2), encoding="utf-8")
    return csv_path, log_path


# ---------------------------------------------------------------- the pipeline

class _Run:
    """Collects the step records and log entries of one clean() call."""

    def __init__(self):
        self.steps, self.entries, self.warnings = [], [], []

    def step(self, name, fn, data, enabled=True, reason_disabled="turned off in settings"):
        """Run fn(data) -> (new_data, entries) and record how it went. On an error, `data` carries on."""
        if not enabled:
            self.steps.append({"name": name, "status": "skipped", "seconds": 0.0, "n_entries": 0,
                               "reason": reason_disabled})
            return data
        start = time.perf_counter()
        try:
            new_data, entries = fn(data)
        except Exception as exc:  # noqa: BLE001  (a failing step must not stop the pipeline)
            message = f"{type(exc).__name__}: {exc}"
            self.entries.append({"step": name, "column": None, "action": "error", "error": message})
            self.steps.append({"name": name, "status": "error", "seconds": round(time.perf_counter() - start, 3),
                               "n_entries": 1, "reason": message})
            self.warnings.append(f"step '{name}' failed and was skipped: {message}")
            return data
        self.entries.extend(entries)
        self.steps.append({"name": name, "status": "ok", "seconds": round(time.perf_counter() - start, 3),
                           "n_entries": len(entries)})
        return new_data


def _sum(entries, key, actions=None):
    return int(sum(e.get(key, 0) or 0 for e in entries if actions is None or e["action"] in actions))


def clean(df, schema=None, config=None, overrides=None):
    """Clean a dataset. Returns (cleaned_df, log).

    df        : the raw dataset (not changed)
    schema    : a ready-made schema (from infer_schema); inferred from the data if None
    config    : optional dict of settings to change (see ds_config.yaml)
    overrides : {column: {key: value}} laid on the inferred schema, e.g. {"Liability (US$)": {"min": 0}}
    log       : JSON-safe dict, see schemas/cleaning_log.schema.json
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean() needs a pandas DataFrame")
    cfg = get_config(config)
    pipe = cfg["pipeline"]
    run = _Run()
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    rows_in, cols_in = df.shape
    missing_before = int(apply_null_markers(df, cfg["null_markers"]).isna().sum().sum())
    state = {"schema": schema, "evaluation": None, "quality": None}

    if df.empty:
        run.warnings.append("the dataset has no rows or no columns: nothing to clean")
        return df.copy(), _build_log(cfg, run, started, t0, df, df, state, rows_in, cols_in, missing_before)

    # 1. null markers
    def markers(data):
        out = apply_null_markers(data, cfg["null_markers"])
        entries = []
        for col in out.columns:
            n_new = int(out[col].isna().sum()) - int(data[col].isna().sum())
            if n_new > 0:
                entries.append({"step": "null_markers", "column": col, "action": "marker_to_null", "n_changed": n_new})
        return out, entries
    data = run.step("null_markers", markers, df)

    # 2. schema (judged on the data after markers, so 'N/A' in a number column is a gap, not text)
    def make_schema(data):
        if state["schema"] is None:
            state["schema"] = infer_schema(data, overrides=overrides, config=config)
            kinds = {}
            for info in state["schema"]["columns"].values():
                kinds[info["type"]] = kinds.get(info["type"], 0) + 1
            return data, [{"step": "schema", "column": None, "action": "schema_inferred",
                           "n_columns": len(state["schema"]["columns"]), "types": kinds}]
        return data, [{"step": "schema", "column": None, "action": "schema_provided",
                       "n_columns": len((state["schema"].get("columns") or {}))}]
    data = run.step("schema", make_schema, data)
    schema = state["schema"]

    # 3. quality before is computed together with 'after' at the end (same schema, same settings)

    # 4. normalise
    data = run.step("normalise", lambda d: normalise(d, schema, config), data, enabled=pipe["normalise"])

    # 5. duplicates
    data = run.step("deduplicate", lambda d: remove_duplicates(d, schema, config), data,
                    enabled=pipe["deduplicate"])

    # 6. impute
    method = pipe["imputation"]

    def impute(d):
        entries = []
        if method == "statistical":
            out, stat_log = impute_statistical(d, schema, config)
            return out, [e for e in stat_log if e["action"] != "marker_to_null"]
        gaps = [c for c in d.columns if d[c].isna().any()]
        evaluation = None
        if method == "auto" and gaps:
            evaluation = evaluate_imputers(d, schema, config, columns=gaps)
            state["evaluation"] = evaluation
        out, ml_log = impute_ml(d, schema, method=method, config=config, evaluation=evaluation)
        # the comparison goes in its own section of the log, not in the entries
        entries.extend(e for e in ml_log if e["action"] not in ("marker_to_null", "imputer_comparison",
                                                                 "imputer_comparison_summary"))
        # whatever ML left (a failed column, a column outside its limits) gets the statistical fill
        leftovers = [c for c in out.columns if out[c].isna().any()]
        if leftovers:
            out, stat_log = impute_statistical(out, schema, config, columns=leftovers)
            entries.extend(e for e in stat_log if e["action"] != "marker_to_null")
        return out, entries
    data = run.step("impute", impute, data, enabled=method != "none")

    # 7. transform (Person 2's scaling / encoding): optional, and only if that module exists
    def transform(d):
        try:
            import transform as person2_transform
        except ImportError:
            run.warnings.append("transform step requested but the transform module (Person 2) is not available")
            return d, [{"step": "transform", "column": None, "action": "skipped",
                        "reason": "transform module not available"}]
        return person2_transform.transform(d, schema, config)
    data = run.step("transform", transform, data, enabled=pipe["transform"])

    # 8. quality before and after
    def quality(d):
        result = score_before_after(df, d, schema, config)
        state["quality"] = result
        return d, []
    data = run.step("quality", quality, data, enabled=pipe["score_quality"])

    return data, _build_log(cfg, run, started, t0, df, data, state, rows_in, cols_in, missing_before)


def _quality_section(result):
    if not result:
        return None

    def brief(score):
        return {"overall": score["overall"], "dimensions": score["dimensions"],
                "n_rows": score["n_rows"], "n_missing_cells": score["n_missing_cells"],
                "n_duplicate_rows": score["n_duplicate_rows"], "notes": score["notes"]}
    return {"before": brief(result["before"]), "after": brief(result["after"]), "delta": result["delta"]}


def _build_log(cfg, run, started, t0, raw, cleaned, state, rows_in, cols_in, missing_before):
    entries = run.entries
    schema = state["schema"] or {}
    columns = {c: {k: info.get(k) for k in ("type", "semantic", "min", "max", "nullable")}
               for c, info in (schema.get("columns") or {}).items()}
    missing_after = int(cleaned.isna().sum().sum())
    log = {
        "log_version": LOG_VERSION,
        "created_at": started.isoformat(),
        "seconds": round(time.perf_counter() - t0, 3),
        "dataset": {"rows_in": rows_in, "columns_in": cols_in,
                    "rows_out": int(cleaned.shape[0]), "columns_out": int(cleaned.shape[1])},
        "summary": {
            "rows_removed": rows_in - int(cleaned.shape[0]),
            "duplicates_removed": _sum(entries, "n_removed", {"removed_exact_duplicates", "removed_fuzzy_duplicates"}),
            "fuzzy_duplicate_rows_flagged": _sum(entries, "n_rows_extra", {"flagged_fuzzy_duplicates"}),
            "markers_turned_into_gaps": _sum(entries, "n_changed", {"marker_to_null"}),
            "values_converted_to_missing": _sum(entries, "coerced_to_missing"),
            "values_imputed": _sum(entries, "n_changed", {"filled_missing"}),
            "missing_cells_before": missing_before,
            "missing_cells_after": missing_after,
        },
        "settings": {"pipeline": cfg["pipeline"], "null_markers": cfg["null_markers"]},
        "schema": {"schema_version": schema.get("schema_version"), "columns": columns},
        "steps": run.steps,
        "entries": entries,
        "imputer_comparison": comparison_section(state["evaluation"]) if state["evaluation"] else None,
        "quality": _quality_section(state["quality"]),
        "warnings": run.warnings,
    }
    return to_jsonable(log)


# ---------------------------------------------------------------- command line

def main(argv=None):
    parser = argparse.ArgumentParser(description="Clean a dataset: writes cleaned_data.csv and cleaning_log.json")
    parser.add_argument("input", help="a .csv, .tsv, .xlsx or .parquet file")
    parser.add_argument("--out", default="results", help="folder for the two output files (default: results)")
    parser.add_argument("--config", help="a .yaml or .json file with only the settings to change "
                                         "(see configs/rma.yaml and ds_config.yaml)")
    args = parser.parse_args(argv)
    path = Path(args.input)
    df = read_dataframe(path.name, path.read_bytes())
    overrides = None
    if args.config:
        import yaml
        overrides = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))   # JSON is valid YAML too
    cleaned, log = clean(df, config=overrides)
    csv_path, log_path = write_outputs(cleaned, log, args.out)
    s = log["summary"]
    print(f"rows {log['dataset']['rows_in']} -> {log['dataset']['rows_out']}, "
          f"gaps {s['missing_cells_before']} -> {s['missing_cells_after']}, "
          f"duplicates removed {s['duplicates_removed']}")
    if log["quality"]:
        q = log["quality"]["delta"]
        print(f"quality {q['overall_before']} -> {q['overall_after']}")
    for warning in log["warnings"]:
        print("warning:", warning)
    print(f"wrote {csv_path} and {log_path}")


if __name__ == "__main__":
    main()

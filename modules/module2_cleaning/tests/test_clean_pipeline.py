"""Integration tests: the whole pipeline (Persons 1, 2, 3 and 4 together)."""
import json
from pathlib import Path

import jsonschema
import numpy as np
import pandas as pd
import pytest
import modules.module2_cleaning.src.clean as cl

REPO = Path(__file__).resolve().parents[3]
LOG_SCHEMA = json.loads((REPO / "schemas" / "cleaning_log.schema.json").read_text())
RMA_SAMPLE = REPO / "sample_data" / "sample_rma_cause_of_loss.csv"
RMA_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "rma.yaml"


def check_log(log):
    jsonschema.validate(json.loads(json.dumps(log)), LOG_SCHEMA)       # also proves it is JSON-safe


def entries(log, step=None, action=None, column=None):
    return [e for e in log["entries"]
            if (step is None or e["step"] == step) and (action is None or e["action"] == action)
            and (column is None or e["column"] == column)]


@pytest.fixture
def messy():
    """Related columns with every kind of dirt: markers, text numbers, spacing, case, gaps, duplicates."""
    rng = np.random.default_rng(1)
    n = 600
    size = rng.uniform(1, 100, n)
    grp = rng.choice(["Corn", "Wheat", "Barley"], n)
    df = pd.DataFrame({
        "acres": size.round(2).astype(str),
        "payment": (size * 50 + rng.normal(0, 5, n)).round(2),
        "crop": grp,
        "region": rng.choice(["North", "South"], n),
        "note": rng.choice(["ok", "late", "early"], n)})
    df.loc[rng.choice(n, 40, replace=False), "payment"] = np.nan
    df.loc[rng.choice(n, 25, replace=False), "acres"] = "N/A"
    df.loc[rng.choice(n, 30, replace=False), "crop"] = np.nan
    df.loc[5, "crop"] = " corn  "                                      # a stray spelling
    df = pd.concat([df, df.iloc[[10, 11, 12]]], ignore_index=True)     # three exact duplicate rows
    return df


def test_the_whole_pipeline_cleans_a_messy_dataset(messy):
    snapshot = messy.copy()
    out, log = cl.clean(messy)
    pd.testing.assert_frame_equal(messy, snapshot)                       # the input is never changed
    check_log(log)
    assert out.isna().sum().sum() == 0
    removed = log["summary"]["duplicates_removed"]
    assert len(out) == len(messy) - removed
    assert not {600, 601, 602} & set(out.index)                          # the three injected copies are gone
    assert removed >= 3     # a row whose numbers are all missing can match another such row: two gaps count as equal
    assert pd.api.types.is_numeric_dtype(out["acres"])                  # text numbers became numbers
    assert not out["crop"].str.contains(r"^\s|\s$").any()
    assert log["summary"]["missing_cells_after"] == 0 and log["summary"]["missing_cells_before"] > 0
    assert log["summary"]["values_imputed"] > 0


def test_each_step_is_recorded_in_order(messy):
    _, log = cl.clean(messy)
    names = [s["name"] for s in log["steps"]]
    assert names == ["null_markers", "schema", "normalise", "deduplicate", "impute", "transform", "quality"]
    assert {s["name"]: s["status"] for s in log["steps"]}["transform"] == "skipped"
    assert all(s["status"] != "error" for s in log["steps"])


def test_every_persons_part_leaves_its_mark_in_the_log(messy):
    _, log = cl.clean(messy)
    steps = {e["step"] for e in log["entries"]}
    assert {"null_markers", "schema", "normalise", "deduplicate"} <= steps
    assert steps & {"impute_ml", "impute_statistical"}
    assert entries(log, "null_markers", "marker_to_null", "acres")[0]["n_changed"] == 25


def test_ml_beats_the_baseline_on_related_columns_and_the_comparison_is_in_the_log(messy):
    out, log = cl.clean(messy)
    comparison = log["imputer_comparison"]
    assert comparison["summary"]["evaluated"] >= 2
    assert comparison["columns"]["payment"]["winner"] != "statistical"
    assert comparison["columns"]["payment"]["improvement_vs_baseline"] > 0.3
    assert entries(log, "impute_ml", "filled_missing", "payment")[0]["method"] in ("knn", "regression", "iterative")


def test_quality_goes_up(messy):
    _, log = cl.clean(messy)
    q = log["quality"]
    assert q["after"]["overall"] > q["before"]["overall"]
    assert q["delta"]["overall_delta"] > 0


@pytest.mark.parametrize("method", ["statistical", "knn", "regression", "iterative", "none"])
def test_every_imputation_choice_works(messy, method):
    out, log = cl.clean(messy, config={"pipeline": {"imputation": method}})
    check_log(log)
    if method == "none":
        assert log["summary"]["values_imputed"] == 0 and out["payment"].isna().any()
    else:
        assert out.isna().sum().sum() == 0
    assert (log["imputer_comparison"] is None) == (method != "auto")


def test_steps_can_be_switched_off(messy):
    out, log = cl.clean(messy, config={"pipeline": {"deduplicate": False, "normalise": False,
                                                    "score_quality": False, "imputation": "none"}})
    assert len(out) == len(messy) and log["quality"] is None
    statuses = {s["name"]: s["status"] for s in log["steps"]}
    assert statuses["deduplicate"] == statuses["normalise"] == statuses["quality"] == statuses["impute"] == "skipped"
    check_log(log)


def test_a_failing_step_is_logged_and_the_rest_still_run(messy, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(cl, "remove_duplicates", boom)
    out, log = cl.clean(messy)
    check_log(log)
    statuses = {s["name"]: s["status"] for s in log["steps"]}
    assert statuses["deduplicate"] == "error" and statuses["impute"] == "ok"
    assert len(out) == len(messy)                                       # no data lost by the failed step
    assert any("deduplicate" in w for w in log["warnings"])
    assert entries(log, "deduplicate", "error")[0]["error"].startswith("RuntimeError")


def test_the_transform_step_is_skipped_with_a_warning_when_that_module_is_missing(messy):
    out, log = cl.clean(messy, config={"pipeline": {"transform": True}})
    assert entries(log, "transform", "skipped") and log["warnings"]
    check_log(log)


def test_a_transform_module_is_used_when_it_exists(messy, tmp_path, monkeypatch):
    (tmp_path / "transform.py").write_text(
        "def transform(df, schema=None, config=None):\n"
        "    out = df.copy()\n    out['acres_x2'] = out['acres'] * 2\n"
        "    return out, [{'step': 'transform', 'column': 'acres', 'action': 'added_column'}]\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    out, log = cl.clean(messy, config={"pipeline": {"transform": True}})
    assert "acres_x2" in out.columns and entries(log, "transform", "added_column")
    check_log(log)


def test_a_ready_made_schema_and_overrides_are_used(messy):
    out, log = cl.clean(messy, overrides={"payment": {"min": 0}})
    assert log["schema"]["columns"]["payment"]["min"] == 0
    assert entries(log, "schema", "schema_inferred")


def test_an_empty_dataframe_comes_back_with_a_warning():
    out, log = cl.clean(pd.DataFrame())
    assert out.empty and log["warnings"]
    check_log(log)


def test_only_a_dataframe_is_accepted():
    with pytest.raises(TypeError):
        cl.clean([1, 2, 3])


def test_bad_settings_are_rejected_before_any_work():
    with pytest.raises(ValueError):
        cl.clean(pd.DataFrame({"a": [1]}), config={"pipeline": {"imputation": "forest"}})


def test_the_log_holds_no_cell_values_of_personal_columns():
    rng = np.random.default_rng(3)
    names = ["Alice Walker", "Brian Cox", "Carla Diaz", "Dev Patel"]
    df = pd.DataFrame({"customer name": rng.choice(names, 200), "email": [f"u{i}@mail.com" for i in range(200)],
                       "spend": rng.normal(100, 10, 200)})
    df.loc[[3, 9], "customer name"] = None
    df.loc[[4], "email"] = None
    _, log = cl.clean(df)
    text = json.dumps(log)
    assert not any(name in text for name in names) and "@mail.com" not in text


def test_real_rma_sample_runs_end_to_end():
    df = pd.read_csv(RMA_SAMPLE)
    df.loc[df.sample(60, random_state=1).index, "Payment indemnity (US$)"] = np.nan
    df.loc[df.sample(40, random_state=2).index, "County name"] = None
    out, log = cl.clean(df)
    check_log(log)
    assert out.isna().sum().sum() == 0 and len(out) == len(df)
    assert list(out.columns) == list(df.columns)
    assert log["schema"]["columns"]["Month"]["type"] == "categorical"
    assert "Unspecified" in set(df["Month"].astype(str)) <= set(out["Month"].astype(str)) | {"Unspecified"}


def test_rma_settings_fill_unknown_counties_honestly():
    import yaml
    df = pd.read_csv(RMA_SAMPLE)
    gaps = df[df["County"] == df["County"].max()].index[:10]
    df.loc[gaps, "County name"] = None
    out, log = cl.clean(df, config=yaml.safe_load(RMA_CONFIG.read_text()))
    assert out.loc[gaps, "County name"].notna().all()
    filled = entries(log, "impute_statistical", "filled_missing", "County name")[0]
    assert filled["strategy"] == "group_mode"


def test_outputs_are_written_to_disk(messy, tmp_path):
    out, log = cl.clean(messy)
    csv_path, log_path = cl.write_outputs(out, log, tmp_path / "results")
    assert csv_path.name == "cleaned_data.csv" and log_path.name == "cleaning_log.json"
    assert len(pd.read_csv(csv_path)) == len(out)
    check_log(json.loads(log_path.read_text()))


def test_command_line_writes_both_files(messy, tmp_path, capsys):
    source = tmp_path / "in.csv"
    messy.to_csv(source, index=False)
    cl.main([str(source), "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "cleaned_data.csv").exists() and (tmp_path / "out" / "cleaning_log.json").exists()
    assert "gaps" in capsys.readouterr().out


def test_command_line_accepts_a_settings_file(messy, tmp_path):
    source, settings = tmp_path / "in.csv", tmp_path / "s.yaml"
    messy.to_csv(source, index=False)
    settings.write_text("pipeline:\n  imputation: none\n")
    cl.main([str(source), "--out", str(tmp_path / "out"), "--config", str(settings)])
    log = json.loads((tmp_path / "out" / "cleaning_log.json").read_text())
    assert log["summary"]["values_imputed"] == 0


@pytest.mark.parametrize("name", ["data.txt", "data.json", "data"])
def test_unsupported_file_types_are_rejected(name):
    with pytest.raises(ValueError):
        cl.read_dataframe(name, b"a,b\n1,2\n")


def test_a_broken_file_gives_a_clear_error():
    with pytest.raises(ValueError):
        cl.read_dataframe("data.parquet", b"not a parquet file")


def test_to_jsonable_handles_numpy_dates_and_nan():
    value = {"a": np.int64(3), "b": np.float64("nan"), "c": pd.Timestamp("2024-01-02"), "d": {1, 2}, "e": np.bool_(True)}
    assert json.loads(json.dumps(cl.to_jsonable(value))) == {"a": 3, "b": None, "c": "2024-01-02T00:00:00", "d": [1, 2], "e": True}

import numpy as np
import pandas as pd
import pytest
import impute_ml as iml
import impute_stats as ist
from ds_schema_stub import basic_schema


def entries(log, column=None, action=None):
    return [e for e in log
            if (column is None or e["column"] == column) and (action is None or e["action"] == action)]


@pytest.fixture
def related():
    """b follows a, c follows grp, lab follows a: ML should clearly beat a plain median/mode."""
    rng = np.random.default_rng(1)
    n = 1500
    a = rng.normal(size=n)
    grp = rng.choice(["x", "y", "z"], n)
    df = pd.DataFrame({"a": a,
                       "b": a * 2 + rng.normal(scale=0.3, size=n),
                       "grp": grp,
                       "c": np.select([grp == "x", grp == "y"], [10.0, 20.0], 30.0) + rng.normal(size=n),
                       "lab": np.where(a > 0, "hi", "lo")})
    return df


def with_gaps(df, columns, count=150, seed=2):
    rng = np.random.default_rng(seed)
    out = df.copy()
    for col in columns:
        out.loc[rng.choice(len(out), count, replace=False), col] = np.nan
    return out


# ------------------------------------------------------------- filling

@pytest.mark.parametrize("method", ["knn", "regression", "iterative"])
def test_every_method_fills_numbers_and_categories_accurately(related, method):
    holes = with_gaps(related, ["b", "lab"])
    out, log = iml.impute_ml(holes, method=method)
    assert out[["b", "lab"]].isna().sum().sum() == 0
    gaps = holes["b"].isna()
    assert (out.loc[gaps, "b"] - related.loc[gaps, "b"]).abs().mean() < 1.0      # median fill gives ~2.7
    gaps = holes["lab"].isna()
    assert (out.loc[gaps, "lab"] == related.loc[gaps, "lab"]).mean() > 0.9        # mode fill gives ~0.5
    entry = entries(log, "b", "filled_missing")[0]
    assert entry["method"] == method and entry["n_changed"] == 150 and entry["selected_by"] == "requested"


def test_the_input_dataframe_is_never_changed(related):
    holes = with_gaps(related, ["b"])
    snapshot = holes.copy()
    iml.impute_ml(holes, method="knn")
    pd.testing.assert_frame_equal(holes, snapshot)


def test_known_values_are_never_touched(related):
    holes = with_gaps(related, ["b", "c", "lab"])
    out, _ = iml.impute_ml(holes, method="iterative")
    known = holes.notna()
    for col in ["b", "c", "lab"]:
        pd.testing.assert_series_equal(out.loc[known[col], col], holes.loc[known[col], col])


def test_the_log_never_contains_filled_values(related):
    holes = with_gaps(related, ["b", "lab"])
    _, log = iml.impute_ml(holes, method="regression")
    for e in entries(log, action="filled_missing"):
        assert not {"fill_value", "fallback_value"} & set(e)


def test_predictions_stay_inside_the_known_range_and_whole_numbers_stay_whole():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 10, 400)
    df = pd.DataFrame({"x": x, "count": np.round(x * 3).astype(int)})
    df["count"] = df["count"].astype("float64")
    df.loc[rng.choice(400, 40, replace=False), "count"] = np.nan
    schema = basic_schema(df.fillna(0).astype({"count": "int64"}))     # type: integer
    out, _ = iml.impute_ml(df, schema=schema, method="regression")
    assert out["count"].between(df["count"].min(), df["count"].max()).all()
    assert (out["count"] == out["count"].round()).all()


def test_skewed_money_columns_are_modelled_on_a_log_scale_and_never_go_negative():
    rng = np.random.default_rng(4)
    size = rng.lognormal(3, 1.5, 600)
    df = pd.DataFrame({"size": size, "money": size * 50 * rng.lognormal(0, 0.1, 600)})
    df.loc[rng.choice(600, 60, replace=False), "money"] = np.nan
    out, log = iml.impute_ml(df, method="regression")
    assert (out["money"] >= 0).all()
    assert entries(log, "money", "filled_missing")[0]["log_scale"] is True


def test_null_markers_are_treated_as_missing_and_logged(related):
    holes = with_gaps(related, ["b"], count=100)
    holes["lab"] = holes["lab"].astype(object)
    holes.loc[[0, 1, 2], "lab"] = "N/A"
    out, log = iml.impute_ml(holes, method="knn")
    assert not out["lab"].isin(["N/A"]).any()
    assert entries(log, "lab", "marker_to_null")[0]["n_changed"] == 3


# ------------------------------------------------------------- what it must leave alone

def test_identifiers_dates_and_free_text_are_not_filled_or_used(related):
    df = related.copy()
    df["order_id"] = np.arange(len(df)).astype(float)
    df.loc[[5, 6], "order_id"] = np.nan
    df["opened"] = pd.to_datetime("2024-01-01") + pd.to_timedelta(np.arange(len(df)), unit="D")
    df.loc[[7], "opened"] = pd.NaT
    df = with_gaps(df, ["b"], count=50)
    out, log = iml.impute_ml(df, method="knn")
    assert out["order_id"].isna().sum() == 2 and out["opened"].isna().sum() == 1
    assert entries(log, "order_id", "skipped") and entries(log, "opened", "skipped")
    assert "order_id" not in entries(log, "b", "filled_missing")[0]["features"]


def test_a_category_with_too_many_values_is_skipped_with_a_reason():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"n": rng.normal(size=300), "name": rng.choice([f"v{i}" for i in range(80)], 300)})
    df.loc[:9, "name"] = np.nan
    out, log = iml.impute_ml(df, method="knn")
    assert out["name"].isna().sum() == 10
    assert "max_target_levels" in entries(log, "name", "skipped")[0]["reason"]


def test_a_column_with_too_few_known_values_is_skipped():
    df = pd.DataFrame({"a": np.arange(40.0), "b": [np.nan] * 30 + list(np.arange(10.0))})
    out, log = iml.impute_ml(df, method="regression")
    assert entries(log, "b", "skipped") and out["b"].isna().sum() == 30


def test_a_broken_column_does_not_stop_the_others(related, monkeypatch):
    holes = with_gaps(related, ["b", "lab"])
    real = iml._predict_column

    def flaky(prep, col, *args, **kwargs):
        if col == "b":
            raise RuntimeError("boom")
        return real(prep, col, *args, **kwargs)
    monkeypatch.setattr(iml, "_predict_column", flaky)
    out, log = iml.impute_ml(holes, method="knn")
    assert entries(log, "b", "error")[0]["error"].startswith("RuntimeError")
    assert out["lab"].isna().sum() == 0


def test_an_unknown_method_is_rejected(related):
    with pytest.raises(ValueError):
        iml.impute_ml(related, method="forest")


# ------------------------------------------------------------- evaluation and choosing

def test_ml_beats_the_baseline_when_columns_are_related(related):
    ev = iml.evaluate_imputers(related)
    for col in ["a", "b", "c", "lab", "grp"]:
        assert ev[col]["beats_baseline"], col
        assert ev[col]["improvement_vs_baseline"] > 0.3
    assert set(ev["b"]["scores"]) == {"statistical", "knn", "regression", "iterative"}


def test_the_baseline_wins_when_nothing_predicts_the_column():
    rng = np.random.default_rng(6)
    df = pd.DataFrame({"noise": rng.normal(size=800), "other": rng.normal(size=800)})
    ev = iml.evaluate_imputers(df, config={"ml_imputation": {"tie_tolerance": 0.05}})
    assert ev["noise"]["winner"] == "statistical" and ev["noise"]["beats_baseline"] is False


def test_evaluation_hides_values_but_never_changes_the_data(related):
    snapshot = related.copy()
    iml.evaluate_imputers(related)
    pd.testing.assert_frame_equal(related, snapshot)


def test_evaluation_is_repeatable(related):
    assert iml.evaluate_imputers(related, columns=["b"]) == iml.evaluate_imputers(related, columns=["b"])


def test_methods_can_be_limited(related):
    ev = iml.evaluate_imputers(related, columns=["b"], methods=["knn"])
    assert set(ev["b"]["scores"]) == {"statistical", "knn"}
    with pytest.raises(ValueError):
        iml.evaluate_imputers(related, methods=["forest"])


def test_skipped_columns_say_why():
    df = pd.DataFrame({"user_id": np.arange(200.0), "x": np.arange(200.0), "few": [1.0] * 5 + [np.nan] * 195})
    ev = iml.evaluate_imputers(df)
    assert ev["user_id"]["kind"] == "skipped" and "not imputed" in ev["user_id"]["reason"]
    assert ev["few"]["kind"] == "skipped" and "fewer than" in ev["few"]["reason"]


def test_near_ties_go_to_the_simpler_method():
    ml = {"selection_metric": "mae", "tie_tolerance": 0.05}
    scores = {"statistical": {"mae": 1.00, "rmse": 1.2}, "regression": {"mae": 0.80, "rmse": 1.0},
              "knn": {"mae": 0.79, "rmse": 0.9}, "iterative": {"mae": 0.95, "rmse": 1.1}}
    assert iml._choose("numeric", scores, ml) == "regression"          # knn is within 5%, regression is simpler
    assert iml._choose("numeric", scores, dict(ml, tie_tolerance=0.0)) == "knn"


def test_a_failed_method_cannot_win():
    scores = {"statistical": {"mae": 1.0, "rmse": 1.0}, "knn": {"error": "boom"},
              "regression": {"skipped": "x"}, "iterative": {"mae": 2.0, "rmse": 2.0}}
    assert iml._choose("numeric", scores, {"selection_metric": "mae", "tie_tolerance": 0.01}) == "statistical"


# ------------------------------------------------------------- auto mode and the log section

def test_auto_uses_each_columns_winner_and_logs_the_comparison(related):
    holes = with_gaps(related, ["b", "lab"])
    out, log = iml.impute_ml(holes, method="auto")
    assert out.isna().sum().sum() == 0
    for col in ["b", "lab"]:
        comparison = entries(log, col, "imputer_comparison")[0]
        assert comparison["status"] == "evaluated" and comparison["winner"] in iml.SIMPLEST_FIRST
        assert entries(log, col, "filled_missing")[0]["selected_by"] == "evaluation"
    summary = entries(log, None, "imputer_comparison_summary")[0]
    assert summary["evaluated"] >= 2 and set(summary["ml_beats_baseline"]) >= {"b", "lab"}


def test_auto_falls_back_to_the_statistical_fill_where_ml_cannot_work():
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"n": rng.normal(size=300), "name": rng.choice([f"v{i}" for i in range(80)], 300)})
    df.loc[:9, "name"] = np.nan
    out, log = iml.impute_ml(df, method="auto")
    assert out["name"].isna().sum() == 0                                # filled with the statistical mode
    assert entries(log, "name", "method_selected")[0]["method"] == "statistical"
    assert entries(log, "name", "filled_missing")[0]["step"] == "impute_statistical"


def test_auto_fallback_can_be_switched_off():
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"n": rng.normal(size=300), "name": rng.choice([f"v{i}" for i in range(80)], 300)})
    df.loc[:9, "name"] = np.nan
    out, log = iml.impute_ml(df, method="auto", config={"ml_imputation": {"auto_fallback_to_statistical": False}})
    assert out["name"].isna().sum() == 10 and entries(log, "name", "skipped")


def test_a_ready_made_evaluation_is_reused(related, monkeypatch):
    holes = with_gaps(related, ["b"])
    ev = iml.evaluate_imputers(holes, columns=["b"])
    monkeypatch.setattr(iml, "evaluate_imputers", lambda *a, **k: pytest.fail("evaluated again"))
    out, log = iml.impute_ml(holes, method="auto", evaluation=ev)
    assert out["b"].isna().sum() == 0


def test_comparison_section_is_plain_json_data(related):
    import json
    section = iml.comparison_section(iml.evaluate_imputers(related))
    json.dumps(section)                                                  # no numpy types left
    assert section["summary"]["evaluated"] == 5
    table = iml.comparison_table(iml.evaluate_imputers(related, columns=["b", "lab"]))
    assert list(table["column"]) == ["b", "lab"] and "winner" in table


def test_ml_settings_come_from_the_config(related):
    holes = with_gaps(related, ["b"])
    _, log = iml.impute_ml(holes, method="knn", config={"ml_imputation": {"n_neighbors": 3, "max_train_rows": 200}})
    assert entries(log, "b", "filled_missing")[0]["train_rows"] == 200


def test_ml_output_is_compatible_with_the_statistical_step(related):
    """Chained: ML first, then statistical has nothing left to do (the orchestrator can use either order)."""
    holes = with_gaps(related, ["b"])
    ml_out, _ = iml.impute_ml(holes, method="knn")
    final, log = ist.impute_statistical(ml_out)
    assert final.isna().sum().sum() == 0 and not entries(log, action="filled_missing")

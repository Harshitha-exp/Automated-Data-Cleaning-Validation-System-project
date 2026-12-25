import json
import numpy as np
import pandas as pd
import pytest
import impute_stats as ist
import transform as tf
from ds_schema_stub import basic_schema

def entries(log, column=None, action=None):
    return [e for e in log
            if (column is None or e["column"] == column) and (action is None or e["action"] == action)]

def settings(**changes):
    return {"transform": changes}

# scaling
def test_standard_scaling_gives_mean_0_and_std_1_and_keeps_the_original():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out, log = tf.transform(df)
    assert out["x"].tolist() == df["x"].tolist()
    z = out["x__scaled"]
    assert z.mean() == pytest.approx(0.0, abs=1e-9)
    assert z.std(ddof=0) == pytest.approx(1.0)
    entry = entries(log, "x", "scaled")[0]
    assert entry["output_columns"] == ["x__scaled"] and entry["params"]["mean"] == 3.0

def test_minmax_scaling_runs_from_0_to_1():
    df = pd.DataFrame({"x": [10.0, 20.0, 30.0, 50.0]})
    out, _ = tf.transform(df, config=settings(scaling="minmax"))
    assert out["x__scaled"].tolist() == [0.0, 0.25, 0.5, 1.0]

def test_robust_scaling_centres_on_the_median():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0]})
    out, log = tf.transform(df, config=settings(scaling="robust"))
    assert out["x__scaled"].iloc[0] == -1.0 and out["x__scaled"].iloc[2] == 0.0
    assert entries(log, "x")[0]["params"] == {"median": 3.0, "iqr": 2.0}

def test_a_different_method_can_be_chosen_per_column():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})
    _, log = tf.transform(df, config=settings(scaling_per_column={"b": "minmax"}))
    assert entries(log, "a")[0]["method"] == "standard" and entries(log, "b")[0]["method"] == "minmax"

def test_replace_mode_overwrites_instead_of_adding():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out, _ = tf.transform(df, config=settings(mode="replace"))
    assert list(out.columns) == ["x"]
    assert out["x"].mean() == pytest.approx(0.0, abs=1e-9)

def test_a_constant_column_is_skipped_not_divided_by_zero():
    df = pd.DataFrame({"x": [5.0] * 5})
    out, log = tf.transform(df)
    assert "x__scaled" not in out.columns
    assert "standard deviation is 0" in entries(log, "x", "skipped")[0]["reason"]

def test_missing_values_stay_missing():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan]})
    out, _ = tf.transform(df)
    assert out["x__scaled"].isna().tolist() == [False, False, False, True]

def test_scaling_can_be_switched_off():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    out, log = tf.transform(df, config=settings(scaling="none"))
    assert list(out.columns) == ["x"] and log == []

# normalisation (log1p)
def test_very_skewed_columns_get_log1p_before_scaling():
    df = pd.DataFrame({"x": [1.0] * 47 + [2.0, 3.0, 1000.0]})
    out, log = tf.transform(df)
    entry = entries(log, "x")[0]
    assert entry["action"] == "log1p_standard" and entry["steps"] == ["log1p", "standard"]
    assert entry["params"]["skew_before"] > 5 and entry["params"]["skew_after"] < entry["params"]["skew_before"]
    assert out["x__scaled"].std(ddof=0) == pytest.approx(1.0)

def test_log1p_is_not_used_when_there_are_negative_values():
    df = pd.DataFrame({"x": [-1.0] * 47 + [2.0, 3.0, 1000.0]})
    _, log = tf.transform(df)
    assert entries(log, "x")[0]["action"] == "scaled"

def test_log1p_can_be_switched_off():
    df = pd.DataFrame({"x": [1.0] * 47 + [2.0, 3.0, 1000.0]})
    _, log = tf.transform(df, config=settings(log_skewed=False))
    assert entries(log, "x")[0]["action"] == "scaled"

def test_log1p_alone_when_scaling_is_none():
    df = pd.DataFrame({"x": [1.0] * 47 + [2.0, 3.0, 1000.0]})
    out, log = tf.transform(df, config=settings(scaling="none"))
    assert "x__log1p" in out.columns and entries(log, "x")[0]["action"] == "log1p"
    assert out["x__log1p"].iloc[0] == pytest.approx(np.log1p(1.0))

# encoding
def test_few_categories_are_one_hot_encoded():
    df = pd.DataFrame({"crop": ["Corn", "Wheat", "Oats", "Corn"]})
    out, log = tf.transform(df)
    assert {"crop__Corn", "crop__Oats", "crop__Wheat"} <= set(out.columns)
    assert out[["crop__Corn", "crop__Oats", "crop__Wheat"]].sum(axis=1).tolist() == [1, 1, 1, 1]
    assert out["crop"].tolist() == df["crop"].tolist()
    entry = entries(log, "crop", "one_hot_encoded")[0]
    assert entry["categories"] == ["Corn", "Oats", "Wheat"]

def test_a_missing_category_gives_all_zeros():
    df = pd.DataFrame({"crop": ["Corn", None, "Wheat"]})
    out, _ = tf.transform(df)
    assert out.loc[1, ["crop__Corn", "crop__Wheat"]].tolist() == [0, 0]

def test_many_categories_use_frequency_encoding():
    df = pd.DataFrame({"crop": ["a", "a", "b", "c"]})
    out, log = tf.transform(df, config=settings(max_onehot_categories=2))
    assert out["crop__freq"].tolist() == [0.5, 0.5, 0.25, 0.25]
    assert entries(log, "crop")[0]["action"] == "frequency_encoded"

def test_ordinal_encoding_follows_alphabetical_order_and_is_logged():
    df = pd.DataFrame({"crop": ["b", "a", "c", "a"]})
    out, log = tf.transform(df, config=settings(encoding_per_column={"crop": "ordinal"}))
    assert out["crop__ordinal"].tolist() == [1, 0, 2, 0]
    assert entries(log, "crop")[0]["categories"] == ["a", "b", "c"]

def test_replace_mode_drops_the_original_category_column_after_one_hot():
    df = pd.DataFrame({"crop": ["Corn", "Wheat"]})
    out, _ = tf.transform(df, config=settings(mode="replace"))
    assert "crop" not in out.columns and "crop__Corn" in out.columns

def test_encoding_can_be_switched_off():
    df = pd.DataFrame({"crop": ["Corn", "Wheat"]})
    out, log = tf.transform(df, config=settings(encoding="none"))
    assert list(out.columns) == ["crop"] and log == []

def test_many_categories_are_counted_not_listed_in_the_log():
    df = pd.DataFrame({"c": [f"v{i}" for i in range(30)] * 2})
    _, log = tf.transform(df, config=settings(encoding="ordinal"))
    entry = entries(log, "c")[0]
    assert entry["n_categories"] == 30 and "categories" not in entry

def test_true_false_columns_become_0_and_1():
    df = pd.DataFrame({"flag": [True, False, True]})
    out, _ = tf.transform(df)
    assert out["flag__int"].tolist() == [1, 0, 1]
    schema = {"columns": {"flag": {"type": "boolean"}}}
    out2, _ = tf.transform(pd.DataFrame({"flag": ["yes", "no", None]}), schema)
    assert out2["flag__int"].tolist()[:2] == [1, 0] and pd.isna(out2["flag__int"].iloc[2])

# feature extraction
def test_date_parts_come_from_real_dates():
    df = pd.DataFrame({"when": pd.to_datetime(["2024-03-15", "2024-12-31"])})
    out, log = tf.transform(df)
    assert out["when__year"].tolist() == [2024, 2024]
    assert out["when__month"].tolist() == [3, 12]
    assert out["when__day"].tolist() == [15, 31]
    # Friday, Tuesday
    assert out["when__dayofweek"].tolist() == [4, 1]        
    assert entries(log, "when")[0]["action"] == "datetime_features"

def test_date_parts_come_from_text_dates_when_the_schema_says_date():
    df = pd.DataFrame({"when": ["2024-01-05", "2024-02-10", None]})
    schema = {"columns": {"when": {"type": "datetime"}}}
    out, _ = tf.transform(df, schema, settings(datetime_parts=["month"]))
    assert out["when__month"].tolist()[:2] == [1, 2] and pd.isna(out["when__month"].iloc[2])

def test_text_that_is_not_dates_is_skipped():
    df = pd.DataFrame({"when": ["soon", "later", "never"]})
    schema = {"columns": {"when": {"type": "datetime"}}}
    out, log = tf.transform(df, schema)
    assert list(out.columns) == ["when"]
    assert "parse as dates" in entries(log, "when", "skipped")[0]["reason"]

def test_date_features_can_be_switched_off():
    df = pd.DataFrame({"when": pd.to_datetime(["2024-03-15"])})
    out, log = tf.transform(df, config=settings(datetime_parts=[]))
    assert list(out.columns) == ["when"] and log == []

def test_text_length_is_optional():
    df = pd.DataFrame({"note": ["abc", "de", None]})
    schema = {"columns": {"note": {"type": "text"}}}
    assert list(tf.transform(df, schema)[0].columns) == ["note"]
    out, _ = tf.transform(df, schema, settings(text_length=True))
    assert out["note__len"].tolist()[:2] == [3, 2] and pd.isna(out["note__len"].iloc[2])

# skips and safety
def test_id_and_personal_columns_are_not_transformed():
    df = pd.DataFrame({"farmer_id": [1.0, 2.0, 3.0], "email": ["a@b.com", "c@d.com", "e@f.com"]})
    schema = basic_schema(df, overrides={"email": {"semantic": "email"}})
    out, log = tf.transform(df, schema)
    assert list(out.columns) == ["farmer_id", "email"]
    assert len(entries(log, "farmer_id", "skipped")) == 1 and len(entries(log, "email", "skipped")) == 1

def test_skip_columns_setting_is_respected():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})
    out, _ = tf.transform(df, config=settings(skip_columns=["b"]))
    assert "a__scaled" in out.columns and "b__scaled" not in out.columns

def test_the_input_dataframe_is_never_changed():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "crop": ["a", "b", "a"]})
    snapshot = df.copy()
    tf.transform(df)
    tf.transform(df, config=settings(mode="replace"))
    pd.testing.assert_frame_equal(df, snapshot)

def test_only_the_requested_columns_are_touched():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})
    out, _ = tf.transform(df, columns=["a"])
    assert "a__scaled" in out.columns and "b__scaled" not in out.columns

def test_an_existing_output_name_is_not_overwritten():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "x__scaled": [9.0, 9.0, 9.0]})
    out, log = tf.transform(df, columns=["x"])
    assert out["x__scaled"].tolist() == [9.0, 9.0, 9.0]
    assert "already exists" in entries(log, "x", "skipped")[0]["reason"]

def test_one_failing_column_does_not_stop_the_others():
    df = pd.DataFrame({"bad": [{"a": 1}, {"b": 2}, {"c": 3}], "x": [1.0, 2.0, 3.0]})
    schema = {"columns": {"bad": {"type": "categorical"}, "x": {"type": "float"}}}
    out, log = tf.transform(df, schema)
    assert entries(log, "bad", "error") and "x__scaled" in out.columns

def test_the_log_can_be_written_as_json():
    df = pd.DataFrame({"x": [1.0] * 47 + [2.0, 3.0, 1000.0] , "c": ["a", "b"] * 25,
                       "when": pd.to_datetime(["2024-01-01"] * 50)})
    _, log = tf.transform(df)
    json.dumps(log)

# settings
def test_the_pipeline_can_pass_the_whole_config_or_just_the_section():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    whole = {"imputation": {"numeric_strategy": "median"}, "transform": {"scaling": "minmax"}}
    section = {"scaling": "minmax"}
    assert "x__scaled" in tf.transform(df, config=whole)[0].columns
    assert tf.transform(df, config=whole)[0]["x__scaled"].max() == 1.0
    assert tf.transform(df, config=section)[0]["x__scaled"].max() == 1.0

def test_a_pipeline_switch_is_not_mistaken_for_settings():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    out, _ = tf.transform(df, config={"transform": True, "pipeline": {"transform": True}})
    assert "x__scaled" in out.columns

@pytest.mark.parametrize("bad", [
    # misspelt setting
    {"scalng": "minmax"},                       
    {"scaling": "magic"},
    {"encoding": "magic"},
    {"mode": "overwrite"},
    {"datetime_parts": ["fortnight"]},
    {"skew_threshold": -1},
    {"log_skewed": "yes"},
    {"scaling_per_column": {"x": "magic"}},
    # a bare no in YAML becomes False
    {"skip_columns": ["a", False]},             
])
def test_bad_settings_give_a_clear_error(bad):
    with pytest.raises(ValueError):
        tf.get_transform_settings({"transform": bad})

def test_yaml_booleans_in_word_lists_say_to_use_quotes():
    import yaml
    config = yaml.safe_load("transform:\n  skip_columns: [a, no]\n")
    with pytest.raises(ValueError, match="quotes"):
        tf.get_transform_settings(config)

# with the other steps
def test_transform_after_imputation_has_no_gaps():
    raw = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
                        "crop": ["Corn", "Wheat", None, "Corn", "Corn", "Wheat"]})
    filled, _ = ist.impute_statistical(raw)
    out, _ = tf.transform(filled)
    assert out["x__scaled"].notna().all()
    assert out[["crop__Corn", "crop__Wheat"]].sum(axis=1).tolist() == [1] * 6

def test_an_rma_shaped_table():
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame({
        "State": rng.integers(1, 5, n),
        "County": rng.integers(1, 50, n),
        "Year": rng.integers(1989, 2026, n),
        "Commodity": rng.choice(["Corn", "Soybeans", "Wheat"], n),
        "Payment indemnity (US$)": rng.lognormal(10, 3, n),
    })
    schema = basic_schema(df, overrides={"State": {"semantic": "id"}, "County": {"semantic": "id"}})
    out, log = tf.transform(df, schema)
    assert entries(log, "State", "skipped") and entries(log, "County", "skipped")
    assert "Year__scaled" in out.columns and "Commodity__Corn" in out.columns
    money = entries(log, "Payment indemnity (US$)")[0]
    assert money["steps"][0] == "log1p" or money["action"] == "scaled"
    assert out["Payment indemnity (US$)"].tolist() == df["Payment indemnity (US$)"].tolist()
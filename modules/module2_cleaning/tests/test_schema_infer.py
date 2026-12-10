import numpy as np
import pandas as pd
import pytest
import modules.module2_cleaning.src.schema_infer as si


def types(df, **kw):
    return {c: i["type"] for c, i in si.infer_schema(df, **kw)["columns"].items()}


def test_basic_types_are_recognised():
    df = pd.DataFrame({
        "whole": [1, 2, 3, 4] * 25, "decimal": [1.5, 2.5, 3.5, 4.25] * 25,
        "flag": [True, False] * 50, "when": pd.date_range("2024-01-01", periods=100),
        "crop": ["Corn", "Wheat", "Barley", "Oats"] * 25})
    assert types(df) == {"whole": "integer", "decimal": "float", "flag": "boolean",
                         "when": "datetime", "crop": "categorical"}


def test_numbers_and_dates_stored_as_text_are_recognised():
    df = pd.DataFrame({"amount": ["1,200.50", "300", "£45", "7.25"] * 25,
                       "count": ["1", "2", "3", "4"] * 25,
                       "when": ["2024-03-15", "15/03/2024", "Mar 15, 2024", "2024-03-16"] * 25,
                       "ok": ["yes", "no", "Yes", "no"] * 25})
    assert types(df) == {"amount": "float", "count": "integer", "when": "datetime", "ok": "boolean"}


def test_whole_numbers_stored_as_float_because_of_gaps_are_integers():
    df = pd.DataFrame({"year": [2020.0, 2021.0, np.nan, 2022.0] * 25})
    assert types(df)["year"] == "integer"


def test_a_number_column_with_a_few_words_is_a_category_so_the_words_are_kept():
    """Month in the RMA data holds 1-12 and 'Unspecified'; the word must not become a gap."""
    month = (["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"] * 8) + ["Unspecified"] * 3
    assert types(pd.DataFrame({"Month": month}))["Month"] == "categorical"


def test_a_column_that_is_nearly_all_numbers_with_many_distinct_values_is_numeric():
    values = [str(i) for i in range(500)] + ["n/a"] * 5
    assert types(pd.DataFrame({"v": values}))["v"] == "integer"


def test_free_text_with_many_distinct_values_is_text():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"note": [f"comment number {i} {rng.integers(1e9)}" for i in range(300)]})
    assert types(df)["note"] == "text"


@pytest.mark.parametrize("name,semantic", [
    ("customer_id", "id"), ("Email", "email"), ("phone_number", "phone"), ("DOB", "date_of_birth"),
    ("home address", "address"), ("zip", "zip"), ("FirstName", "person_name"), ("ip_address", "ip_address"),
    ("Liability", None)])
def test_meaning_comes_from_the_column_name(name, semantic):
    df = pd.DataFrame({name: ["a", "b", "c"] * 20})
    assert si.infer_schema(df)["columns"][name]["semantic"] == semantic


def test_names_of_people_are_found_but_state_name_is_not_a_person():
    df = pd.DataFrame({"customer name": ["Ann", "Bob"] * 20, "State name": ["Ohio", "Utah"] * 20})
    cols = si.infer_schema(df)["columns"]
    assert cols["customer name"]["semantic"] == "person_name"
    assert cols["State name"]["semantic"] is None


def test_emails_are_found_by_their_values_even_if_the_name_says_nothing():
    df = pd.DataFrame({"contact": [f"user{i}@example.com" for i in range(30)]})
    info = si.infer_schema(df)["columns"]["contact"]
    assert info["semantic"] == "email" and info["format_regex"]


def test_a_whole_number_column_where_every_value_differs_is_an_id():
    df = pd.DataFrame({"row": np.arange(100)})
    assert si.infer_schema(df)["columns"]["row"]["semantic"] == "id"


def test_ranges_are_never_copied_from_the_data():
    df = pd.DataFrame({"temperature": np.linspace(-5, 30, 100)})
    info = si.infer_schema(df)["columns"]["temperature"]
    assert info["min"] is None and info["max"] is None
    assert info["observed"]["min"] == pytest.approx(-5)          # the observed range is reported, not enforced


def test_amounts_without_negatives_get_a_minimum_of_zero_and_years_get_a_range():
    df = pd.DataFrame({"Payment acreage": [0.0, 5.5, 10.0] * 10, "Liability": [-5.0, 5.0, 10.0] * 10,
                       "Year": [1999, 2005, 2020] * 10})
    cols = si.infer_schema(df)["columns"]
    assert cols["Payment acreage"]["min"] == 0
    assert cols["Liability"]["min"] is None                      # it has negatives, so no rule is invented
    assert (cols["Year"]["min"], cols["Year"]["max"]) == (1900, 2100)


def test_overrides_are_laid_on_top():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0] * 10})
    cols = si.infer_schema(df, overrides={"x": {"min": 0, "max": 10}, "nope": {"min": 1}})["columns"]
    assert (cols["x"]["min"], cols["x"]["max"]) == (0, 10) and "nope" not in cols


def test_nullable_reflects_gaps_and_the_input_is_never_changed():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": ["x", "y", "z"]})
    snapshot = df.copy()
    cols = si.infer_schema(df)["columns"]
    assert cols["a"]["nullable"] is True and cols["b"]["nullable"] is False
    pd.testing.assert_frame_equal(df, snapshot)


def test_inference_on_a_big_dataset_uses_a_sample_and_is_repeatable():
    df = pd.DataFrame({"a": np.arange(60_000) % 7, "b": np.random.default_rng(0).normal(size=60_000)})
    assert si.infer_schema(df) == si.infer_schema(df)


def test_settings_can_change_how_categories_are_decided():
    df = pd.DataFrame({"c": [f"v{i % 30}" for i in range(300)]})
    assert types(df)["c"] == "categorical"
    assert types(df, config={"schema_inference": {"categorical_max_unique": 5, "categorical_max_ratio": 0.01}})["c"] == "text"

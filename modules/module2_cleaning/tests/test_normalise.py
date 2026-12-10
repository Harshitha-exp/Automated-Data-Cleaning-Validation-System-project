import numpy as np
import pandas as pd
import pytest
import modules.module2_cleaning.src.normalise as nm
import schema_infer as si


def entries(log, column=None, action=None):
    return [e for e in log
            if (column is None or e["column"] == column) and (action is None or e["action"] == action)]


@pytest.fixture
def messy():
    n = 100
    return pd.DataFrame({
        "amount": ["1,200.50", " 300", "£45", "7.25"] * 25,
        "count": ["1", "2", "3", "4"] * 25,
        "when": ["2024-03-15", "15/03/2024", "Mar 15, 2024", "2024-03-16"] * 25,
        "crop": ["Corn", "corn ", "CORN", "Wheat"] * 25,
        "ok": ["yes", "no", "Yes", "no"] * 25,
        "note": ["  hello   world ", "x", "y", "z"] * 25})


def test_text_is_tidied_and_counted(messy):
    out, log = nm.normalise_strings(messy)
    assert out["note"].iloc[0] == "hello world" and out["crop"].iloc[1] == "corn"
    assert entries(log, "note", "text_tidied")[0]["n_changed"] == 25


def test_numbers_stored_as_text_become_numbers(messy):
    out, log = nm.normalise(messy)
    assert out["amount"].tolist()[:4] == [1200.5, 300.0, 45.0, 7.25]
    assert pd.api.types.is_integer_dtype(out["count"]) and out["count"].iloc[3] == 4
    assert entries(log, "amount", "converted_type")[0]["to_type"] == "float"


def test_values_that_are_not_numbers_become_gaps_and_are_counted():
    df = pd.DataFrame({"v": [str(i) for i in range(200)] + ["oops"] * 3})
    out, log = nm.normalise(df)
    assert out["v"].isna().sum() == 3
    assert entries(log, "v", "converted_type")[0]["coerced_to_missing"] == 3


def test_a_word_in_a_number_like_category_column_is_kept():
    month = (["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"] * 8) + ["Unspecified"] * 3
    out, log = nm.normalise(pd.DataFrame({"Month": month}))
    assert out["Month"].isna().sum() == 0 and (out["Month"] == "Unspecified").sum() == 3


def test_dates_stored_as_text_become_dates(messy):
    out, log = nm.normalise(messy)
    assert pd.api.types.is_datetime64_any_dtype(out["when"])
    assert out["when"].iloc[0] == pd.Timestamp("2024-03-15")


def test_dayfirst_setting_changes_how_ambiguous_dates_are_read():
    df = pd.DataFrame({"d": ["03/04/2024", "05/06/2024", "07/08/2024", "09/10/2024"] * 25})
    month_first, _ = nm.normalise(df)
    day_first, _ = nm.normalise(df, config={"normalisation": {"dayfirst": True}})
    assert month_first["d"].iloc[0] == pd.Timestamp("2024-03-04")
    assert day_first["d"].iloc[0] == pd.Timestamp("2024-04-03")


def test_true_false_words_become_booleans(messy):
    out, _ = nm.normalise(messy)
    assert out["ok"].dtype == bool and out["ok"].tolist()[:4] == [True, False, True, False]


def test_spellings_that_differ_by_case_or_spacing_are_merged_to_the_most_common():
    df = pd.DataFrame({"crop": ["Corn"] * 50 + ["corn "] * 30 + ["CORN"] * 20 + ["Wheat"] * 40})
    out, log = nm.normalise(df)
    assert set(out["crop"]) == {"Corn", "Wheat"}
    entry = entries(log, "crop", "categories_standardised")[0]
    assert entry["mode"] == "most_common" and entry["n_spellings_merged"] == 2 and entry["n_changed"] == 50


def test_a_tie_between_spellings_goes_to_the_one_seen_first(messy):
    out, _ = nm.normalise(messy)                 # Corn, corn and CORN each appear 25 times
    assert set(out["crop"]) == {"Corn", "Wheat"}


@pytest.mark.parametrize("mode,expected", [("lower", {"corn", "wheat"}), ("upper", {"CORN", "WHEAT"}),
                                           ("title", {"Corn", "Wheat"})])
def test_other_case_modes(messy, mode, expected):
    out, _ = nm.normalise(messy, config={"normalisation": {"category_case": mode}})
    assert set(out["crop"]) == expected


def test_category_case_none_leaves_categories_alone(messy):
    out, log = nm.normalise_categories(messy, config={"normalisation": {"category_case": "none"}})
    assert out["crop"].tolist() == messy["crop"].tolist() and not log


def test_examples_of_merged_spellings_are_not_logged_for_personal_columns():
    df = pd.DataFrame({"customer name": ["Ann Lee", "ann lee", "Bob Ray", "Bob Ray"] * 25})
    _, log = nm.normalise(df)
    entry = entries(log, "customer name", "categories_standardised")[0]
    assert "examples" not in entry


def test_the_input_dataframe_is_never_changed(messy):
    snapshot = messy.copy()
    nm.normalise(messy)
    pd.testing.assert_frame_equal(messy, snapshot)


def test_missing_values_stay_missing_through_every_step():
    df = pd.DataFrame({"crop": ["Corn", None, "corn", "Wheat"] * 25, "n": ["1", None, "3", "4"] * 25})
    out, _ = nm.normalise(df)
    assert out["crop"].isna().sum() == 25 and out["n"].isna().sum() == 25


def test_a_clean_dataset_gives_an_empty_log():
    df = pd.DataFrame({"a": np.arange(100), "b": ["x", "y"] * 50, "c": np.linspace(0, 1, 100)})
    out, log = nm.normalise(df)
    pd.testing.assert_frame_equal(out, df)
    assert log == []


def test_a_schema_can_be_passed_in(messy):
    schema = si.infer_schema(messy)
    out1, _ = nm.normalise(messy, schema)
    out2, _ = nm.normalise(messy)
    pd.testing.assert_frame_equal(out1, out2)

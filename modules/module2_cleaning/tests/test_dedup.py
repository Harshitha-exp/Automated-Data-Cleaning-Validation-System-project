import numpy as np
import pandas as pd
import pytest
import modules.module2_cleaning.src.dedup as dd


def entries(log, action=None):
    return [e for e in log if action is None or e["action"] == action]


@pytest.fixture
def people():
    return pd.DataFrame({
        "id": range(8),
        "name": ["Jon Smith", "John Smith", "Mary Jones", "Mary Jones", "Ann Lee", "Bob Ray", "Ann Lee", "Zed"],
        "amount": [10, 10, 20, 20, 30, 40, 30, 50]})


def test_exact_duplicates_are_removed_and_one_copy_stays():
    df = pd.DataFrame({"a": [1, 2, 2, 3], "b": ["x", "y", "y", "z"]})
    out, log = dd.remove_duplicates(df, config={"duplicates": {"fuzzy": False}})
    assert out["a"].tolist() == [1, 2, 3] and list(out.index) == [0, 1, 3]       # row labels are kept
    e = entries(log, "removed_exact_duplicates")[0]
    assert e["n_removed"] == 1 and e["example_rows"] == [2] and e["n_rows_after"] == 3


def test_keep_last_keeps_the_later_copy():
    df = pd.DataFrame({"a": [1, 2, 2], "b": ["x", "y", "y"]})
    out, _ = dd.remove_duplicates(df, config={"duplicates": {"fuzzy": False, "keep": "last"}})
    assert list(out.index) == [0, 2]


def test_a_subset_of_columns_can_define_a_duplicate(people):
    out, log = dd.remove_duplicates(people, config={"duplicates": {"fuzzy": False, "subset": ["name", "amount"]}})
    assert len(out) == 6 and entries(log, "removed_exact_duplicates")[0]["subset"] == ["name", "amount"]


def test_an_unknown_subset_column_is_logged_and_the_whole_row_is_used():
    df = pd.DataFrame({"a": [1, 1]})
    out, log = dd.remove_duplicates(df, config={"duplicates": {"fuzzy": False, "subset": ["nope"]}})
    assert len(out) == 1 and entries(log, "skipped")


def test_no_duplicates_is_logged_too():
    df = pd.DataFrame({"a": [1, 2, 3]})
    out, log = dd.remove_duplicates(df, config={"duplicates": {"fuzzy": False}})
    assert len(out) == 3 and entries(log, "no_exact_duplicates")


def test_near_duplicates_are_flagged_but_kept_by_default(people):
    out, log = dd.remove_duplicates(people)
    assert len(out) == 8
    e = entries(log, "flagged_fuzzy_duplicates")[0]
    assert [0, 1] in e["example_clusters"] and e["compared_columns"] == ["name"]


def test_near_duplicates_can_be_dropped_keeping_the_first(people):
    out, log = dd.remove_duplicates(people, config={"duplicates": {"fuzzy_action": "drop"}})
    assert 0 in out.index and 1 not in out.index
    assert entries(log, "removed_fuzzy_duplicates")[0]["n_removed"] == len(people) - len(out)


def test_rows_with_different_amounts_are_not_near_duplicates():
    df = pd.DataFrame({"name": ["Jon Smith", "John Smith"], "amount": [10, 99]})
    _, log = dd.remove_duplicates(df)
    assert entries(log, "no_fuzzy_duplicates")


def test_names_that_are_really_different_are_not_matched():
    df = pd.DataFrame({"name": ["Alexander Hamilton", "Zebedee Quinn"], "amount": [10, 10]})
    clusters, _ = dd.find_fuzzy_duplicates(df)
    assert clusters == []


def test_the_threshold_decides_how_alike_text_must_be(people):
    strict, _ = dd.find_fuzzy_duplicates(people, config={"duplicates": {"fuzzy_threshold": 1.0}})
    assert [0, 1] not in strict
    loose, _ = dd.find_fuzzy_duplicates(people, config={"duplicates": {"fuzzy_threshold": 0.8}})
    assert [0, 1] in loose


def test_the_fuzzy_check_is_skipped_on_large_datasets_and_says_so(people):
    _, log = dd.remove_duplicates(people, config={"duplicates": {"fuzzy_max_rows": 5}})
    assert "fuzzy_max_rows" in entries(log, "fuzzy_check_skipped")[0]["reason"]


def test_the_fuzzy_check_can_be_switched_off(people):
    _, log = dd.remove_duplicates(people, config={"duplicates": {"fuzzy": False}})
    assert not [e for e in log if "fuzzy" in e["action"]]


def test_the_comparison_budget_stops_the_check_and_says_so(people, monkeypatch):
    monkeypatch.setattr(dd, "MAX_COMPARISONS", 0)
    _, info = dd.find_fuzzy_duplicates(people)
    assert "stopped_early" in info


def test_the_fuzzy_columns_can_be_chosen():
    df = pd.DataFrame({"a": ["Jon Smith", "John Smith"], "b": ["Oslo", "Oslo"], "n": [1, 1]})
    clusters, _ = dd.find_fuzzy_duplicates(df)                                    # a and b both compared
    assert clusters == [[0, 1]]
    clusters, _ = dd.find_fuzzy_duplicates(df, config={"duplicates": {"fuzzy_columns": ["b"]}})
    assert clusters == []                                                         # a must now match exactly


def test_the_log_never_holds_cell_values(people):
    _, log = dd.remove_duplicates(people)
    text = str(log)
    assert "Jon Smith" not in text and "Mary Jones" not in text


def test_the_input_dataframe_is_never_changed(people):
    snapshot = people.copy()
    dd.remove_duplicates(people, config={"duplicates": {"fuzzy_action": "drop"}})
    pd.testing.assert_frame_equal(people, snapshot)


def test_missing_text_is_handled():
    df = pd.DataFrame({"name": [None, None, "Ann"], "n": [1, 1, 1]})
    out, log = dd.remove_duplicates(df)
    assert len(out) == 2 and entries(log, "removed_exact_duplicates")[0]["n_removed"] == 1

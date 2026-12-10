import io
import json
import zipfile
from pathlib import Path

import jsonschema
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import modules.module2_cleaning.src.api as api

REPO = Path(__file__).resolve().parents[3]
LOG_SCHEMA = json.loads((REPO / "schemas" / "cleaning_log.schema.json").read_text())
client = TestClient(api.app)


@pytest.fixture
def csv_bytes():
    rng = np.random.default_rng(1)
    n = 300
    size = rng.uniform(1, 100, n)
    df = pd.DataFrame({"acres": size, "payment": size * 50 + rng.normal(0, 5, n),
                       "crop": rng.choice(["Corn", "Wheat"], n)})
    df.loc[:19, "payment"] = np.nan
    df = pd.concat([df, df.iloc[[30]]], ignore_index=True)
    return df.to_csv(index=False).encode()


def post(content, name="data.csv", **params):
    return client.post("/clean", files={"file": (name, content, "text/csv")}, params=params)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_default_response_is_the_log_and_a_preview(csv_bytes):
    response = post(csv_bytes)
    assert response.status_code == 200
    body = response.json()
    jsonschema.validate(body["cleaning_log"], LOG_SCHEMA)
    assert body["cleaning_log"]["summary"]["values_imputed"] == 20
    assert body["cleaning_log"]["summary"]["duplicates_removed"] == 1
    assert body["preview"]["columns"] == ["acres", "payment", "crop"] and len(body["preview"]["rows"]) == 20


def test_preview_size_can_be_changed(csv_bytes):
    assert len(post(csv_bytes, preview_rows=3).json()["preview"]["rows"]) == 3
    assert post(csv_bytes, preview_rows=5000).status_code == 422


def test_csv_output_is_the_cleaned_file(csv_bytes):
    response = post(csv_bytes, output="csv")
    assert response.headers["content-type"].startswith("text/csv")
    cleaned = pd.read_csv(io.BytesIO(response.content))
    assert len(cleaned) == 300 and cleaned.isna().sum().sum() == 0


def test_zip_output_holds_both_files(csv_bytes):
    response = post(csv_bytes, output="zip")
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert sorted(archive.namelist()) == ["cleaned_data.csv", "cleaning_log.json"]
        jsonschema.validate(json.loads(archive.read("cleaning_log.json")), LOG_SCHEMA)


def test_the_imputation_method_can_be_chosen(csv_bytes):
    log = post(csv_bytes, imputation="statistical").json()["cleaning_log"]
    assert log["imputer_comparison"] is None
    assert [e for e in log["entries"] if e["step"] == "impute_statistical"]
    assert post(csv_bytes, imputation="forest").status_code == 422


def test_csv_with_a_tab_or_excel_extension_is_read(csv_bytes):
    tsv = pd.read_csv(io.BytesIO(csv_bytes)).to_csv(index=False, sep="\t").encode()
    assert post(tsv, name="data.tsv").status_code == 200
    buf = io.BytesIO()
    pd.read_csv(io.BytesIO(csv_bytes)).to_excel(buf, index=False)
    assert post(buf.getvalue(), name="data.xlsx").status_code == 200


def test_bad_uploads_are_rejected_with_a_clear_message():
    assert post(b"", name="data.csv").status_code == 400
    response = post(b"a,b\n1,2\n", name="data.txt")
    assert response.status_code == 400 and "Unsupported" in response.json()["detail"]
    assert post(b"a,b\n", name="data.csv").status_code == 400                  # no rows
    assert post(b"not a parquet file", name="data.parquet").status_code == 400


def test_a_too_large_upload_is_refused(csv_bytes, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 100)
    assert post(csv_bytes).status_code == 413


def test_a_missing_file_is_refused():
    assert client.post("/clean").status_code == 422

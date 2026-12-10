"""Cleaning API (Module 2, Person 4).

    POST /clean   upload a dataset, get back the cleaning log and the cleaned data
    GET  /health  liveness check

Run locally:
    uvicorn api:app --reload --app-dir src

POST /clean takes a file (.csv, .tsv, .xlsx, .parquet) and optional query settings:
    output=json (default)  the cleaning log plus a preview of the cleaned rows
    output=csv             the cleaned data as cleaned_data.csv
    output=zip             cleaned_data.csv and cleaning_log.json together
    imputation=auto|statistical|knn|regression|iterative|none   (default: the setting in ds_config.yaml)
    preview_rows=20        how many cleaned rows to include with output=json

The largest upload accepted is 100 MB (set MAX_UPLOAD_MB to change it).
"""
import io
import json
import os
import zipfile
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from modules.module2_cleaning.src.clean import clean, read_dataframe, to_jsonable

app = FastAPI(
    title="Module 2 - Data Cleaning API",
    description="Cleans an uploaded dataset and returns cleaned_data.csv and cleaning_log.json.",
    version="1.0.0",
)

MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "100")) * 1024 * 1024


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/clean")
async def clean_dataset(
    file: UploadFile = File(..., description="A .csv, .tsv, .xlsx or .parquet dataset"),
    output: str = Query("json", pattern="^(json|csv|zip)$"),
    imputation: Optional[str] = Query(None, pattern="^(auto|statistical|knn|regression|iterative|none)$"),
    preview_rows: int = Query(20, ge=0, le=1000),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        df = read_dataframe(file.filename or "upload.csv", raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if df.empty:
        raise HTTPException(status_code=400, detail="Dataset has no rows")

    config = {"pipeline": {"imputation": imputation}} if imputation else None
    cleaned, log = await run_in_threadpool(clean, df, None, config)

    if output == "csv":
        return Response(content=cleaned.to_csv(index=False), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="cleaned_data.csv"'})
    if output == "zip":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("cleaned_data.csv", cleaned.to_csv(index=False))
            archive.writestr("cleaning_log.json", json.dumps(log, indent=2))
        return Response(content=buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="cleaned.zip"'})
    head = cleaned.head(preview_rows)
    preview = {"columns": [str(c) for c in head.columns],
               "rows": to_jsonable(head.astype(object).where(head.notna(), None).values.tolist())}
    return JSONResponse(content={"cleaning_log": log, "preview": preview})

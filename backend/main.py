"""FastAPI application for the OptiLab machine-learning optimization platform."""

from pathlib import Path
from typing import Literal
import io
import uuid

import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.datasets import load_diabetes, load_breast_cancer, load_iris

from backend.services.training import train_experiment, OPTIMIZER_LABELS
from backend.database.db import initialize_database, save_experiment, list_experiments

app = FastAPI(
    title="OptiLab ML Optimization API",
    description="Train and compare machine-learning optimization algorithms.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

uploaded_datasets = {}


class ExperimentRequest(BaseModel):
    dataset_id: str
    target_column: str
    feature_columns: list[str]
    model: Literal["linear_regression", "logistic_regression", "neural_network"]
    optimizer: Literal["batch_gd", "sgd", "mini_batch_gd", "momentum", "adagrad", "rmsprop", "adam"]
    learning_rate: float = Field(default=0.01, gt=0, le=1)
    epochs: int = Field(default=100, ge=1, le=2000)
    batch_size: int = Field(default=32, ge=1, le=1024)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    hidden_units: int = Field(default=16, ge=2, le=128)
    l2: float = Field(default=0, ge=0, le=10)
    random_seed: int = Field(default=42, ge=0, le=100000)


class CompareRequest(BaseModel):
    config: ExperimentRequest
    optimizers: list[Literal["batch_gd", "sgd", "mini_batch_gd", "momentum", "adagrad", "rmsprop", "adam"]]


def builtin_frames():
    diabetes = load_diabetes(as_frame=True)
    cancer = load_breast_cancer(as_frame=True)
    iris = load_iris(as_frame=True)
    return {
        "diabetes": {
            "name": "Diabetes dataset",
            "description": "A regression dataset with numeric health measurements and a continuous disease-progression target.",
            "frame": diabetes.frame,
            "target": "target"
        },
        "breast_cancer": {
            "name": "Breast cancer dataset",
            "description": "A binary classification dataset with numeric diagnostic features.",
            "frame": cancer.frame,
            "target": "target"
        },
        "iris": {
            "name": "Iris dataset",
            "description": "Iris measurements with a binary target created for a one-versus-rest classification demonstration.",
            "frame": iris.frame.assign(target=(iris.target == 0).astype(int)),
            "target": "target"
        }
    }


def get_frame(dataset_id):
    if dataset_id in uploaded_datasets:
        return uploaded_datasets[dataset_id]["frame"], uploaded_datasets[dataset_id]["name"]
    builtins = builtin_frames()
    if dataset_id not in builtins:
        raise HTTPException(status_code=404, detail="Dataset was not found. Upload it again if the server has restarted.")
    item = builtins[dataset_id]
    return item["frame"].copy(), item["name"]


def dataset_metadata(dataset_id):
    if dataset_id in uploaded_datasets:
        frame = uploaded_datasets[dataset_id]["frame"]
        return {
            "id": dataset_id,
            "name": uploaded_datasets[dataset_id]["name"],
            "description": "User-uploaded CSV dataset. Numeric columns can be selected as features and target.",
            "frame": frame,
            "target": frame.columns[-1]
        }
    return builtin_frames()[dataset_id]


@app.on_event("startup")
def startup():
    initialize_database()


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "OptiLab ML Optimization API"}


@app.get("/api/datasets")
def datasets():
    items = [
        {"id": key, "name": value["name"]}
        for key, value in builtin_frames().items()
    ]
    items.extend([
        {"id": key, "name": value["name"]}
        for key, value in uploaded_datasets.items()
    ])
    return {"datasets": items}


@app.get("/api/datasets/{dataset_id}/info")
def dataset_info(dataset_id: str):
    try:
        item = dataset_metadata(dataset_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    frame = item["frame"]
    return {
        "id": dataset_id,
        "name": item["name"],
        "description": item["description"],
        "rows": len(frame),
        "columns": [str(column) for column in frame.columns],
        "suggested_target": str(item["target"])
    }


@app.get("/api/datasets/{dataset_id}/preview")
def dataset_preview(dataset_id: str):
    try:
        frame, _ = get_frame(dataset_id)
    except HTTPException:
        raise
    preview = frame.head(6).replace({pd.NA: None}).where(pd.notnull(frame.head(6)), None)
    return {
        "columns": [str(column) for column in frame.columns],
        "rows": preview.astype(object).values.tolist()
    }


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file.")
    content = await file.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="CSV file must be smaller than 10 MB.")
    try:
        frame = pd.read_csv(io.BytesIO(content))
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {error}")
    if frame.empty or len(frame.columns) < 2:
        raise HTTPException(status_code=400, detail="The CSV needs at least two columns and one data row.")
    dataset_id = f"upload_{uuid.uuid4().hex[:10]}"
    uploaded_datasets[dataset_id] = {
        "name": Path(file.filename).name,
        "frame": frame
    }
    return {"dataset_id": dataset_id, "name": Path(file.filename).name, "rows": len(frame), "columns": list(frame.columns)}


def execute_and_save(config):
    frame, dataset_name = get_frame(config.dataset_id)
    try:
        result = train_experiment(frame, config)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Training failed: {error}")
    result["dataset_name"] = dataset_name
    result["experiment_id"] = save_experiment(result, dataset_name)
    return result


@app.post("/api/experiments/run")
def run_experiment(config: ExperimentRequest):
    return execute_and_save(config)


@app.post("/api/experiments/compare")
def compare_optimizers(request: CompareRequest):
    if len(set(request.optimizers)) != len(request.optimizers):
        raise HTTPException(status_code=400, detail="Choose each optimizer only once.")
    if len(request.optimizers) < 2:
        raise HTTPException(status_code=400, detail="Select at least two optimizers.")
    results = []
    for optimizer_name in request.optimizers:
        config_data = request.config.model_dump()
        config_data["optimizer"] = optimizer_name
        results.append(execute_and_save(ExperimentRequest(**config_data)))
    return {"results": results}


@app.get("/api/experiments/history")
def experiment_history():
    return {"experiments": list_experiments()}

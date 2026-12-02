
"""Backend: python -m uvicorn app:app --host 0.0.0.0 --port 8000"""

import io
import json
import os
import subprocess
import sys
import threading

import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
)

MODEL_DIR = "artifacts/model"
METRICS = "artifacts/metrics.json"
HF_REPO_ID = "swatisw/stance-indicbert"

app = FastAPI(title="Climate stance detector")

state = {
    "clf": None,
    "running": False,
    "log": [],
    "error": None,
}

lock = threading.Lock()


def load_model(local_path=None):
    """Load a local trained model or download the Hugging Face model."""
    try:
        from infer import Classifier

        if local_path and os.path.isdir(local_path):
            model_path = local_path
            print(f"Loading locally trained model from {model_path}...")
        else:
            from huggingface_hub import snapshot_download

            print(f"Downloading model from Hugging Face: {HF_REPO_ID}")

            model_path = snapshot_download(
                repo_id=HF_REPO_ID
            )

        classifier = Classifier(model_path)

        state["clf"] = classifier
        state["error"] = None

        print("Model loaded successfully!")

        return True

    except Exception as e:
        state["clf"] = None
        state["error"] = str(e)

        print(f"Model loading failed: {e}")

        return False


# Load the Hugging Face model when the application starts.
load_model()


def read_csv(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(
        io.BytesIO(raw),
        keep_default_na=False,
        encoding="utf-8-sig",
    )


class Text(BaseModel):
    text: str


class TrainCfg(BaseModel):
    model: str = "ai4bharat/IndicBERTv2-MLM-only"
    epochs: int = 6
    batch: int = 16
    lora: bool = True
    lr: float | None = None


@app.get("/api/status")
def status():
    metrics = None

    if os.path.exists(METRICS):
        try:
            with open(METRICS, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception as e:
            print(f"Could not read metrics: {e}")

    return {
        "model_ready": state["clf"] is not None,
        "training": state["running"],
        "error": state["error"],
        "metrics": metrics,
    }


@app.post("/api/predict")
def predict(t: Text):
    if state["clf"] is None:
        raise HTTPException(
            status_code=409,
            detail="No trained model is loaded. Check model status.",
        )

    if not t.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Enter a comment first.",
        )

    return state["clf"].predict([t.text])[0]


@app.post("/api/predict-file")
async def predict_file(file: UploadFile = File(...)):
    if state["clf"] is None:
        raise HTTPException(
            status_code=409,
            detail="No trained model is loaded. Check model status.",
        )

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file.",
        )

    try:
        df = read_csv(await file.read())
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read CSV: {str(e)}",
        )

    text_column = next(
        (
            c for c in ["comment_text", "text", "comment", "Comment"]
            if c in df.columns
        ),
        None,
    )

    if text_column is None:
        raise HTTPException(
            status_code=400,
            detail="CSV needs a comment_text (or text) column.",
        )

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="The uploaded CSV contains no rows.",
        )

    id_column = next(
        (
            c for c in ["comment_id", "ID", "id", "Id"]
            if c in df.columns
        ),
        None,
    )

    predictions = state["clf"].predict(df[text_column].tolist())

    output = pd.DataFrame({
        "ID": df[id_column] if id_column else range(len(df)),
        "Predicted Label": [p["label"] for p in predictions],
    })

    result = {
        "n": len(df),
        "csv": output.to_csv(index=False),
        "preview": [
            {
                "id": str(i),
                "text": t,
                "label": p["label"],
            }
            for i, t, p in zip(
                output["ID"][:100],
                df[text_column][:100],
                predictions[:100],
            )
        ],
    }

    label_column = next(
        (c for c in ["label", "Label"] if c in df.columns),
        None,
    )

    if label_column:
        labels = state["clf"].labels
        normalized_labels = {label.lower(): label for label in labels}

        actual = (
            df[label_column]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace({"neutral": "none"})
            .map(normalized_labels)
        )

        valid = actual.notna()

        if valid.any():
            predicted = output.loc[valid, "Predicted Label"]
            actual_valid = actual[valid]

            result["metrics"] = {
                "labels": labels,
                "macro_f1": f1_score(
                    actual_valid,
                    predicted,
                    average="macro",
                    labels=labels,
                    zero_division=0,
                ),
                "accuracy": accuracy_score(
                    actual_valid,
                    predicted,
                ),
                "confusion_matrix": confusion_matrix(
                    actual_valid,
                    predicted,
                    labels=labels,
                ).tolist(),
                "report": classification_report(
                    actual_valid,
                    predicted,
                    labels=labels,
                    output_dict=True,
                    zero_division=0,
                ),
            }

    return result


@app.post("/api/upload-train")
async def upload_train(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file.",
        )

    try:
        df = read_csv(await file.read())
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read CSV: {str(e)}",
        )

    required_columns = {"comment_text", "label", "language"}

    if not required_columns.issubset(set(df.columns)):
        raise HTTPException(
            status_code=400,
            detail="Training CSV needs columns: comment_text, label, language.",
        )

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="Training CSV contains no rows.",
        )

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/train.csv", index=False)

    return {"rows": len(df)}


def run_training(cfg: TrainCfg):
    command = [
        sys.executable,
        "-u",
        "train.py",
        "--model",
        cfg.model,
        "--epochs",
        str(cfg.epochs),
        "--batch",
        str(cfg.batch),
    ]

    if cfg.lora:
        command.append("--lora")

    if cfg.lr is not None:
        command.extend(["--lr", str(cfg.lr)])

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:
            state["log"].append(line.rstrip())

        process.wait()

        if process.returncode == 0:
            state["log"].append(
                "Training completed. Loading newly trained model..."
            )

            # IMPORTANT: Load the model saved by train.py locally.
            if load_model(MODEL_DIR):
                state["log"].append(
                    "Newly trained model loaded successfully."
                )
            else:
                state["log"].append(
                    "Training completed, but loading the new model failed."
                )
        else:
            state["error"] = "Training failed. See the training log."
            state["log"].append(state["error"])

    except Exception as e:
        state["error"] = str(e)
        state["log"].append(f"Training error: {e}")

    finally:
        state["running"] = False


@app.post("/api/train")
def train(cfg: TrainCfg):
    with lock:
        if state["running"]:
            raise HTTPException(
                status_code=409,
                detail="Training is already running.",
            )

        state.update(
            running=True,
            log=[],
            error=None,
        )

    thread = threading.Thread(
        target=run_training,
        args=(cfg,),
        daemon=True,
    )

    thread.start()

    return {"started": True}


@app.get("/api/train-log")
def train_log():
    return {
        "running": state["running"],
        "error": state["error"],
        "log": state["log"][-200:],
    }


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static",
)

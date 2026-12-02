
"""Backend: python -m uvicorn app:app --port 8000"""

import io, json, os, subprocess, sys, threading
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report

MODEL_DIR, METRICS = "artifacts/model", "artifacts/metrics.json"
app = FastAPI(title="Climate stance detector")
state = {"clf": None, "running": False, "log": [], "error": None}
lock = threading.Lock()


def load_model():
    if os.path.isdir(MODEL_DIR):
        from infer import Classifier
        state["clf"] = Classifier(MODEL_DIR)


load_model()


def read_csv(raw: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw), keep_default_na=False, encoding="utf-8-sig")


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
    m = json.load(open(METRICS)) if os.path.exists(METRICS) else None
    return {
        "model_ready": state["clf"] is not None,
        "training": state["running"],
        "metrics": m
    }


@app.post("/api/predict")
def predict(t: Text):
    if not state["clf"]:
        raise HTTPException(409, "No trained model yet. Train one in the Train tab.")
    if not t.text.strip():
        raise HTTPException(400, "Enter a comment first.")
    return state["clf"].predict([t.text])[0]


@app.post("/api/predict-file")
async def predict_file(file: UploadFile = File(...)):
    if not state["clf"]:
        raise HTTPException(409, "No trained model yet. Train one in the Train tab.")

    df = read_csv(await file.read())

    tcol = next(
        (c for c in ["comment_text", "text", "comment", "Comment"] if c in df.columns),
        None
    )

    if not tcol:
        raise HTTPException(400, "CSV needs a comment_text (or text) column.")

    icol = next(
        (c for c in ["comment_id", "ID", "id", "Id"] if c in df.columns),
        None
    )

    preds = state["clf"].predict(df[tcol].tolist())

    out = pd.DataFrame({
        "ID": df[icol] if icol else range(len(df)),
        "Predicted Label": [p["label"] for p in preds]
    })

    res = {
        "n": len(df),
        "csv": out.to_csv(index=False),
        "preview": [
            {"id": str(i), "text": t, "label": p["label"]}
            for i, t, p in zip(out["ID"][:100], df[tcol][:100], preds)
        ]
    }

    lcol = next((c for c in ["label", "Label"] if c in df.columns), None)

    if lcol:
        labs = state["clf"].labels
        norm = {l.lower(): l for l in labs}

        y = (
            df[lcol]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace({"neutral": "none"})
            .map(norm)
        )

        ok = y.notna()
        yp = out["Predicted Label"][ok]

        res["metrics"] = {
            "labels": labs,
            "macro_f1": f1_score(y[ok], yp, average="macro"),
            "accuracy": accuracy_score(y[ok], yp),
            "confusion_matrix": confusion_matrix(y[ok], yp, labels=labs).tolist(),
            "report": classification_report(
                y[ok], yp,
                labels=labs,
                output_dict=True,
                zero_division=0
            )
        }

    return res


@app.post("/api/upload-train")
async def upload_train(file: UploadFile = File(...)):
    df = read_csv(await file.read())

    if not {"comment_text", "label", "language"} <= set(df.columns):
        raise HTTPException(
            400,
            "Training CSV needs columns: comment_text, label, language."
        )

    df.to_csv("data/train.csv", index=False)
    return {"rows": len(df)}


def run_training(cfg: TrainCfg):
    cmd = [
        sys.executable, "-u", "train.py",
        "--model", cfg.model,
        "--epochs", str(cfg.epochs),
        "--batch", str(cfg.batch)
    ] + (["--lora"] if cfg.lora else []) + (
        ["--lr", str(cfg.lr)] if cfg.lr else []
    )

    try:
        pr = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )

        for line in pr.stdout:
            state["log"].append(line.rstrip())

        pr.wait()

        if pr.returncode == 0:
            load_model()
        else:
            state["error"] = "Training failed. See the log."

    finally:
        state["running"] = False


@app.post("/api/train")
def train(cfg: TrainCfg):
    with lock:
        if state["running"]:
            raise HTTPException(409, "Training is already running.")

        state.update(running=True, log=[], error=None)

    threading.Thread(
        target=run_training,
        args=(cfg,),
        daemon=True
    ).start()

    return {"started": True}


@app.get("/api/train-log")
def train_log():
    return {
        "running": state["running"],
        "error": state["error"],
        "log": state["log"][-200:]
    }


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")

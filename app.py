
"""Gradio app for Hindi/Bengali Climate Stance Detection."""

import os
import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd
from huggingface_hub import snapshot_download

from infer import Classifier

MODEL_REPO = os.getenv("MODEL_REPO", "swatisw/stance-indicbert")
MODEL_DIR = os.getenv("MODEL_DIR", "")
HF_TOKEN = os.getenv("HF_TOKEN")


def load_classifier():
    """Load an existing local model or download it from Hugging Face."""

    if MODEL_DIR and Path(MODEL_DIR).is_dir():
        model_path = MODEL_DIR
    else:
        model_path = snapshot_download(
            repo_id=MODEL_REPO,
            token=HF_TOKEN
        )

    return Classifier(model_path)


# Load the trained model once when the application starts.
try:
    clf = load_classifier()
    MODEL_STATUS = f"Model loaded successfully: {MODEL_REPO}"
except Exception as exc:
    clf = None
    MODEL_STATUS = f"Model failed to load: {type(exc).__name__}: {exc}"
    print(MODEL_STATUS, flush=True)


def predict_text(text):
    if clf is None:
        raise gr.Error(MODEL_STATUS)

    if not text or not text.strip():
        raise gr.Error("Please enter a Hindi or Bengali comment.")

    result = clf.predict([text])[0]
    scores = result["scores"]

    score_table = pd.DataFrame([
        {
            "Label": label,
            "Confidence": round(float(score), 4)
        }
        for label, score in scores.items()
    ]).sort_values("Confidence", ascending=False)

    return result["label"], score_table


def predict_csv(file):
    if clf is None:
        raise gr.Error(MODEL_STATUS)

    if file is None:
        raise gr.Error("Please upload a CSV file.")

    input_path = str(file)

    try:
        df = pd.read_csv(
            input_path,
            keep_default_na=False,
            encoding="utf-8-sig"
        )
    except Exception as exc:
        raise gr.Error(f"Could not read CSV: {exc}")

    text_col = next(
        (c for c in ["comment_text", "text", "comment", "Comment"]
         if c in df.columns),
        None
    )

    if text_col is None:
        raise gr.Error(
            "CSV must contain comment_text, text, comment, or Comment column."
        )

    id_col = next(
        (c for c in ["comment_id", "ID", "id", "Id"]
         if c in df.columns),
        None
    )

    comments = df[text_col].astype(str).tolist()
    predictions = clf.predict(comments)

    output = pd.DataFrame({
        "ID": df[id_col].astype(str) if id_col else range(len(df)),
        "Comment": comments,
        "Predicted Label": [p["label"] for p in predictions],
        "Confidence": [
            max(p["scores"].values()) for p in predictions
        ]
    })

    for label in clf.labels:
        output[f"{label} Score"] = [
            p["scores"].get(label, 0.0) for p in predictions
        ]

    output_path = (
        Path(tempfile.gettempdir()) / "stance_predictions.csv"
    )

    output.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    return (
        output.head(100),
        str(output_path),
        f"Predicted {len(output)} comments. Showing up to 100 rows."
    )


with gr.Blocks(
    title="Hindi & Bengali Climate Stance Detector",
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        "# Hindi & Bengali Climate Stance Detector\n"
        "Classifies comments about climate change and global warming "
        "into **Favour**, **Against**, or **None**."
    )

    gr.Markdown(f"**Model Status:** {MODEL_STATUS}")

    with gr.Tab("Single Comment"):

        comment_input = gr.Textbox(
            label="Enter a Hindi or Bengali comment",
            placeholder="अपनी टिप्पणी यहाँ लिखें / আপনার মন্তব্য এখানে লিখুন",
            lines=4
        )

        predict_button = gr.Button(
            "Predict Stance",
            variant="primary"
        )

        predicted_label = gr.Textbox(
            label="Predicted Stance",
            interactive=False
        )

        confidence_table = gr.Dataframe(
            label="Confidence Scores",
            interactive=False
        )

        predict_button.click(
            predict_text,
            inputs=comment_input,
            outputs=[predicted_label, confidence_table]
        )

    with gr.Tab("CSV Batch Prediction"):

        gr.Markdown(
            "Upload a CSV containing a comment column named "
            "`comment_text`, `text`, `comment`, or `Comment`. "
            "An ID column is optional."
        )

        csv_input = gr.File(
            label="Upload CSV",
            file_types=[".csv"],
            type="filepath"
        )

        csv_button = gr.Button(
            "Predict CSV",
            variant="primary"
        )

        csv_preview = gr.Dataframe(
            label="Prediction Preview (First 100 Rows)",
            interactive=False
        )

        csv_download = gr.File(
            label="Download Complete Predictions"
        )

        csv_status = gr.Textbox(
            label="Status",
            interactive=False
        )

        csv_button.click(
            predict_csv,
            inputs=csv_input,
            outputs=[csv_preview, csv_download, csv_status]
        )

    gr.Markdown(
        "---\n"
        "**Model:** `swatisw/stance-indicbert`  \n"
        "**Base Model:** IndicBERT v2  \n"
        "**Classes:** Favour / Against / None"
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860"))
    )

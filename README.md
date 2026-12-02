# Hindi/Bengali climate stance detection (IndicBERT + LoRA)

Classifies YouTube comments as **Favour / Against / None** towards
"Climate change and global warming is a serious concern."

## Setup
```bash
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
First run downloads the model from Hugging Face (internet needed once). A GPU is recommended but not required.

## Option A – web app (train + test from the browser)
```bash
python -m uvicorn app:app --port 8000
```
Open http://localhost:8000 → **Train model** tab → Start training → then use
**Try a comment** or **Test a CSV file** (add a `label` column to get Macro F1 + confusion matrix).

## Option B – command line
```bash
python train.py --lora                  # LoRA; omit --lora for full fine-tuning
python predict.py test.csv predictions.csv   # writes ID, Predicted Label
```
Useful flags: `--model ai4bharat/indic-bert`, `--epochs 8`, `--lr 2e-4`, `--r 16`, `--batch 16`.

## Pipeline
1. Load CSV with `keep_default_na=False`; `Neutral` and `None` are both mapped to the `None` class.
2. Clean text (URLs, @mentions, zero-width chars, whitespace).
3. **Drop duplicate texts** (413 of 1200 rows in the provided file) so identical comments can't sit in both train and test.
4. Stratified 80/10/10 split on language × label.
5. Fine-tune IndicBERT v2 (optionally LoRA on query/key/value), early stopping on validation Macro F1.
6. Evaluate once on the held-out split → `artifacts/metrics.json`; model saved to `artifacts/model`.

## Files
`train.py` training · `infer.py` cleaning + inference · `predict.py` submission file · `app.py` FastAPI backend · `static/index.html` frontend · `data/train.csv` dataset

## Caveats (mention these in the report)
* Every row in the provided training file is marked `synthetic_curated` / `synthetic_label_review_required`, and the sentences are highly templated.
  Scores on a split of this data will look near-perfect and **will not reflect real YouTube comments** in the hidden test set.
* To generalise: add data augmentation, external Hindi/Bengali stance or sentiment data, try an ensemble (IndicBERT + MuRIL + XLM-R), and add an XAI step (e.g. LIME/SHAP) for bonus marks.
* Declare IndicBERT / LoRA (PEFT) / any LLM used in the submission, as required.
## Trained model
The trained model is hosted on Hugging Face: https://huggingface.co/swatisw/stance-indicbert

To use it without retraining, download it into `artifacts/model`:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('swatisw/stance-indicbert', local_dir='artifacts/model')"
```

Then run `python -m uvicorn app:app --port 8000` or `python predict.py test.csv predictions.csv`.

## Tools used
IndicBERT v2 (ai4bharat/IndicBERTv2-MLM-only), LoRA via PEFT, Hugging Face Transformers, PyTorch, scikit-learn, FastAPI.

---
title: Climate Stance Detector
emoji: 🌍
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
python_version: "3.10"
startup_duration_timeout: 1h
---

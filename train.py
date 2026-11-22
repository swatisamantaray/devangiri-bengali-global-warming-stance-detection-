"""Fine-tune IndicBERT for 3-class stance detection (Favour / Against / None).
Examples:
  python train.py                       # full fine-tuning
  python train.py --lora                # LoRA (parameter-efficient)
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer,
                          TrainingArguments, EarlyStoppingCallback, DataCollatorWithPadding, set_seed)
from infer import clean_text

LABELS = ["Favour", "Against", "None"]
L2I = {l: i for i, l in enumerate(LABELS)}

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/train.csv")
p.add_argument("--model", default="ai4bharat/IndicBERTv2-MLM-only")
p.add_argument("--out", default="artifacts")
p.add_argument("--epochs", type=int, default=6)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr", type=float, default=None)
p.add_argument("--lora", action="store_true")
p.add_argument("--r", type=int, default=16)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
set_seed(a.seed)
lr = a.lr or (2e-4 if a.lora else 3e-5)

# ---- data: NOTE keep_default_na=False, otherwise the label "None" is read as NaN ----
df = pd.read_csv(a.data, keep_default_na=False, encoding="utf-8-sig")
df["label"] = df["label"].str.strip().str.capitalize().replace({"Neutral": "None"})  # accept Neutral/None
df = df[df["label"].isin(LABELS)].copy()
df["text"] = df["comment_text"].map(clean_text)
n0 = len(df)
conflict = df.groupby("text")["label"].nunique()
df = df[~df["text"].isin(conflict[conflict > 1].index)]       # same text, different labels
df = df.drop_duplicates("text")                                # prevents train/test leakage
print(f"rows: {n0} -> {len(df)} after de-duplication", flush=True)

strat = df["language"] + "_" + df["label"]
tr, tmp = train_test_split(df, test_size=0.2, stratify=strat, random_state=a.seed)
va, te = train_test_split(tmp, test_size=0.5, stratify=(tmp["language"] + "_" + tmp["label"]), random_state=a.seed)
print(f"train {len(tr)} | val {len(va)} | test {len(te)}", flush=True)

tok = AutoTokenizer.from_pretrained(a.model)

class DS(torch.utils.data.Dataset):
    def __init__(s, d):
        s.enc = tok(d["text"].tolist(), truncation=True, max_length=128)
        s.y = d["label"].map(L2I).tolist()
    def __len__(s): return len(s.y)
    def __getitem__(s, i):
        x = {k: v[i] for k, v in s.enc.items()}; x["labels"] = s.y[i]; return x

model = AutoModelForSequenceClassification.from_pretrained(
    a.model, num_labels=3, id2label=dict(enumerate(LABELS)), label2id=L2I)
if a.lora:
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(task_type="SEQ_CLS", r=a.r, lora_alpha=2 * a.r, lora_dropout=0.1,
                     target_modules=["query", "key", "value"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

def metrics(ev):
    pr = ev.predictions.argmax(-1)
    return {"macro_f1": f1_score(ev.label_ids, pr, average="macro"),
            "accuracy": accuracy_score(ev.label_ids, pr)}
warm = int(0.1 * a.epochs * -(-len(tr) // a.batch))
args = TrainingArguments(
    output_dir=os.path.join(a.out, "ckpt"), num_train_epochs=a.epochs, learning_rate=lr,
    per_device_train_batch_size=a.batch, per_device_eval_batch_size=32, weight_decay=0.01,
    warmup_steps=warm, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="macro_f1", logging_steps=10,
    fp16=torch.cuda.is_available(), report_to="none", disable_tqdm=True, seed=a.seed)

trainer = Trainer(model=model, args=args, train_dataset=DS(tr), eval_dataset=DS(va),
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
trainer.train()

# ---- final held-out test ----
out = trainer.predict(DS(te))
yp, yt = out.predictions.argmax(-1), out.label_ids
res = {
    "model": a.model, "lora": a.lora, "lr": lr, "epochs": a.epochs,
    "n_train": len(tr), "n_val": len(va), "n_test": len(te),
    "macro_f1": f1_score(yt, yp, average="macro"), "accuracy": accuracy_score(yt, yp),
    "labels": LABELS, "confusion_matrix": confusion_matrix(yt, yp, labels=range(3)).tolist(),
    "report": classification_report(yt, yp, target_names=LABELS, output_dict=True, zero_division=0),
    "history": [h for h in trainer.state.log_history if "eval_macro_f1" in h],
}
print(classification_report(yt, yp, target_names=LABELS, zero_division=0), flush=True)

final = trainer.model.merge_and_unload() if a.lora else trainer.model   # merged -> simple loading
final.save_pretrained(os.path.join(a.out, "model")); tok.save_pretrained(os.path.join(a.out, "model"))
json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
te.assign(pred=[LABELS[i] for i in yp]).to_csv(os.path.join(a.out, "test_split_predictions.csv"), index=False)
print(f"DONE macro_f1={res['macro_f1']:.4f} accuracy={res['accuracy']:.4f}", flush=True)

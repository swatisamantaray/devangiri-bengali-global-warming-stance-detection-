"""Shared text cleaning + inference wrapper (used by train.py, predict.py, app.py)."""
import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")

def clean_text(t: str) -> str:
    t = str(t)
    t = URL.sub(" ", t)
    t = MENTION.sub(" ", t)
    t = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", t)  # zero-width chars
    return re.sub(r"\s+", " ", t).strip()

class Classifier:
    def __init__(self, path: str):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.dev)

    @torch.no_grad()
    def predict(self, texts, bs=32):
        texts = [clean_text(t) for t in texts]
        probs = []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], truncation=True, max_length=128,
                           padding=True, return_tensors="pt").to(self.dev)
            probs.append(torch.softmax(self.model(**enc).logits, -1).cpu())
        p = torch.cat(probs).numpy()
        return [{"label": self.labels[int(r.argmax())],
                 "scores": {l: float(r[k]) for k, l in enumerate(self.labels)}} for r in p]

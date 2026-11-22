"""python predict.py test.csv [out.csv]  ->  CSV with columns: ID, Predicted Label"""
import sys, pandas as pd
from infer import Classifier
src, dst = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "predictions.csv")
df = pd.read_csv(src, keep_default_na=False, encoding="utf-8-sig")
tcol = next(c for c in ["comment_text", "text", "comment", "Comment"] if c in df.columns)
icol = next((c for c in ["comment_id", "ID", "id", "Id"] if c in df.columns), None)
preds = Classifier("artifacts/model").predict(df[tcol].tolist())
pd.DataFrame({"ID": df[icol] if icol else range(len(df)),
              "Predicted Label": [p["label"] for p in preds]}).to_csv(dst, index=False)
print("saved", dst)

import json,pandas as pd
from pathlib import Path
r=lambda f:Path(f).read_text() if Path(f).exists() else "NOT RUN"
s=pd.read_csv("search_scores.csv").groupby("method")[["recall5","mrr5","sec"]].mean().round(3).to_string()
Path("REPORT.md").write_text(f"""# Vaidh report
## Design
PyMuPDF + Tesseract; 220-word passages; BM25 + bge-small joined by RRF; fine-tuned MiniLM reranker; DistilBERT roles; rule-based claim check; files separated per client.
## Search
```
{s}
```
## Reranker validation
{r("reranker_val.json")}
## OCR
{r("ocr_scores.json")}
## Optimisation (embedding cache)
{r("bench.json")}
## Meeting roles (before / after)
```
{r("roles_initial.txt")}
{r("roles_tuned.txt")}
```
## Failures and limits (write your own observations)
## AI assistance
Code written with AI help (Claude).
""",encoding="utf-8")

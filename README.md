  # Vaidh: local legal assistant prototype

- **Live demo (limited):** https://vaidhh.streamlit.app
- **Video:** <your video link>

## What it does
- PDF text extraction and OCR (English, Hindi)
- Legal search: BM25 + BGE embeddings (rank fusion) + fine-tuned reranker, with sources
- Payment comparison and rule-based claim check
- Meeting role classification (fine-tuned DistilBERT)

## Results (small assessment dataset)
| Area | Result |
|---|---|
| Hybrid search | Recall@5 0.80, MRR@5 0.45 (10 queries) |
| With reranker A | MRR@5 0.53, Recall@5 0.70 |
| Meeting roles | macro-F1 0.84 |
| Claim checker | 7 of 9 correct |
| OCR character error rate | English 0.000, Hindi 0.013 (controlled pages) |
| Embedding cache | load time 826 s to 8 s (one run each) |

## Setup (Windows, Python 3.11)
1. Install Tesseract OCR with Hindi language data and add it to PATH.
2. Create the environment and install:
```
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install pyarrow==23.0.1
```

## Run
Trained models are not stored in this repository. `pairs.csv` is already labelled, so train directly:
```
python train.py reranker
python train.py roles
python evaluate.py
streamlit run app.py
```
Do not run `make_pairs.py`: it overwrites the labelled `pairs.csv`.

Other scripts: `tests.py` (checks), `ocr_eval.py` (OCR error rate), `bench.py` (cache timing; rebuilds embeddings).

## Limitations
- The online demo has no trained reranker, and Meeting Minutes may be unavailable.
- Reranker validation used only 3 questions; hard and random negatives tied (MRR@5 0.67).
- Some training questions were rewritten after labelling, and many labels were AI-suggested.
- The graph is a simple Section-number rule and did not change search scores.
- Claim checking is rule based; answers are sentences extracted from sources.
- Uses synthetic and public assessment data only.


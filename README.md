# Vaidh
## Setup (Python 3.11)
1. Install Tesseract OCR with Hindi data (Windows: UB-Mannheim installer, tick Hindi; add to PATH).
2. `python -m venv venv` ; `venv\Scripts\activate` (Linux/Mac: `source venv/bin/activate`)
3. `pip install -r requirements.txt`  (internet needed; models download on first run)
## Run, in order
1. `python make_pairs.py` then open pairs.csv, READ every passage, fill label 1/0 and reason. Each question needs both 1 and 0.
2. `python train.py reranker`
3. `python train.py roles`
4. `python evaluate.py`  (first run builds embeddings; slow)
5. `streamlit run app.py`
## Demo reset
Delete cache/.
## Notes / limitations
- Reranker A = hard negatives, B = random negatives (ablation). Pick by validation MRR@5.
- Passage match rule: same document, >=50% of reference span covered.
- Graph is a rule-based Section link, not a hand-checked 10-15 record graph.
- Answers are extracted sentences. Claim checker is rule based.
- Built with AI assistance.

## Shortcut
`python run_all.py` (stops once so you can label pairs.csv; run again after).
Then check graph_records.csv, finish REPORT.md, `streamlit run app.py`.

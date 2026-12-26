# Vaidh report
## Design
PyMuPDF + Tesseract; 220-word passages; BM25 + bge-small joined by RRF; fine-tuned MiniLM reranker; DistilBERT roles; rule-based claim check; files separated per client.
## Search
```
          recall5   mrr5    sec
method                         
dense        0.70  0.487  0.053
graph        0.80  0.453  0.116
hybrid       0.80  0.453  0.113
rerank_A     0.70  0.533  1.851
rerank_B     0.75  0.520  1.811
sparse       0.60  0.483  0.072
```
## Reranker validation
{"A": 0.6666666666666666, "B": 0.6666666666666666}
## OCR
[
 {
  "doc": "controlled-ocr-en",
  "method": "ocr",
  "CER": 0.0,
  "sec": 1.36
 },
 {
  "doc": "controlled-ocr-hi",
  "method": "ocr",
  "CER": 0.013,
  "sec": 0.84
 }
]
## Optimisation (embedding cache)
{
 "before_no_cache": {
  "sec": 826.0,
  "rss_mb": 400
 },
 "after_cache": {
  "sec": 8.0,
  "rss_mb": 461
 }
}
## Meeting roles (before / after)
```
                      precision    recall  f1-score   support

                FACT       0.00      0.00      0.00        41
     LEGAL_REFERENCE       0.00      0.00      0.00        16
LEGAL_INTERPRETATION       0.05      1.00      0.09        13
     DOCUMENT_STATUS       0.03      0.06      0.04        16
         ACTION_ITEM       0.00      0.00      0.00        58
            DECISION       0.04      0.03      0.03        37
      RECOMMENDATION       0.00      0.00      0.00        45
       OPEN_QUESTION       0.00      0.00      0.00        24
                RISK       0.00      0.00      0.00        14
     SCHEDULED_EVENT       0.00      0.00      0.00        16
            DEADLINE       0.00      0.00      0.00        23
               OTHER       0.00      0.00      0.00        34

            accuracy                           0.04       337
           macro avg       0.01      0.09      0.01       337
        weighted avg       0.01      0.04      0.01       337

                      precision    recall  f1-score   support

                FACT       0.60      0.51      0.55        41
     LEGAL_REFERENCE       1.00      1.00      1.00        16
LEGAL_INTERPRETATION       0.93      1.00      0.96        13
     DOCUMENT_STATUS       0.56      0.62      0.59        16
         ACTION_ITEM       0.93      0.91      0.92        58
            DECISION       0.79      0.62      0.70        37
      RECOMMENDATION       0.89      0.89      0.89        45
       OPEN_QUESTION       0.96      0.92      0.94        24
                RISK       0.87      0.93      0.90        14
     SCHEDULED_EVENT       0.94      1.00      0.97        16
            DEADLINE       0.88      1.00      0.94        23
               OTHER       0.64      0.79      0.71        34

            accuracy                           0.82       337
           macro avg       0.83      0.85      0.84       337
        weighted avg       0.82      0.82      0.82       337

```
## Failures and limits (write your own observations)
- Hybrid had the best Recall@5 (0.80). Reranking raised MRR@5 from 0.45 to 0.53 (A) but lowered Recall@5 to 0.70 and added about 1.8 s per query.
- Ablation: hard negatives (A) and random negatives (B) tied at validation MRR@5 0.67. With only 3 validation questions this shows no clear difference.
- The graph gave no change on the 10 search questions. It is a simple Section-link rule.
- Claim checker: 7/9. C07 was wrongly marked supported and C08 was marked needs review.
- Meeting model: macro-F1 0.01 to 0.84; FACT and DOCUMENT_STATUS are weakest.
- Five training questions were rewritten because the retrieved passages did not match them. Many pair labels were suggested by AI.
- Not done: statute result to PDF page link in search.
## AI assistance
Code written with AI help (Claude).

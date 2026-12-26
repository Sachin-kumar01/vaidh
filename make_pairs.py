import csv,json,core
from rank_bm25 import BM25Okapi
Q=["When can a party claim damages for breach of contract?","Is time the essence of a construction contract?","When is an arbitration clause binding on the parties?","Can a signed discharge voucher bar a later claim?","When does the limitation period begin for a money claim?","What makes a contract void due to coercion?","Can earnest money be forfeited by the seller?","When is interest payable on delayed payment?","What must be proved to get specific performance?","When can a contract be treated as frustrated?","Does acknowledgement of debt extend limitation?","When can a court set aside an arbitration award?"]
train={r["case_family_id"] for r in core.jl(core.D/"clean_corpus/splits.jsonl") if r["split"]=="train"}
ref={p["document_id"] for r in core.jl(core.D/"evaluation/retrieval_reference_passages.jsonl") for p in r["relevant_passages"]}
allP=core.passages()
train-={p["case_family_id"] for p in allP if p["document_id"] in ref}
P=[p for p in allP if p["case_family_id"] in train and p["document_type"]=="judgment"]
bm=BM25Okapi([core.tok(p["text"]) for p in P]); used=set(); rows=[]
for n,q in enumerate(Q):
    sc=bm.get_scores(core.tok(q)); order=sorted(range(len(P)),key=lambda i:-sc[i])
    fam=next(P[i]["case_family_id"] for i in order if P[i]["case_family_id"] not in used and sum(p["case_family_id"]==P[i]["case_family_id"] for p in P)>=6); used.add(fam)
    f=[i for i in order if P[i]["case_family_id"]==fam]
    for i in f[:4]+f[-2:]:
        p=P[i]; rows.append([f"T{n}",q,p["document_id"],fam,p["start"],p["end"],p["text"],"",""])
with open("pairs.csv","w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f); w.writerow("question_id question document_id family start end passage label reason".split()); w.writerows(rows)
print(len(rows),"rows. Read each and fill label (1/0) and reason.")

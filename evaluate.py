import time,json,numpy as np,pandas as pd,psutil,core
S=core.Search(); ref={r["query_id"]:r["relevant_passages"] for r in core.jl(core.D/"evaluation/retrieval_reference_passages.jsonl")}
def hit(p,g): return p["document_id"]==g["document_id"] and min(p["end"],g["offset_end"])-max(p["start"],g["offset_start"])>=0.5*(g["offset_end"]-g["offset_start"])
rows=[]
for q in core.jl(core.D/"evaluation/retrieval_queries.jsonl"):
    text=q.get("question") or "Can a contractor claim unpaid money if they dispute the no-dues certificate they signed?"
    kw=dict(court=q.get("court"),date_to=q.get("decision_date_to"),dtype=q.get("document_type"))
    pool=S.search(text,k=20,**kw)
    runs={m:(lambda m=m:S.search(text,m,**kw)) for m in ("sparse","dense","hybrid")}
    runs["graph"]=lambda:S.search(text,graph=True,**kw)
    for n in "AB": runs["rerank_"+n]=lambda n=n:core.rerank(text,pool,core.M/f"reranker_{n}")
    for name,fn in runs.items():
        t=time.time(); r=fn()[:5]; g=ref[q["query_id"]]
        rows.append({"q":q["query_id"],"method":name,"recall5":sum(any(hit(p,x) for p in r) for x in g)/len(g),"mrr5":next((1/(i+1) for i,p in enumerate(r) if any(hit(p,x) for x in g)),0),"sec":time.time()-t,"top":r[0]["document_id"] if r else ""})
df=pd.DataFrame(rows); df.to_csv("search_scores.csv",index=False); print(df.groupby("method")[["recall5","mrr5","sec"]].mean())
ok=[]
for c in core.jl(core.D/"references/claim_checks.jsonl"):
    d,why=core.check_claim(c["claim"],c["cited_evidence"]["exact_text"]); exp="supported" if c["reference_status"].startswith("supported") else "unsupported"
    ok.append(d==exp); print(c["claim_id"],d,"| expected",exp,"|",why)
print("claim accuracy",np.mean(ok),"| RAM MiB",psutil.Process().memory_info().rss//2**20)

import json,pandas as pd,core
docs=core.jl(core.D/"clean_corpus/documents.jsonl")
print("Q3 records:",len(docs),"words:",sum(len(d["text"].split()) for d in docs))
s=pd.read_csv("search_scores.csv")
print(s[["q","method","recall5","mrr5","top"]].to_string(index=False))
p=pd.read_csv("pairs.csv",encoding="utf-8-sig")
h=p[p.label==0].iloc[0]; print("\nQ5 csv row",h.name+2,h.document_id,h.start,h.end,"|",h.question,"|",h.reason)
print("\nQ7 claims")
for c in core.jl(core.D/"references/claim_checks.jsonl"):
    if "28 March" in c["claim"]: print(c["claim_id"],c["claim"],"| evidence:",c["cited_evidence"]["exact_text"],"| app:",core.check_claim(c["claim"],c["cited_evidence"]["exact_text"]))
print("petition:",core.payment(core.matter_text("matter-a","petition.pdf")))
print("\nQ1/Q2")
for f in sorted((core.D/"matters/matter-a").glob("*.pdf")):
    t,m,h=core.extract(f.read_bytes()); print(f.name,m,h[:12],"|",core.payment(t)["evidence"])
print("\nQ9 matter-b")
for f in sorted((core.D/"matters/matter-b").glob("*.pdf")): print(f.name,"|",core.matter_text("matter-b",f.name)[:300].replace("\n"," "))
print("\nQ10",open("bench.json").read())

print("\nQ4 graph path and three graph questions (Q01, Q04, Q09)")
print(s[s.q.isin(["Q01","Q04","Q09"])&s.method.isin(["hybrid","graph"])].groupby("method")[["recall5","mrr5"]].mean())
S=core.Search()
for q in core.jl(core.D/"evaluation/retrieval_queries.jsonl"):
    if q["query_id"] in ("Q01","Q04","Q09"):
        r=S.search(q["question"],graph=True,court=q.get("court"),date_to=q.get("decision_date_to"),dtype=q.get("document_type"))
        for x in r[:6]:
            if x.get("via"): print(q["query_id"],r[0]["document_id"],"-> cites",x["via"],"->",x["document_id"])

print("\nQ6 rank of a reference document (Q01)")
q=core.jl(core.D/"evaluation/retrieval_queries.jsonl")[0]
gold={g["document_id"] for r in core.jl(core.D/"evaluation/retrieval_reference_passages.jsonl") if r["query_id"]=="Q01" for g in r["relevant_passages"]}
pool=S.search(q["question"],k=20,court=q.get("court"),date_to=q.get("decision_date_to"),dtype=q.get("document_type"))
for n in "AB":
    o=core.rerank(q["question"],pool,core.M/f"reranker_{n}")
    print(n,[(x["document_id"],i+1) for i,x in enumerate(o) if x["document_id"] in gold][:1])

import csv,re,core
rows=[];seen=set()
for d in core.jl(core.D/"clean_corpus/documents.jsonl"):
    m=re.search(r"[Ss]ection (\d+) of the (?:Indian )?Contract Act",d["text"])
    if d["document_type"]=="judgment" and m and d["document_id"] not in seen and len(rows)<12:
        seen.add(d["document_id"]); rows.append([d["document_id"],d["title"],"cites","Section "+m[1],"Indian Contract Act",d["text"][max(0,m.start()-100):m.end()+100],""])
with open("graph_records.csv","w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f);w.writerow("document_id title relation section act evidence checked_by_me".split());w.writerows(rows)
print(len(rows),"records. Verify each evidence line and mark checked_by_me.")

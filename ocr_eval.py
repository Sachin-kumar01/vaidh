import json,time,core
def dist(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        c=[i]
        for j,y in enumerate(b,1): c.append(min(p[j]+1,c[-1]+1,p[j-1]+(x!=y)))
        p=c
    return p[-1]
clean=lambda t:" ".join(core.norm(t).split())
out=[]
for r in core.jl(core.D/"references/ocr_ground_truth.jsonl"):
    t=time.time(); text,m,_=core.extract((core.D.parent/r["path"]).read_bytes(),r["page"],"hin" if r["language"]=="hi" else "eng")
    a,b=clean(text),clean(r["reference_text"])
    out.append({"doc":r["document_id"],"method":m,"CER":round(dist(a,b)/len(b),4),"sec":round(time.time()-t,2)})
    print(out[-1])
json.dump(out,open("ocr_scores.json","w"),indent=1)

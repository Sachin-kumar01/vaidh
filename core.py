import json,re,hashlib,unicodedata,logging
from pathlib import Path
from datetime import date
import numpy as np, fitz
from rank_bm25 import BM25Okapi
D=Path(__file__).parent/"data"; C=Path(__file__).parent/"cache"; M=Path(__file__).parent/"models"
C.mkdir(exist_ok=True); logging.basicConfig(filename=C/"app.log",level=logging.INFO)
def jl(p): return [json.loads(l) for l in open(p,encoding="utf-8") if l.strip()]
def norm(t): return unicodedata.normalize("NFKC",t)
def tok(t): return re.findall(r"\w+",t.lower())
def sents(t): return [s.strip() for s in re.split(r"(?<=[.?!])\s+(?=[A-Z])",re.sub(r"\s+"," ",t)) if s.strip()]

def extract(data,page=1,lang="eng",force_ocr=False):
    try:
        pg=fitz.open(stream=data,filetype="pdf")[page-1]
        t="" if force_ocr else pg.get_text()
        method="native"
        if len(t.strip())<40:
            import pytesseract; from PIL import Image
            px=pg.get_pixmap(dpi=300)
            t=pytesseract.image_to_string(Image.frombytes("RGB",[px.width,px.height],px.samples),lang=lang); method="ocr"
        return norm(t),method,hashlib.sha256(data).hexdigest()
    except Exception as e:
        logging.exception("step=extract")
        raise RuntimeError(f"Text extraction failed: {e}")
def entities(t):
    pats={"AMOUNT":r"INR\s?[\d,]+","DATE":r"\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) \d{4}","LAW":r"Section \d+[A-Z]?"}
    return [{"label":k,"text":m.group(),"start":m.start(),"end":m.end()} for k,p in pats.items() for m in re.finditer(p,t)]

def passages(size=220,overlap=40):
    out=[]
    for d in jl(D/"clean_corpus/documents.jsonl"):
        w=list(re.finditer(r"\S+",d["text"]))
        for i in range(0,len(w),size-overlap):
            a,b=w[i].start(),w[min(i+size,len(w))-1].end()
            out.append({**{k:d.get(k) for k in("document_id","case_family_id","document_type","title","court","decision_date")},"start":a,"end":b,"text":d["text"][a:b]})
    return out

class Search:
    def __init__(s,dense=True):
        s.P=passages(); s.bm=BM25Okapi([tok(p["text"]) for p in s.P]); s.emb=None; s.graph=None
        if dense:
            from sentence_transformers import SentenceTransformer
            s.enc=SentenceTransformer("BAAI/bge-small-en-v1.5"); f=C/"emb.npy"
            s.emb=np.load(f) if f.exists() else s.enc.encode([p["text"] for p in s.P],normalize_embeddings=True,show_progress_bar=True)
            np.save(f,s.emb)
    def ok(s,p,court,date_to,dtype):
        return (not court or p["court"]==court) and (not date_to or (p["decision_date"] or "9999")<=date_to) and (not dtype or p["document_type"]==dtype)
    def search(s,q,method="hybrid",k=20,court=None,date_to=None,dtype=None,graph=False):
        ids=[i for i,p in enumerate(s.P) if s.ok(p,court,date_to,dtype)]
        def top(sc): return sorted(ids,key=lambda i:-sc[i])[:100]
        L=[]
        if method!="dense": L.append(top(s.bm.get_scores(tok(q))))
        if method!="sparse": L.append(top(s.emb@s.enc.encode(q,normalize_embeddings=True)))
        rrf={}
        for l in L:
            for r,i in enumerate(l): rrf[i]=rrf.get(i,0)+1/(60+r)
        res=[dict(s.P[i],score=v) for i,v in sorted(rrf.items(),key=lambda x:-x[1])[:k]]
        if graph: res=s.expand(res,q,court,date_to,dtype)
        return res
    def expand(s,res,q,court,date_to,dtype):
        """path: judgment -> Section N -> statute passage"""
        secs=[n for r in res[:5] for n in re.findall(r"[Ss]ection (\d+) of the (?:Indian )?Contract Act",r["text"])]
        for n in dict.fromkeys(secs):
            for p in s.P:
                if p["document_type"]!="judgment" and "contract" in p["title"].lower() and re.search(rf"(?m)^\s*{n}\.",p["text"]) and s.ok(p,court,date_to,dtype):
                    return res[:4]+[dict(p,score=0,via=f"Section {n}")]+res[4:]
        return res

def rerank(q,res,path=None):
    path=path or M/"reranker_A"
    if not (path/"model.safetensors").exists(): return res
    from sentence_transformers import CrossEncoder
    sc=CrossEncoder(str(path)).predict([(q,r["text"]) for r in res])
    return [r for _,r in sorted(zip(sc,res),key=lambda x:-x[0])]
def answer(q,res):
    Q=set(tok(q)); out=[]
    for r in res[:5]:
        best=max(sents(r["text"]),key=lambda x:len(Q&set(tok(x))))
        if len(Q&set(tok(best)))>=3: out.append((best,r))
    return out

def matter_text(matter,name):
    return extract((D/"matters"/matter/Path(name).name).read_bytes())[0]
def payment(t):
    t=" ".join(t.split())
    hit=next((x for x in sents(t) if re.search(r"INR",x) and re.search(r"received|was paid",x)),None)
    amt=re.search(r"INR\s?[\d,]+",hit) if hit else None
    dt=[e["text"] for e in entities(hit or "") if e["label"]=="DATE"]
    status="fully paid" if re.search(r"paid in full|completed in full",t,re.I) else "partially paid" if re.search(r"only INR|remains unpaid",t) else "needs review"
    return {"status":status,"amount":amt.group() if amt else "missing","date":dt[0] if dt else "missing","evidence":hit or "not found"}
def check_claim(claim,ev):
    f=lambda t:{e["text"] for e in entities(t) if e["label"]!="LAW"}
    miss=f(claim)-f(ev)
    if miss: return "unsupported",f"not in cited text: {', '.join(miss)}"
    neg=lambda t:bool(re.search(r"\b(not|no|never)\b",t,re.I))
    ov=len(set(tok(claim))&set(tok(ev)))/max(1,len(set(tok(claim))))
    if re.search(r"\b(court|proved|established|confirmed|verified)\b",claim,re.I) and not re.search(r"\bcourt\b",ev,re.I):
        return "unsupported","a party statement does not establish this"
    if neg(claim)!=neg(ev) or ov<0.4: return "needs review",f"negation differs or low overlap ({ov:.2f})"
    return "supported",f"values match, word overlap {ov:.2f}"

def minutes(file="client_a_meeting.txt"):
    from transformers import pipeline
    clf=pipeline("text-classification",model=str(M/"roles_tuned"))
    rows=[r for f in("train","dev","public_eval") for r in jl(D/f"meetings/{f}.jsonl") if r["source_file"].endswith(file)]
    prev=""; out=[]
    for sp in rows[0]["spans"]:
        lab=clf({"text":sp["text"],"text_pair":prev},truncation=True)
        lab=lab[0] if isinstance(lab,list) else lab
        out.append({"turn":sp["turn_id"],"speaker":sp["speaker"],"role":lab["label"],"text":sp["text"]}); prev=sp["text"]
    return out

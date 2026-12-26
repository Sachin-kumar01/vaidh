import sys,json,random,numpy as np,pandas as pd,torch,core
random.seed(0); np.random.seed(0); torch.manual_seed(0)
def reranker():
    from sentence_transformers import CrossEncoder,InputExample
    from torch.utils.data import DataLoader
    df=pd.read_csv("pairs.csv",encoding="utf-8-sig"); assert df.label.notna().all(),"Fill every label first"
    val=set(list(dict.fromkeys(df.family))[-3:]); tr,va=df[~df.family.isin(val)],df[df.family.isin(val)]
    def fit(d,hard):
        if not hard:  # ablation: swap hard negatives for random other-question passages
            d=d.copy()
            for i in d.index[d.label==0]: d.loc[i,"passage"]=df[(df.question_id!=d.loc[i,"question_id"])&~df.family.isin(val)].passage.sample(1,random_state=int(i)).iloc[0]
        m=CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2",num_labels=1)
        m.fit(DataLoader([InputExample(texts=[r.question,r.passage],label=float(r.label)) for r in d.itertuples()],shuffle=True,batch_size=8),epochs=2,warmup_steps=5,optimizer_params={"lr":2e-5})
        return m
    def mrr(m):
        out=[]
        for _,g in va.groupby("question_id"):
            o=g.label.values[np.argsort(-m.predict(list(zip(g.question,g.passage))))]
            out.append(next((1/(i+1) for i,l in enumerate(o[:5]) if l==1),0))
        return float(np.mean(out))
    res={}
    for name,hard in [("A",True),("B",False)]:
        res[name]=mrr(fit(tr,hard)); fit(df,hard).save(str(core.M/f"reranker_{name}"))
    print("validation MRR@5",res); json.dump(res,open("reranker_val.json","w"))
def roles():
    from transformers import AutoTokenizer,AutoModelForSequenceClassification as A
    from sklearn.metrics import classification_report
    L="FACT LEGAL_REFERENCE LEGAL_INTERPRETATION DOCUMENT_STATUS ACTION_ITEM DECISION RECOMMENDATION OPEN_QUESTION RISK SCHEDULED_EVENT DEADLINE OTHER".split()
    def load(s):
        X=[]
        for r in core.jl(core.D/f"meetings/{s}.jsonl"):
            prev=""
            for p in r["spans"]: X.append((p["text"],prev,L.index(p["label"]))); prev=p["text"]
        return X
    tk=AutoTokenizer.from_pretrained("distilbert-base-uncased")
    m=A.from_pretrained("distilbert-base-uncased",num_labels=12,id2label=dict(enumerate(L)),label2id={l:i for i,l in enumerate(L)})
    enc=lambda b:tk([x[0] for x in b],[x[1] for x in b],padding=True,truncation=True,max_length=128,return_tensors="pt")
    def pred(X):
        m.eval()
        with torch.no_grad(): return [i for k in range(0,len(X),32) for i in m(**enc(X[k:k+32])).logits.argmax(1).tolist()]
    def report(X,name):
        t=classification_report([x[2] for x in X],pred(X),labels=range(12),target_names=L,zero_division=0); print(name,t); open(name+".txt","w").write(t)
    tr,dev,te=load("train"),load("dev"),load("public_eval")
    report(te,"roles_initial"); opt=torch.optim.AdamW(m.parameters(),3e-5); best=-1
    from sklearn.metrics import f1_score
    for ep in range(4):
        m.train(); random.shuffle(tr)
        for k in range(0,len(tr),16):
            b=tr[k:k+16]; m(**enc(b),labels=torch.tensor([x[2] for x in b])).loss.backward(); opt.step(); opt.zero_grad()
        f=f1_score([x[2] for x in dev],pred(dev),labels=range(12),average="macro",zero_division=0); print("epoch",ep,"dev macro-F1",f)
        if f>best: best=f; m.save_pretrained(core.M/"roles_tuned"); tk.save_pretrained(core.M/"roles_tuned")
    m=A.from_pretrained(core.M/"roles_tuned"); report(te,"roles_tuned")
{"reranker":reranker,"roles":roles}[sys.argv[1]]()

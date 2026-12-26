import json,fitz,streamlit as st, pandas as pd, core, files as store
st.set_page_config(page_title="Vaidh",layout="wide"); st.title("Vaidh")
matter=st.sidebar.selectbox("Client",["matter-a","matter-b"])
S=st.cache_resource(core.Search)
t1,t2,t3,t4=st.tabs(["Documents","Search","Compare & claims","Minutes"])
with t1:
    up=st.file_uploader("PDF",type="pdf"); pg=st.number_input("Page",1); lang=st.selectbox("OCR language",["eng","hin"])
    if up:
        try:
            text,method,h=core.extract(up.getvalue(),pg,lang)
            seen=st.session_state.setdefault("h_"+matter,{})
            if h in seen and seen[h]!=up.name: st.warning(f"Identical content to {seen[h]}")
            seen.setdefault(h,up.name); st.caption(f"{method} | {h[:12]}"); st.text_area("Text",text,height=300); st.dataframe(core.entities(text))
        except Exception as e: st.error(str(e))
with t2:
    petition=core.matter_text(matter,"petition.pdf") if matter=="matter-a" else ""
    dq="Can a contractor claim unpaid money if they dispute the no-dues certificate they signed?" if "no-dues" in petition else ""
    q=st.text_input("Question",dq); m=st.radio("Method",["hybrid","sparse","dense"],horizontal=True); g=st.checkbox("Graph"); rr=st.checkbox("Reranker",True)
    if st.button("Search") and q:
        res=S().search(q,m,graph=g)
        if rr: res=core.rerank(q,res)
        a=core.answer(q,res)
        st.subheader("Answer")
        if not a: st.info("Supplied sources are insufficient.")
        for i,(s,r) in enumerate(a,1): st.write(f"{s} [{i}: {r['document_id']}]")
        for r in res[:10]:
            with st.expander(f"{r['title']} | {r['document_id']} [{r['start']}:{r['end']}] {r.get('via','')}"): st.write(r["text"])
with t3:
    files=sorted(p.name for p in (core.D/"matters"/matter).glob("*.pdf"))
    a=st.selectbox("Document 1",files,key="a"+matter); b=st.selectbox("Document 2",files,index=1,key="b"+matter)
    x,y=(core.payment(core.matter_text(matter,f)) for f in (a,b))
    st.table(pd.DataFrame({a:x,b:y}))
    if x["amount"]!=y["amount"]: st.warning("Amounts disagree. These are party statements, not verified facts.")
    for f in (a,b):
        with st.expander("Source: "+f+" (page 1)"): st.text(core.matter_text(matter,f))
    if "response_v1.pdf" in (a,b) and "response_v2.pdf" in files: st.info("A newer reply (response_v2.pdf) exists.")
    claim=st.text_input("Claim",key="c"+matter); ev=st.text_area("Cited sentence",key="e"+matter)
    if claim and ev: st.write(core.check_claim(claim,ev))
with t4:
    if matter!="matter-a": st.info("No meeting for this client.")
    elif not (core.M/"roles_tuned"/"model.safetensors").exists(): st.error("Model missing: run python train.py roles")
    else:
        df=pd.DataFrame(core.minutes()); st.dataframe(df)
        for role,g in df.groupby("role"):
            if role!="OTHER": st.subheader(role); [st.write(f"- {r.text} ({r.speaker}, {r.turn})") for r in g.itertuples()]

with t1:
    st.subheader("Versions (old links stay)")
    if up:
        try: st.write(store.add(matter,up.name,up.getvalue())[1])
        except OSError as e: st.error(str(e))
    for r in store.history(matter):
        st.download_button(f"{r['name']} v{r['version']} {r['sha'][:8]}",store.old(matter,r["sha"]),r["name"],key=r["sha"])
    st.subheader("Sample PDF pages (text linked to page)")
    req=json.loads((core.D/"required_inputs.json").read_text())["pdf_processing_samples"]
    opts=[(s["path"],p) for s in req for p in s["pages"]]
    path,p=st.selectbox("Source",opts,format_func=lambda o:f"{o[0].split('/')[-1]} p{o[1]}")
    data=(core.D.parent/path).read_bytes()
    l,r=st.columns(2)
    l.image(fitz.open(stream=data,filetype="pdf")[p-1].get_pixmap(dpi=110).tobytes("png"))
    try: r.text(core.extract(data,p,"hin+eng" if "_hi" in path else "eng")[0])
    except Exception as e: r.error(str(e))

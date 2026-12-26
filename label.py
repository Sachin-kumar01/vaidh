import pandas as pd
df=pd.read_csv("pairs.csv",encoding="utf-8-sig",dtype=str)
for i,r in df.iterrows():
    if r.label in ("0","1") and isinstance(r.reason,str): continue
    print(f"\n===== Row {i+1}/{len(df)} =====\nQUESTION: {r.question}\n\n{r.passage}\n")
    a=""
    while a not in ("0","1","q"): a=input("Answers the question? 1=yes 0=no q=quit: ").strip()
    if a=="q": break
    why=""
    while not why: why=input("Reason (short): ").strip()
    df.loc[i,["label","reason"]]=a,why
    df.to_csv("pairs.csv",index=False,encoding="utf-8-sig")
print("Left:",(~df.label.isin(["0","1"])).sum())

import pandas as pd
d=pd.read_csv("pairs.csv",encoding="utf-8-sig",dtype=str)
# Questions that did not match their case family: reworded to fit the passages
Q={"T4":"Is a lawyers' strike or court boycott treated as contempt or professional misconduct?",
"T7":"What happens to the membership right of a defaulting stock exchange member?",
"T8":"At what interest rate was the settlement of the bank's decretal dues recorded?",
"T9":"Can an appellate court grant specific performance without an appeal or cross-objection?",
"T10":"When is a contract with an electricity board treated as a statutory contract?"}
for k,v in Q.items(): d.loc[d.question_id==k,"question"]=v
Z="does not answer the question: "
L={19:(1,"says boycott is contempt and professional misconduct"),
20:(0,Z+"duties towards courts in general"),21:(0,Z+"steps taken to handle strikes"),
22:(0,Z+"court directions and meetings history"),23:(0,Z+"attacks on judges, not strikes"),
24:(0,Z+"facts about a tax officer"),
35:(0,Z+"rectification under section 26"),36:(0,Z+"only dismissal order and judges"),
37:(1,"rules: membership auctioned, forfeited right vests in exchange"),
38:(0,Z+"pro-rata distribution of assets"),
39:(1,"forfeited membership restored on readmission or nominated"),
40:(0,Z+"distribution of card money"),41:(0,Z+"powers to make bye-laws"),42:(0,Z+"only disposal order"),
43:(1,"records settlement at 12 percent instead of 18"),
44:(0,Z+"original 18 percent claim and facts"),45:(0,Z+"instalment and sentence consequences"),
46:(0,Z+"negotiation before the settlement was recorded"),47:(0,Z+"background of criminal appeal"),
48:(0,Z+"facts of dishonoured cheques"),
49:(0,Z+"raises the issue but gives no holding on it"),50:(0,Z+"case history of the suits"),
51:(1,"holds appellate court lacked jurisdiction without cross appeal"),
52:(0,Z+"points framed by high court"),53:(0,Z+"parties' contentions"),54:(0,Z+"res judicata"),
55:(1,"explains when a contract becomes statutory"),
56:(1,"PPAs statutory only for statutory terms"),57:(0,Z+"reasonableness of tariff criteria"),
58:(1,"rejects that the PPAs are statutory contracts"),59:(0,Z+"final order"),
60:(0,Z+"escrow and financial closure facts")}
for row,(lab,why) in L.items():
    d.loc[row-1,["label","reason"]]=str(lab),why
d.to_csv("pairs.csv",index=False,encoding="utf-8-sig")
print("Empty:",d.label.isna().sum()); print(d.groupby("question_id",sort=False).label.apply(lambda s:(s=="1").sum()))

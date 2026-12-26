import pandas as pd
d=pd.read_csv("pairs.csv",encoding="utf-8-sig",dtype=str)
Q={"T3":"Is a lawyers' strike or court boycott treated as contempt or professional misconduct?",
"T4":"When does the limitation period begin for a money claim?",
"T6":"What happens to the membership right of a defaulting stock exchange member?",
"T7":"At what interest rate was the settlement of the bank's decretal dues recorded?",
"T8":"Can an appellate court grant specific performance without an appeal or cross-objection?",
"T9":"When is a contract with an electricity board treated as a statutory contract?"}
for k,v in Q.items(): d.loc[d.question_id==k,"question"]=v
d.to_csv("pairs.csv",index=False,encoding="utf-8-sig")
for k,g in d.groupby("question_id",sort=False): print(k,g.question.iloc[0])
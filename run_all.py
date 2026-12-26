import subprocess,sys,pandas as pd
from pathlib import Path
def go(*a): print(">>",*a); subprocess.run([sys.executable,*a],check=True)
if not Path("pairs.csv").exists(): go("make_pairs.py")
if pd.read_csv("pairs.csv",encoding="utf-8-sig").label.isna().any(): sys.exit("Fill label+reason in pairs.csv, then run again.")
go("tests.py"); go("ocr_eval.py")
if not Path("graph_records.csv").exists(): go("graph_review.py")
go("bench.py"); go("train.py","reranker"); go("train.py","roles"); go("evaluate.py"); go("report.py")

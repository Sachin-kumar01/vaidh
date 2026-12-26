import core,files
a=core.payment(core.matter_text("matter-a","petition.pdf")); assert a["date"]=="missing"
try: core.matter_text("matter-b","../matter-a/petition.pdf"); raise SystemExit("FAIL: client leak")
except FileNotFoundError: print("PASS client isolation")
try: core.extract(b"broken"); raise SystemExit("FAIL")
except RuntimeError as e: print("PASS bad PDF:",e)
files.add("test","x.pdf",b"1"); assert files.add("test","y.pdf",b"1")[1]=="duplicate"; print("PASS duplicate, missing date")

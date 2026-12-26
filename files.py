import json,time,hashlib,core
def add(client,name,data):
    """versioned store; old versions are never deleted"""
    d=core.C/"files"/client; d.mkdir(parents=True,exist_ok=True); f=d/"index.json"
    ix=json.loads(f.read_text()) if f.exists() else []
    h=hashlib.sha256(data).hexdigest()
    dup=next((r for r in ix if r["sha"]==h),None)
    if dup: return dup,"duplicate"
    r={"name":name,"version":1+sum(x["name"]==name for x in ix),"sha":h,"added":time.strftime("%F %T")}
    (d/h).write_bytes(data); f.write_text(json.dumps(ix+[r],indent=1)); return r,"added"
def history(client):
    f=core.C/"files"/client/"index.json"; return json.loads(f.read_text()) if f.exists() else []
def old(client,sha): return (core.C/"files"/client/sha).read_bytes()

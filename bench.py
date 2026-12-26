import time,json,psutil,core
def run():
    t=time.time(); core.Search(); return {"sec":round(time.time()-t,1),"rss_mb":psutil.Process().memory_info().rss//2**20}
(core.C/"emb.npy").unlink(missing_ok=True)
r={"before_no_cache":run(),"after_cache":run()}; print(r); json.dump(r,open("bench.json","w"),indent=1)

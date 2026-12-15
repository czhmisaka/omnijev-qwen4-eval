import json,time,statistics,urllib.request,urllib.error,threading
def post(base,key,payload,timeout=180):
    req=urllib.request.Request(base.rstrip("/")+"/chat/completions",data=json.dumps(payload).encode(),method="POST")
    req.add_header("Content-Type","application/json"); req.add_header("Authorization","Bearer "+key)
    t0=time.time()
    try:
        d=json.loads(urllib.request.urlopen(req,timeout=timeout).read())
        return time.time()-t0,d
    except Exception as e:
        return None,str(e)[:120]

ARMS=[("qwen4","http://127.0.0.1:8096/v1","<LOCAL-API-KEY>","qwen4-35b-a3b"),
      ("27b","http://127.0.0.1:8086/v1","oYyvjE8TWxA_6E9sUOxFUewWfPe9v3FQqb1Hg2-Ark8","qwen3.8-27b")]
PROMPT="用三段话解释什么是 Transformer 的自注意力机制，包括数学形式与复杂度。"
for name,base,key,model in ARMS:
    for mode in ("think_on","think_off"):
        ct={} if name=="27b" and mode=="think_off" else {}
        extra={}
        if name=="27b":
            if mode=="think_off": extra={"chat_template_kwargs":{"enable_thinking":False}}
        else:
            if mode=="think_off": extra={"chat_template_kwargs":{"enable_thinking":False}}
        rows=[]
        for i in range(4):
            p={"model":model,"messages":[{"role":"user","content":PROMPT}],"max_tokens":1024,
               "temperature":1.0 if name=="qwen4" else 0.7,"top_p":0.95 if name=="qwen4" else 0.8,
               "top_k":20}
            p.update(extra)
            el,d=post(base,key,p)
            if el is None: rows.append(("ERR",d)); continue
            u=d["usage"]
            rows.append((u.get("completion_tokens",0),el,u.get("prompt_tokens",0)))
        ok=[r for r in rows if r[0]!="ERR"]
        if ok:
            tps=[c/el for c,el,_ in ok]
            print("%-6s %-9s n=%d tok/次=%.0f 单次耗时 p50=%.1fs 吞吐=%.0f tok/s"%(
                name,mode,len(ok),statistics.median([c for c,_,_ in ok]),
                statistics.median([el for _,el,_ in ok]),
                statistics.median(tps)))
        else:
            print(name,mode,"全部失败:",rows[0][1])

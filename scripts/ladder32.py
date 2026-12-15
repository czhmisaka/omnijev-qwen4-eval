#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""并发阶梯扩测 c=1/4/8/16/32。
🔴 前提：两端 max-num-seqs 必须 ≥32，否则高并发档测的是「排队」不是吞吐。
   Qwen4 默认配 8、27B 配 16 —— 所以本脚本会报告每档是否触到服务端上限。"""
import json, time, statistics, threading, sys, urllib.request

ARMS = {
    "qwen4": dict(base="http://127.0.0.1:8096/v1", key="<LOCAL-API-KEY>", model="qwen4-35b-a3b"),
    "27b": dict(base="http://127.0.0.1:8086/v1",
                key="oYyvjE8TWxA_6E9sUOxFUewWfPe9v3FQqb1Hg2-Ark8", model="qwen3.8-27b"),
}
SAMPLING = {"qwen4": dict(temperature=1.0, top_p=0.95, top_k=20),
            "27b": dict(temperature=0.7, top_p=0.8, top_k=20)}
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}
MAXTOK = 256


def stream(arm, payload, timeout=900):
    a = ARMS[arm]
    req = urllib.request.Request(a["base"] + "/chat/completions",
                                 data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + a["key"])
    t0 = time.time(); ttft = None; usage = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                if not raw.startswith(b"data:"): continue
                line = raw[5:].strip()
                if line == b"[DONE]": break
                try: d = json.loads(line)
                except Exception: continue
                if ttft is None: ttft = time.time() - t0
                if d.get("usage"): usage = d["usage"]
    except Exception as ex:
        return None, "%s: %s" % (type(ex).__name__, str(ex)[:100]), {}
    return (ttft, time.time() - t0), None, usage


def ladder(arm, conc, rounds=2):
    a = ARMS[arm]
    rows = []
    for _ in range(rounds):
        outs = [None] * conc
        def one(i):
            p = {"model": a["model"],
                 "messages": [{"role": "user",
                               "content": "用一段话解释什么是反向传播（编号%d）。" % i}],
                 "max_tokens": MAXTOK, "stream": True,
                 "stream_options": {"include_usage": True}}
            p.update(SAMPLING[arm]); p.update(NOTHINK)
            outs[i] = stream(arm, p)
        t0 = time.time()
        ths = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
        [t.start() for t in ths]; [t.join() for t in ths]
        wall = time.time() - t0
        ok = [o for o in outs if o and o[0]]
        if not ok:
            rows.append(None); continue
        toks = sum(u.get("completion_tokens", 0) for _, _, u in ok)
        ttfts = [tt for (tt, _), _, _ in ok]
        per = [u.get("completion_tokens", 0) / el for (tt, el), _, u in ok if el]
        rows.append(dict(agg=toks / wall, per=statistics.median(per) if per else 0,
                         ttft=statistics.median(ttfts) if ttfts else 0,
                         ttft_max=max(ttfts) if ttfts else 0,
                         wall=wall, n_ok=len(ok)))
    good = [r for r in rows if r]
    if not good:
        print("  %-6s c=%-3d 全部失败" % (arm, conc), flush=True)
        return None
    agg = statistics.median(r["agg"] for r in good)
    per = statistics.median(r["per"] for r in good)
    tt = statistics.median(r["ttft"] for r in good)
    ttm = max(r["ttft_max"] for r in good)
    print("  %-6s c=%-3d 聚合=%7.1f tok/s  单请求=%6.1f  TTFT p50=%5.2fs max=%5.2fs  墙钟=%5.1fs  ok=%d/%d"
          % (arm, conc, agg, per, tt, ttm, good[-1]["wall"], good[-1]["n_ok"], conc), flush=True)
    return dict(conc=conc, agg=agg, per=per, ttft=tt, ttft_max=ttm)


def main():
    arms = sys.argv[1].split(",") if len(sys.argv) > 1 else ["qwen4", "27b"]
    levels = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 4, 8, 16, 32]
    res = {}
    for arm in arms:
        print("== %s ==" % arm, flush=True)
        res[arm] = [r for r in (ladder(arm, c) for c in levels) if r]
    json.dump(res, open("/data/q4eval/ladder32.json", "w"), indent=2)
    print("\n→ /data/q4eval/ladder32.json")

if __name__ == "__main__":
    main()

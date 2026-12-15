#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TP2 vs TP1 聚合吞吐对照：只测 decode 阶梯 + prefill，其余与 fullbench 一致。"""
import json, time, statistics, threading, urllib.request, urllib.error, sys

ENDPOINTS = {
    "tp1": dict(base="http://127.0.0.1:8096/v1", key="<LOCAL-API-KEY>", model="qwen4-35b-a3b"),
    "tp2": dict(base="http://127.0.0.1:8097/v1", key="<LOCAL-API-KEY>", model="qwen4-tp2"),
}
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20)
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}


def stream(ep, payload, timeout=600):
    e = ENDPOINTS[ep]
    req = urllib.request.Request(e["base"] + "/chat/completions",
                                 data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + e["key"])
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
        return None, "%s: %s" % (type(ex).__name__, str(ex)[:120]), {}
    return (ttft, time.time() - t0), None, usage


def blocking(ep, payload, timeout=600):
    e = ENDPOINTS[ep]
    req = urllib.request.Request(e["base"] + "/chat/completions",
                                 data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + e["key"])
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return time.time() - t0, d.get("usage") or {}
    except Exception as ex:
        return None, {"err": "%s: %s" % (type(ex).__name__, str(ex)[:120])}


def ladder(ep, conc, max_tokens=256):
    e = ENDPOINTS[ep]
    outs = [None] * conc
    def one(i):
        p = {"model": e["model"],
             "messages": [{"role": "user", "content": "用一段话解释什么是反向传播（编号%d）。" % i}],
             "max_tokens": max_tokens, "stream": True,
             "stream_options": {"include_usage": True}}
        p.update(SAMPLING); p.update(NOTHINK)
        outs[i] = stream(ep, p)
    t0 = time.time()
    ths = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
    [t.start() for t in ths]; [t.join() for t in ths]
    wall = time.time() - t0
    ok = [o for o in outs if o and o[0]]
    if not ok:
        print("  %-4s c=%-2d 全部失败: %s" % (ep, conc, outs[0][1] if outs[0] else "?"), flush=True)
        return None
    toks = sum(u.get("completion_tokens", 0) for _, _, u in ok)
    ttfts = [tt for (tt, _), _, _ in ok]
    per = [u.get("completion_tokens", 0) / el for (tt, el), _, u in ok if el]
    r = dict(conc=conc, agg=toks / wall, per=statistics.median(per) if per else 0,
             ttft=statistics.median(ttfts) if ttfts else 0, wall=wall)
    print("  %-4s c=%-2d 聚合=%6.1f tok/s  单请求=%5.1f  TTFT=%.2fs  wall=%.1fs"
          % (ep, conc, r["agg"], r["per"], r["ttft"], r["wall"]), flush=True)
    return r


FILLER = "在这个段落里我们讨论一些无关的技术细节。" * 8 + "\n"
def prefill(ep, target):
    e = ENDPOINTS[ep]
    hay = FILLER * int(target * 1.5 / len(FILLER))
    p = {"model": e["model"],
         "messages": [{"role": "user", "content": hay + "\n\n这段文本主要讲什么？一句话。"}],
         "max_tokens": 32}
    p.update(SAMPLING); p.update(NOTHINK)
    el, usage = blocking(ep, p)
    pt = usage.get("prompt_tokens", 0)
    if el and pt:
        print("  %-4s prefill %d tok → %.0f tok/s (%.1fs)" % (ep, pt, pt / el, el), flush=True)
        return pt / el
    print("  %-4s prefill 失败 %s" % (ep, usage.get("err")), flush=True)
    return None


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "tp2"
    print("== decode 阶梯 ==")
    for c in (1, 4, 8):
        ladder(which, c)
    print("== prefill ==")
    for t in (4000, 12000):
        prefill(which, t)

if __name__ == "__main__":
    main()

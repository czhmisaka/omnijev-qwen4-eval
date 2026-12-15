#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""24GB 预算下的单卡对比。
27B NVFP4：s169 48G 卡上用 --gpu-memory-utilization 0.45（=21.6GB）等效真实 24G 卡。
Qwen4：FP8 权重 39.7GB 装不下 24G ⇒ 本脚本只跑 27B，Qwen4 侧需 GGUF 4-bit（另测）。
"""
import json, time, statistics, threading, sys, urllib.request

ARM = dict(base="http://127.0.0.1:8098/v1",
           key="oYyvjE8TWxA_6E9sUOxFUewWfPe9v3FQqb1Hg2-Ark8",
           model="qwen3.8-27b-24g",
           sampling=dict(temperature=0.7, top_p=0.8, top_k=20))
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}
FILLER = "在这个段落里我们讨论一些无关的技术细节。" * 8 + "\n"


def stream(payload, timeout=900):
    req = urllib.request.Request(ARM["base"] + "/chat/completions",
                                 data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + ARM["key"])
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


def blocking(payload, timeout=900):
    req = urllib.request.Request(ARM["base"] + "/chat/completions",
                                 data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + ARM["key"])
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return time.time() - t0, d.get("usage") or {}
    except Exception as ex:
        return None, {"err": "%s: %s" % (type(ex).__name__, str(ex)[:120])}


def ladder(conc, max_tokens=256, rounds=2):
    rows = []
    for _ in range(rounds):
        outs = [None] * conc
        def one(i):
            p = {"model": ARM["model"],
                 "messages": [{"role": "user", "content": "用一段话解释什么是反向传播（编号%d）。" % i}],
                 "max_tokens": max_tokens, "stream": True,
                 "stream_options": {"include_usage": True}}
            p.update(ARM["sampling"]); p.update(NOTHINK)
            outs[i] = stream(p)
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
                         wall=wall, n_ok=len(ok)))
    good = [r for r in rows if r]
    if not good:
        print("  c=%-3d 全部失败" % conc, flush=True); return None
    agg = statistics.median(r["agg"] for r in good)
    per = statistics.median(r["per"] for r in good)
    tt = statistics.median(r["ttft"] for r in good)
    print("  c=%-3d 聚合=%7.1f tok/s  单请求=%6.1f  TTFT p50=%5.2fs  ok=%d/%d"
          % (conc, agg, per, tt, good[-1]["n_ok"], conc), flush=True)
    return dict(conc=conc, agg=agg, per=per, ttft=tt)


def make_prompt(target, salt=""):
    n = max(1, int(target * 1.5 / len(FILLER)))
    return FILLER * n + "\n\n" + salt + "这段文本主要讲什么？一句话。"


def prefill_single(target, rounds=3):
    rows = []
    for _ in range(rounds):
        p = {"model": ARM["model"], "messages": [{"role": "user", "content": make_prompt(target)}],
             "max_tokens": 32}
        p.update(ARM["sampling"]); p.update(NOTHINK)
        el, u = blocking(p)
        if el and u.get("prompt_tokens"):
            rows.append((u["prompt_tokens"], el))
    if not rows:
        print("  prefill %dK 失败" % (target // 1000), flush=True); return None
    pt = statistics.median(r[0] for r in rows); el = statistics.median(r[1] for r in rows)
    print("  prompt=%5d tok  墙钟=%5.2fs  prefill=%6.0f tok/s" % (pt, el, pt / el), flush=True)
    return dict(prompt_tokens=pt, wall=el, tok_s=pt / el)


def prefill_conc(conc, target=9000):
    outs = [None] * conc
    def one(i):
        p = {"model": ARM["model"],
             "messages": [{"role": "user", "content": make_prompt(target, "（第%d份）" % i)}],
             "max_tokens": 32}
        p.update(ARM["sampling"]); p.update(NOTHINK)
        outs[i] = blocking(p)
    ths = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
    [t.start() for t in ths]; [t.join() for t in ths]
    ok = [(el, u) for el, u in outs if el and u.get("prompt_tokens")]
    if not ok:
        print("  并发 prefill c=%-3d 全部失败" % conc, flush=True); return None
    tot = sum(u["prompt_tokens"] for _, u in ok)
    slow = max(el for el, _ in ok)
    print("  c=%-3d 合计=%7d tok  批墙钟=%6.2fs  聚合prefill=%7.0f tok/s  ok=%d/%d"
          % (conc, tot, slow, tot / slow, len(ok), conc), flush=True)
    return dict(conc=conc, total=tot, wall=slow, tok_s=tot / slow)


def main():
    res = {"decode": [], "prefill_single": [], "prefill_conc": []}
    print("== 27B @ 21.6GB 预算 · decode 阶梯 ==", flush=True)
    for c in (1, 4, 8, 16):
        r = ladder(c)
        if r: res["decode"].append(r)
    print("\n== prefill 单请求 ==", flush=True)
    for t in (4000, 9000, 14000):
        r = prefill_single(t)
        if r: res["prefill_single"].append(r)
    print("\n== prefill 并发 ==", flush=True)
    for c in (1, 4, 8, 16):
        r = prefill_conc(c)
        if r: res["prefill_conc"].append(r)
    json.dump(res, open("/data/q4eval/bench_27b_24g.json", "w"), indent=2)
    print("\n→ /data/q4eval/bench_27b_24g.json")

if __name__ == "__main__":
    main()

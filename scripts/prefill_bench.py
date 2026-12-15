#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prefill 专项：单请求 + 并发 prefill 阶梯。
r2 三查是 prefill 主导（prompt 9–15K token、输出仅 ~69 token），所以要单独量。
测法：长 prompt（~9K / ~14K token）+ max_tokens=32，让时间几乎全花在 prefill 上。
并发 prefill：N 个长 prompt 同时发，看聚合 prefill 吞吐（prompt_tokens 合计 / 墙钟）。
"""
import json, time, statistics, threading, urllib.request

ARMS = {
    "qwen4": dict(base="http://127.0.0.1:8096/v1", key="<LOCAL-API-KEY>", model="qwen4-35b-a3b",
                  sampling=dict(temperature=1.0, top_p=0.95, top_k=20)),
    "27b": dict(base="http://127.0.0.1:8086/v1",
                key="oYyvjE8TWxA_6E9sUOxFUewWfPe9v3FQqb1Hg2-Ark8", model="qwen3.8-27b",
                sampling=dict(temperature=0.7, top_p=0.8, top_k=20)),
}
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}
FILLER = "在这个段落里我们讨论一些无关的技术细节。" * 8 + "\n"


def make_prompt(target_tokens, salt=""):
    n = max(1, int(target_tokens * 1.5 / len(FILLER)))
    return FILLER * n + "\n\n" + salt + "这段文本主要讲什么？一句话。"


def blocking(arm, payload, timeout=900):
    a = ARMS[arm]
    req = urllib.request.Request(a["base"] + "/chat/completions",
                                 data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + a["key"])
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return time.time() - t0, d.get("usage") or {}
    except Exception as ex:
        return None, {"err": "%s: %s" % (type(ex).__name__, str(ex)[:100])}


def single(arm, target, rounds=3):
    a = ARMS[arm]
    rows = []
    for _ in range(rounds):
        p = {"model": a["model"], "messages": [{"role": "user", "content": make_prompt(target)}],
             "max_tokens": 32}
        p.update(a["sampling"]); p.update(NOTHINK)
        el, u = blocking(arm, p)
        if el and u.get("prompt_tokens"):
            rows.append((u["prompt_tokens"], el, u.get("completion_tokens", 0)))
    if not rows:
        print("  %-6s 单请求 %dK: 失败" % (arm, target // 1000), flush=True)
        return None
    pt = statistics.median(r[0] for r in rows)
    el = statistics.median(r[1] for r in rows)
    ct = statistics.median(r[2] for r in rows)
    # 扣掉 decode 时间（output 32 token 用 c=1 的 decode 速率估）——保守起见同时给不扣的
    print("  %-6s 单请求 prompt=%5d tok  墙钟=%5.2fs  prefill=%6.0f tok/s  (输出 %d tok)"
          % (arm, pt, el, pt / el, ct), flush=True)
    return dict(prompt_tokens=pt, wall=el, tok_s=pt / el, out=ct)


def concurrent(arm, conc, target=9000):
    a = ARMS[arm]
    outs = [None] * conc
    def one(i):
        p = {"model": a["model"],
             "messages": [{"role": "user", "content": make_prompt(target, "（第%d份）" % i)}],
             "max_tokens": 32}
        p.update(a["sampling"]); p.update(NOTHINK)
        outs[i] = blocking(arm, p)
    t0 = time.time()
    ths = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
    [t.start() for t in ths]; [t.join() for t in ths]
    wall = time.time() - t0
    ok = [(el, u) for el, u in outs if el and u.get("prompt_tokens")]
    if not ok:
        print("  %-6s 并发 %-3d: 全部失败" % (arm, conc), flush=True)
        return None
    tot = sum(u["prompt_tokens"] for _, u in ok)
    # 墙钟按最慢那个算（并发批次的完成时间）
    slowest = max(el for el, _ in ok)
    print("  %-6s 并发 c=%-3d prompt合计=%7d tok  批墙钟=%6.2fs  聚合prefill=%7.0f tok/s  ok=%d/%d"
          % (arm, conc, tot, slowest, tot / slowest, len(ok), conc), flush=True)
    return dict(conc=conc, total=tot, wall=slowest, tok_s=tot / slowest)


def main():
    res = {"single": {}, "concurrent": {}}
    print("== 单请求 prefill（3 次中位）==", flush=True)
    for arm in ARMS:
        res["single"][arm] = [r for r in (single(arm, t) for t in (4000, 9000, 14000)) if r]
    print("\n== 并发 prefill 阶梯（每请求 ~9K token）==", flush=True)
    for arm in ARMS:
        res["concurrent"][arm] = [r for r in (concurrent(arm, c) for c in (1, 4, 8, 16)) if r]
    json.dump(res, open("/data/q4eval/prefill.json", "w"), indent=2)
    print("\n→ /data/q4eval/prefill.json")

if __name__ == "__main__":
    main()

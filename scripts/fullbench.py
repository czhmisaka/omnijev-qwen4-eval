#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全面性能/资源基准：Qwen4-35B-A3B FP8 vs Qwen3.8-27B NVFP4（同一台 s169，各占一张 4090）。
测项：A 解码并发阶梯 c=1/4/8 | B 长 prompt prefill 吞吐 | C 长上下文 needle 8K/24K | D 资源足迹
"""
import json, time, statistics, threading, sys, os, urllib.request, urllib.error

ARMS = {
    "qwen4": dict(base="http://127.0.0.1:8096/v1", key="<LOCAL-API-KEY>", model="qwen4-35b-a3b",
                  ctx=32768, sampling=dict(temperature=1.0, top_p=0.95, top_k=20),
                  nothink={"chat_template_kwargs": {"enable_thinking": False}}),
    "27b": dict(base="http://127.0.0.1:8086/v1", key="oYyvjE8TWxA_6E9sUOxFUewWfPe9v3FQqb1Hg2-Ark8",
                model="qwen3.8-27b", ctx=65536, sampling=dict(temperature=0.7, top_p=0.8, top_k=20),
                nothink={"chat_template_kwargs": {"enable_thinking": False}}),
}

def post_stream(arm, payload, timeout=600):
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
    except urllib.error.HTTPError as e:
        return None, "HTTP %d %s" % (e.code, e.read()[:200].decode("utf-8","replace")), {}
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, e), {}
    return (ttft, time.time() - t0), None, usage

def post_blocking(arm, payload, timeout=600):
    a = ARMS[arm]
    req = urllib.request.Request(a["base"] + "/chat/completions",
                                 data=json.dumps(payload).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + a["key"])
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        msg = (d.get("choices") or [{}])[0].get("message") or {}
        return time.time() - t0, (msg.get("content") or ""), d.get("usage") or {}
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, str(e)[:200]), {}

# ───────────────────────────── A 并发阶梯
def ladder(arm, conc, max_tokens=256, rounds=2):
    a = ARMS[arm]
    res = []
    for rd in range(rounds):
        outs = [None] * conc
        def one(i):
            p = {"model": a["model"],
                 "messages": [{"role": "user", "content": "用一段话解释什么是反向传播（编号%d）。" % i}],
                 "max_tokens": max_tokens, "stream": True,
                 "stream_options": {"include_usage": True}}
            p.update(a["sampling"]); p.update(a["nothink"])
            outs[i] = post_stream(arm, p)
        t0 = time.time()
        ths = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
        [t.start() for t in ths]; [t.join() for t in ths]
        wall = time.time() - t0
        ok = [o for o in outs if o and o[0]]
        toks = sum(u.get("completion_tokens", 0) for _, _, u in ok)
        ttfts = [tt for (tt, _), _, _ in ok]
        perreq = [ct / (el) for (tt, el), _, u in ok for ct in [u.get("completion_tokens", 0)] if el]
        res.append(dict(conc=conc, wall=wall, agg_tok_s=toks / wall,
                        ttft_p50=statistics.median(ttfts) if ttfts else None,
                        perreq_tok_s=statistics.median(perreq) if perreq else None))
    r = res[-1]
    print("  %-6s c=%-2d 聚合=%6.1f tok/s  单请求=%5.1f tok/s  TTFT p50=%.2fs" %
          (arm, r["conc"], r["agg_tok_s"], r["perreq_tok_s"] or 0, r["ttft_p50"] or 0), flush=True)
    return r

# ───────────────────────────── B prefill 吞吐
FILLER = "在这个段落里我们讨论一些无关的技术细节。" * 8 + "\n"
def prefill(arm, target_tokens):
    a = ARMS[arm]
    hay = FILLER * int(target_tokens * 1.5 / len(FILLER))
    p = {"model": a["model"],
         "messages": [{"role": "user", "content": hay + "\n\n这段文本主要讲什么？一句话。"}],
         "max_tokens": 32}
    p.update(a["sampling"]); p.update(a["nothink"])
    el, out, usage = post_blocking(arm, p)
    pt = usage.get("prompt_tokens", 0)
    if el and pt:
        print("  %-6s prefill %d tok → %.1f tok/s (墙钟 %.1fs)" % (arm, pt, pt / el, el), flush=True)
        return dict(prompt_tokens=pt, tok_s=pt / el)
    print("  %-6s prefill 失败: %s" % (arm, out), flush=True)
    return None

# ───────────────────────────── C 长上下文 needle（greedy）
NEEDLES = [("张伟的工号是 A7742。", "张伟的工号是多少？只回答工号。", "A7742"),
           ("会议室密码是 5 9 1 3。", "会议室密码是多少？只回答数字。", "5913")]
def needle(arm, ctx_len):
    a = ARMS[arm]
    hits = 0
    for nd, q, want in NEEDLES:
        per = len(FILLER)
        n_units = max(1, int(ctx_len * 1.5 / per))
        half = n_units // 2
        hay = FILLER * half + "\n【关键信息】" + nd + "\n" + FILLER * (n_units - half)
        p = {"model": a["model"], "messages": [{"role": "user", "content": hay + "\n\n" + q}],
             "max_tokens": 64, "temperature": 0.0}
        p.update(a["nothink"])
        el, out, usage = post_blocking(arm, p)
        hit = want.replace(" ", "") in out.replace(" ", "")
        hits += hit
        print("  %-6s ctx=%d %s: %s (%.1fs, prompt=%s)" %
              (arm, ctx_len, want, "HIT" if hit else "MISS", el or -1, usage.get("prompt_tokens")), flush=True)
    return hits

# ───────────────────────────── D 资源足迹
def footprint(arm, host_pid_hint):
    try:
        import subprocess
        # 找 vllm EngineCore RSS
        out = subprocess.run(["bash", "-c",
            "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader; "
            "echo ---; free -g | head -2"], capture_output=True, text=True)
        print(out.stdout.strip()[:400])
    except Exception as e:
        print("  footprint err", e)

def main():
    print("== A. 解码并发阶梯（思考均 OFF，同一台各占一卡）==")
    for arm in ARMS:
        for c in (1, 4, 8):
            ladder(arm, c)
    print("\n== B. prefill 吞吐（~12K token 输入）==")
    for arm in ARMS:
        prefill(arm, 12000)
    print("\n== C. 长上下文 needle（greedy, thinking off）==")
    for arm in ARMS:
        for L in (8192, 24576):
            if L <= ARMS[arm]["ctx"] - 4096:
                needle(arm, L)
    print("\n== D. 资源足迹（测完后瞬时）==")
    footprint("both", None)

if __name__ == "__main__":
    main()

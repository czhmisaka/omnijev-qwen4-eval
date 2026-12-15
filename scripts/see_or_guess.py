#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X99：视觉到底是在「看」还是在「猜」？
对照实验：
  1) 宽图，红绿蓝 → 正常应得 红绿蓝
  2) 宽图，蓝绿红（倒序）→ 若仍答红绿蓝＝在猜；若答蓝绿红＝真在看
  3) 宽图，橙紫青（打破 RGB 先验）→ 若答不出＝在猜
  4) 同样三组，在 s169 的 FP8（vLLM，已验证正确）上跑一遍做同臂对照
"""
import base64, io, json, sys, urllib.request
from PIL import Image, ImageDraw

RGB = [(220, 20, 20), (20, 200, 20), (20, 20, 220)]
ODD = [(240, 140, 0), (150, 40, 200), (0, 200, 200)]   # 橙、紫、青
NAMES_RGB = ["红", "绿", "蓝"]
NAMES_ODD = ["橙", "紫", "青"]


def build(w, h, colors):
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    for i, c in enumerate(colors):
        d.rectangle([i * w // 3, 0, (i + 1) * w // 3, h], fill=c)
    return im


def ask(base, model, key, img, q, maxtok=50):
    buf = io.BytesIO(); img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    p = {"model": model, "messages": [{"role": "user", "content": [
        {"type": "text", "text": q},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}],
        "max_tokens": maxtok, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(p).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    return (d["choices"][0]["message"].get("content") or "").strip()


def order_of(ans, names):
    pos = [ans.find(n) for n in names]
    if not all(p >= 0 for p in pos):
        return "?"
    idx = sorted(range(3), key=lambda i: pos[i])
    return "".join(names[i] for i in idx)


Q = "图里从左到右三个色条分别是什么颜色？按顺序答三个颜色，用顿号分隔。"

if __name__ == "__main__":
    base = sys.argv[1]; model = sys.argv[2]; key = sys.argv[3]; tag = sys.argv[4]
    print("=== %s ===" % tag, flush=True)
    cases = [
        ("红绿蓝", RGB, NAMES_RGB, "红绿蓝"),
        ("蓝绿红(倒序)", list(reversed(RGB)), list(reversed(NAMES_RGB)), "蓝绿红"),
        ("橙紫青(非RGB)", ODD, NAMES_ODD, "橙紫青"),
    ]
    for name, colors, names, expect in cases:
        try:
            a = ask(base, model, key, build(896, 336, colors), Q)
        except Exception as e:
            a = "ERR " + str(e)[:50]
        got = order_of(a, names)
        print("  %-16s 应=%-6s 实得=%-6s %s  %r" %
              (name, expect, got, "✅" if got == expect else "❌", a[:56]), flush=True)

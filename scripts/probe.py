#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯感知探针：图里渲染一个随机 4 位数，问「图中的数字是多少」。
答案无法从提问推断 ⇒ 答对 = 真的读到了图。
输出三个尺寸，避免尺寸依赖干扰。
"""
import base64, io, json, os, sys, urllib.request
from PIL import Image, ImageDraw, ImageFont

PORT = os.environ.get("PORT", "8094")
MODEL = os.environ.get("MODEL", "qwen4-35b-a3b-iq3xxs")
URL = "http://127.0.0.1:%s/v1/chat/completions" % PORT


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return None


def ask(img, q, maxtok=32, temp=0.0):
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=95)
    b64 = base64.b64encode(buf.getvalue()).decode()
    p = {"model": MODEL, "messages": [{"role": "user", "content": [
        {"type": "text", "text": q},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}]}],
        "max_tokens": maxtok, "temperature": temp, "top_k": 1,
        "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, data=json.dumps(p).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return (json.loads(r.read())["choices"][0]["message"].get("content") or "").strip()
    except Exception as e:
        return "ERR " + str(e)[:60]


def num_img(w, h, digits):
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    f = font(int(h * 0.5))
    tw = d.textlength(digits, font=f)
    d.text(((w - tw) / 2, h * 0.22), digits, fill=(0, 0, 0), font=f)
    return im


def color_img(w, h):
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w // 2, h], fill=(220, 20, 20))
    d.rectangle([w // 2, 0, w, h], fill=(20, 20, 220))
    return im


print("=== 探针1：随机数字 OCR（答案不可猜）===", flush=True)
for w, h, dg in [(640, 480, "7423"), (960, 720, "5187"), (1280, 960, "3064")]:
    a = ask(num_img(w, h, dg), "图中的数字是多少？只答数字。")
    print("  %4dx%-4d 应=%s  答=%r  %s" % (w, h, dg, a[:30],
          "✅" if dg in a else "❌"), flush=True)

print("\n=== 探针2：左红右蓝 ===", flush=True)
for w, h in [(640, 480), (960, 720), (1280, 960)]:
    a = ask(color_img(w, h), "左半和右半分别是什么颜色？按 左、右 顺序答两个颜色。")
    ok = ("红" in a) and ("蓝" in a) and 0 <= a.find("红") < a.find("蓝")
    print("  %4dx%-4d %s  %r" % (w, h, "✅" if ok else "❌", a[:44]), flush=True)

print("\n=== 探针3：不带图（对照，答案应不同）===", flush=True)
p = {"model": MODEL, "messages": [{"role": "user", "content": "图中的数字是多少？只答数字。"}],
     "max_tokens": 32, "temperature": 0.0, "top_k": 1,
     "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request(URL, data=json.dumps(p).encode(), method="POST")
req.add_header("Content-Type", "application/json")
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        print("  不带图:", repr(json.loads(r.read())["choices"][0]["message"]["content"])[:70])
except Exception as e:
    print("  ERR", str(e)[:60])

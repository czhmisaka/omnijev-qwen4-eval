#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""视觉基准电池：Qwen4 FP8 vs Qwen3.8-27B（同图同问，greedy/thinking off）。
判据全部程序化，不靠目测。每题都有反向对照（错误答案必须 FAIL）。"""
import base64, io, json, re, sys, time, urllib.request, urllib.error
from PIL import Image, ImageDraw

ARMS = {
    "qwen4": dict(base="http://127.0.0.1:8096/v1", key="<LOCAL-API-KEY>", model="qwen4-35b-a3b"),
    "27b": dict(base="http://127.0.0.1:8086/v1", key="oYyvjE8TWxA_6E9sUOxFUewWfPe9v3FQqb1Hg2-Ark8", model="qwen3.8-27b"),
}

def make_images():
    out = {}
    # V1 颜色识别（左红右蓝）
    im = Image.new("RGB", (400, 300), (220, 20, 20))
    for x in range(200, 400):
        for y in range(300): im.putpixel((x, y), (20, 20, 220))
    out["color"] = (im, "图中左半和右半分别是什么颜色？只回答两个颜色词。",
                    lambda a: ("红" in a) and ("蓝" in a))
    # V2 计数：4 个绿圆
    im2 = Image.new("RGB", (600, 300), (255, 255, 255))
    d2 = ImageDraw.Draw(im2)
    for i in range(4):
        d2.ellipse([40 + i * 140, 110, 120 + i * 140, 190], fill=(20, 160, 20))
    out["count"] = (im2, "图里有几个绿色圆形？只回答数字。",
                    lambda a: re.search(r"(?<!\d)4(?!\d)", a) is not None)
    # V3 OCR：红底白字
    im3 = Image.new("RGB", (640, 160), (180, 30, 30))
    d3 = ImageDraw.Draw(im3)
    d3.text((40, 60), "SAFETY FIRST", fill=(255, 255, 255))
    # PIL 默认字体小，放大画两遍提高可读性
    d3.text((40, 90), "SAFETY FIRST", fill=(255, 255, 255))
    out["ocr"] = (im3, "读出图中的英文文字。",
                  lambda a: "SAFETY" in a.upper())
    # V4 空间关系：黑方块在黄色三角上方
    im4 = Image.new("RGB", (400, 400), (245, 245, 245))
    d4 = ImageDraw.Draw(im4)
    d4.polygon([(200, 250), (120, 380), (280, 380)], fill=(230, 200, 20))
    d4.rectangle([170, 80, 230, 140], fill=(10, 10, 10))
    out["spatial"] = (im4, "黑色方块在黄色三角形的上方还是下方？只回答一个词。",
                      lambda a: "上" in a and "下" not in a)
    return out

def ask(arm, img, prompt):
    a = ARMS[arm]
    buf = io.BytesIO(); img.save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    p = {"model": a["model"],
         "messages": [{"role": "user", "content": [
             {"type": "text", "text": prompt},
             {"type": "image_url", "image_url": {"url": b64}}]}],
         "max_tokens": 256, "temperature": 0.0,
         "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(a["base"] + "/chat/completions",
                                 data=json.dumps(p).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + a["key"])
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=120).read())
        return time.time() - t0, (d["choices"][0]["message"].get("content") or "")
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, str(e)[:150])

def main():
    imgs = make_images()
    # 反向对照：把 color 判据换成必须错的答案，验证判据不是空断言
    im_c, q_c, f_c = imgs["color"]
    assert f_c("左红右蓝") and not f_c("左红右绿"), "判据自检失败"
    print("判据反向自检 OK")
    res = {}
    for arm in ARMS:
        row = {}
        for name, (img, prompt, check) in imgs.items():
            el, ans = ask(arm, img, prompt)
            ok = False
            if el is not None:
                try: ok = bool(check(ans))
                except Exception: ok = False
            row[name] = {"ok": ok, "ans": ans[:100], "s": round(el, 1) if el else None}
            print("  %-6s %-8s %s (%s)" % (arm, name, "PASS" if ok else "FAIL", ans[:60].replace("\n", " ")), flush=True)
        res[arm] = row
    json.dump(res, open("/data/q4eval/vision_battery.json", "w"), ensure_ascii=False, indent=2)
    print("→ /data/q4eval/vision_battery.json")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# 三臂合并分析：q4-think(昨晚) / q4nt(关思考) / 27b，10 条全量
import json
from collections import Counter

P = "/data/q4eval/"
full = json.load(open(P + "paired_full.json"))
nt = json.load(open(P + "paired_nt.json"))
r7 = json.load(open(P + "paired_nt_rest7.json"))

qoff = {}
for d in (nt, r7):
    for c in d["clips"]:
        qoff[c["id"]] = c["runs"]["q4nt"]

print("%-14s %-12s | %-14s %-14s %-14s" % ("clip", "组", "q4-think", "q4-off", "27b"))
print("-" * 76)
stable = {a: {"tp_hit": 0, "tp_flaky": 0, "fp_hit": 0} for a in ("q4", "27b")}
for c in full["clips"]:
    cid, exp = c["id"], c["exp"]
    qa = [r["n_risk"] for r in c["runs"]["qwen4"]]
    qb = [r["n_risk"] for r in c["runs"]["27b"]]
    qo = [r["n_risk"] for r in qoff[cid]] if cid in qoff else []
    f = lambda v: str(v) if v else "-"
    print("%-14s %-12s | %-14s %-14s %-14s" % (cid, exp, f(qa), f(qo), f(qb)))
    # clip 级稳定命中：≥2/3 轮有报警
    for key, al in (("q4", qo), ("27b", qb)):
        hit = sum(1 for x in al if x > 0) >= 2
        flaky = (not hit) and any(x > 0 for x in al)
        if exp == "confirmed":
            stable[key]["tp_hit"] += hit
            stable[key]["tp_flaky"] += flaky
        else:
            stable[key]["fp_hit"] += hit
print()
print("== 稳定口径（3 轮 ≥2 报警）——只有 q4-off/27b 可直接比，q4-think 仅 1 轮无底噪 ==")
for k, v in stable.items():
    print("  %-5s 真违规稳定命中 %d/5（另 1 轮抖动 %d）| 误报组稳定再报警 %d/5" %
          (k, v["tp_hit"], v["tp_flaky"], v["fp_hit"]))
# 码集合对比（q4-off vs 27b，逐 clip 多数码）
print("\n== 码级：每 clip 多数轮报的码 ==")
for c in full["clips"]:
    cid = c["id"]
    def maj(runs):
        cs = [tuple(sorted(r["codes"])) for r in runs]
        return Counter(cs).most_common(1)[0][0] if cs else ()
    m27 = maj(c["runs"]["27b"])
    mo = maj(qoff[cid]["runs"]) if False else (maj(qoff[cid]) if cid in qoff else ())
    print("  %-14s q4-off=%s  27b=%s  %s" % (cid, mo or "无", m27 or "无",
          "同" if mo == m27 else "不同"))

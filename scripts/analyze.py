import json
from collections import Counter

d=json.load(open("/data/q4eval/paired_full.json"))
arms=d["meta"]["arms"]

print("="*72)
print("每条 clip：三轮报警帧数 / 码集合 / 同臂底噪")
print("="*72)
tot={a:{"frames":0,"risk":0} for a in arms}
clip_stats=[]
for c in d["clips"]:
    row={"id":c["id"],"exp":c["exp"]}
    for a in arms:
        runs=c["runs"][a]
        alerts=[r["n_risk"] for r in runs]
        codes=[tuple(sorted(r["codes"])) for r in runs]
        wall=[r["wall_s"] for r in runs]
        row[a]={"alerts":alerts,"codes":codes,
                "noise_frames":max(alerts)-min(alerts),
                "noise_codes":len(set(codes))>1,"wall":wall}
        for r in runs:
            tot[a]["frames"]+=r["n_frames"]; tot[a]["risk"]+=r["n_risk"]
    clip_stats.append(row)

for r in clip_stats:
    print("\n%s [%s]"%(r["id"],r["exp"]))
    for a in arms:
        s=r[a]
        print("  %-6s 报警帧=%s 底噪=%d 码集抖动=%s"%(
            a,s["alerts"],s["noise_frames"],"有" if s["noise_codes"] else "无"))

print()
print("="*72)
print("汇总（clip 级判定：3 轮 ≥2 轮报警 = 稳定；仅 1 轮 = 噪声带）")
print("="*72)
conf=[r for r in clip_stats if r["exp"]=="confirmed"]
fa=[r for r in clip_stats if r["exp"]=="false-alarm"]
for a in arms:
    hit=0; flaky=0
    for r in conf:
        al=r[a]["alerts"]
        if sum(1 for x in al if x>0)>=2: hit+=1
        elif any(x>0 for x in al): flaky+=1
    fahit=sum(1 for r in fa if sum(1 for x in r[a]["alerts"] if x>0)>=2)
    print("%-6s: 真违规稳定命中 %d/%d（1轮抖动另计 %d）| 误报组再报警 %d/%d | 帧级报警率 %.1f%%"%(
        a,hit,len(conf),flaky,fahit,len(fa),100.0*tot[a]["risk"]/max(1,tot[a]["frames"])))

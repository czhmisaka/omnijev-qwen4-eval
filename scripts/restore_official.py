#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按官方 modules_to_not_convert（789 项，非 mtp）系统性还原被误量化的模块。
根因：我的 ignore 用子串匹配，llmcompressor 的 match_name 要完整路径 ⇒
      402+202 个模块被误压 4bit，其中包括 Qwen4 的核心创新层：
        · linear_attn.*（Gated DeltaNet 投影，30 层 × 5 个）
        · self_attn.indexer.index_qk_proj（QSA 稀疏注意力索引器，10 层）
      ⇒ vLLM 对这些层有专门实现，喂 packed 权重会静默产生乱码输出（无报错！）
做法：以官方 FP8 config 的 modules_to_not_convert 为权威清单，
      从 BF16 源还原 .weight/.bias，物理删除其 packed/scale/shape。
"""
import json, collections
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

SRC = Path("/data/models/Qwen4-35B-A3B-BF16-NOMTP")
DST = Path("/data/models/Qwen4-35B-A3B-W4A16")

off = json.load(open("/data/models/Qwen4-35B-A3B-FP8/config.json")) \
        ["quantization_config"]["modules_to_not_convert"]
official = {x for x in off if not x.startswith("mtp.")}

src_wm = json.load(open(SRC / "model.safetensors.index.json"))["weight_map"]
out_idx = json.load(open(DST / "model.safetensors.index.json"))
out_wm = out_idx["weight_map"]
cfg = json.load(open(DST / "config.json"))

packed = {n[:-len(".weight_packed")] for n in out_wm if n.endswith(".weight_packed")}
viol = sorted(packed & official)
print("官方排除项 %d，被误量化 %d" % (len(official), len(viol)), flush=True)
c = collections.Counter(".".join(v.split(".")[-3:]) for v in viol)
for k, v in c.most_common(10):
    print("   %-55s %d" % (k, v))

# 1) 从源读回原始权重
need = []
for m in viol:
    for suf in (".weight", ".bias"):
        n = m + suf
        if n in src_wm:
            need.append(n)
print("\n需还原 %d 个源张量" % len(need), flush=True)
by_shard = collections.defaultdict(list)
for n in need:
    by_shard[src_wm[n]].append(n)
tensors = {}
for shard, names in by_shard.items():
    with safe_open(SRC / shard, framework="pt") as f:
        for n in names:
            tensors[n] = f.get_tensor(n)
print("读入 %d" % len(tensors), flush=True)

new_shard = "model-official-restored.safetensors"
save_file(tensors, str(DST / new_shard), metadata={"format": "pt"})
print("写入 %s %.2f GB" % (new_shard, (DST / new_shard).stat().st_size / 1e9), flush=True)

# 2) index：删 packed/scale/shape，加原始权重
to_del = set()
for m in viol:
    for suf in (".weight_packed", ".weight_scale", ".weight_shape"):
        to_del.add(m + suf)
for n in to_del:
    out_wm.pop(n, None)
for n in need:
    out_wm[n] = new_shard
out_idx["weight_map"] = out_wm
json.dump(out_idx, open(DST / "model.safetensors.index.json", "w"), indent=1)

# 3) config.ignore 用官方完整清单（短名+全名都放）
ig = set(cfg["quantization_config"].get("ignore", []))
for x in official:
    ig.add(x)
    for pre in ("model.language_model.", "model."):
        if x.startswith(pre):
            ig.add(x[len(pre):])
cfg["quantization_config"]["ignore"] = sorted(ig)
json.dump(cfg, open(DST / "config.json", "w"), ensure_ascii=False, indent=2)
print("config.ignore: %d 条" % len(ig), flush=True)

# 4) 物理删除分片里的 packed
print("\n=== 物理清理分片 ===", flush=True)
keep = set(out_wm)
for shard in sorted(set(out_wm.values())):
    p = DST / shard
    if shard == new_shard:
        continue
    with safe_open(p, framework="pt") as f:
        keys = list(f.keys())
    drop = sorted({k for k in keys if k in to_del or k not in keep})
    if not drop:
        print("%s: 干净" % shard, flush=True)
        continue
    print("%s: 删 %d" % (shard, len(drop)), flush=True)
    t2 = {}
    with safe_open(p, framework="pt") as f:
        for k in keys:
            if k not in drop:
                t2[k] = f.get_tensor(k)
    bak = p.with_suffix(".safetensors.bak-official")
    if not bak.exists():
        p.rename(bak)
    save_file(t2, str(p), metadata={"format": "pt"})
    print("  重写 %.2f GB" % (p.stat().st_size / 1e9), flush=True)
    del t2

# 5) 校验
print("\n=== 校验 ===", flush=True)
chk = json.load(open(DST / "model.safetensors.index.json"))["weight_map"]
bad = [n for n in chk if n.endswith(".weight_packed")
       and n[:-len(".weight_packed")] in official]
print("index 残留误量化:", len(bad), flush=True)
left = 0
for shard in sorted(set(chk.values())):
    with safe_open(DST / shard, framework="pt") as f:
        for k in f.keys():
            if k.endswith((".weight_packed", ".weight_scale", ".weight_shape")) \
               and k.rsplit(".", 1)[0] in official:
                left += 1
print("分片残留误量化:", left, flush=True)
tot = sum(p.stat().st_size for p in DST.glob("*.safetensors"))
print("产物 %.1f GB" % (tot / 1e9), flush=True)
print("DONE", flush=True)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修正 W4A16 的 ignore 列表：把被误量化的模块还原成 BF16。
根因：我第一版的 ignore 用了「子串」（"hyper_connection" / "shared_expert" / "conv1d"），
      但 llmcompressor 的 match_name 要**完整模块路径或正则**，子串不匹配
      ⇒ 404 个模块（shared_expert 120 个 + hyper_connection 244 个 + conv1d 等）被误压成 4bit
      ⇒ vLLM 加载时报 "no module or parameter named ...weight_packed"。
修法：从源 BF16 checkpoint 把这些模块的原始权重拷回来，替换掉 packed 版本，
      并把它们的完整路径写进 quantization_config.ignore。
"""
import json, collections
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

SRC = Path("/data/models/Qwen4-35B-A3B-BF16-NOMTP")
DST = Path("/data/models/Qwen4-35B-A3B-W4A16")

src_wm = json.load(open(SRC / "model.safetensors.index.json"))["weight_map"]
out_idx = json.load(open(DST / "model.safetensors.index.json"))
out_wm = out_idx["weight_map"]
cfg = json.load(open(DST / "config.json"))
ig = set(cfg["quantization_config"].get("ignore", []))

# 1) 找出所有被 packed 的模块
packed_mods = sorted({n[:-len(".weight_packed")] for n in out_wm if n.endswith(".weight_packed")})
print("被 4bit 量化的模块总数:", len(packed_mods), flush=True)

# 2) 判定哪些不该量化：官方 modules_to_not_convert 的关键词（按完整路径匹配）
BAD = ("hyper_connection", "shared_expert", "mlp.gate", "shared_expert_gate",
       "conv1d", "ngram_embedding", "ple_embedding", "visual", "embed_tokens", "lm_head",
       "input_mix_weight", "block_inject_weight")
wrong = [m for m in packed_mods if any(k in m for k in BAD)]
print("其中不该量化的:", len(wrong), flush=True)
cc = collections.Counter(".".join(m.split(".")[-3:]) for m in wrong)
for k, v in cc.most_common(10):
    print("   %-60s %d" % (k, v))

# 3) 这些模块的原始权重名（源里是 .weight）
need = []
for m in wrong:
    for suffix in (".weight", ".bias"):
        n = m + suffix
        if n in src_wm:
            need.append(n)
print("\n需还原的源张量:", len(need), flush=True)

by_shard = collections.defaultdict(list)
for n in need:
    by_shard[src_wm[n]].append(n)
tensors = {}
for shard, names in by_shard.items():
    with safe_open(SRC / shard, framework="pt") as f:
        for n in names:
            tensors[n] = f.get_tensor(n)
print("读入 %d 个张量" % len(tensors), flush=True)

# 4) 写进新分片
new_shard = "model-restored-bf16.safetensors"
save_file(tensors, str(DST / new_shard), metadata={"format": "pt"})
print("写入 %s  %.2f GB" % (new_shard, (DST / new_shard).stat().st_size / 1e9), flush=True)

# 5) index：删掉 packed 相关、加上还原的原始权重
drop = []
for m in wrong:
    for suf in (".weight_packed", ".weight_scale", ".weight_shape", ".weight"):
        n = m + suf
        if n in out_wm and n not in {x[0] for x in []}:
            drop.append(n)
# 注意：只删 packed/scale/shape，保留可能已存在的 .weight
for n in drop:
    if n.endswith((".weight_packed", ".weight_scale", ".weight_shape")):
        out_wm.pop(n, None)
for n in need:
    out_wm[n] = new_shard
out_idx["weight_map"] = out_wm
json.dump(out_idx, open(DST / "model.safetensors.index.json", "w"), indent=1)

# 6) config.ignore 追加完整路径
ig |= set(wrong)
cfg["quantization_config"]["ignore"] = sorted(ig)
json.dump(cfg, open(DST / "config.json", "w"), ensure_ascii=False, indent=2)

print("\n=== 结果 ===", flush=True)
print("index 张量数:", len(out_wm), flush=True)
print("ignore 条数:", len(ig), flush=True)
left = [n for n in out_wm if n.endswith(".weight_packed")
        and any(k in n for k in BAD)]
print("残留误量化:", len(left), flush=True)
tot = sum(p.stat().st_size for p in DST.glob("*.safetensors"))
print("产物总大小 %.1f GB" % (tot / 1e9), flush=True)
print("DONE", flush=True)

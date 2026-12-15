#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探查 Qwen4-35B-A3B-FP8 的模块结构，为 W4A16 量化确定目标。
重点：
  1) 有哪些 Linear / MoE 专家 / embedding 类模块
  2) engram（N-gram embedding 表）长什么样、占多大、是否 Linear
  3) FP8 量化配置（quantization_config）怎么写的
"""
import json, collections
from pathlib import Path

M = Path("/data/models/Qwen4-35B-A3B-FP8")
idx = json.load(open(M / "model.safetensors.index.json"))
wm = idx["weight_map"]

print("=== 权重张量统计 ===")
print("tensor 总数:", len(wm))
shards = sorted(set(wm.values()))
print("分片数:", len(shards))

# 按顶层模块名归类
def top(name):
    parts = name.split(".")
    return ".".join(parts[:2]) if len(parts) > 1 else parts[0]

groups = collections.Counter()
for n in wm:
    groups[top(n)] += 1
print("\n=== 按顶层模块分组（张量数）===")
for k, v in sorted(groups.items(), key=lambda x: -x[1])[:20]:
    print("  %-45s %d" % (k, v))

# 找 engram / ngram 相关
print("\n=== engram / ngram 相关张量（前 25）===")
hits = [n for n in wm if "engram" in n.lower() or "ngram" in n.lower()]
print("命中数:", len(hits))
for n in hits[:25]:
    print("  ", n)
if not hits:
    # 换个关键词：per_layer_token_embd 之类
    alt = [n for n in wm if "token_embd" in n or "embed" in n.lower()]
    print("改查 embed 类，命中:", len(alt))
    for n in alt[:20]:
        print("  ", n)

# 量化配置
cfg = json.load(open(M / "config.json"))
print("\n=== quantization_config ===")
print(json.dumps(cfg.get("quantization_config"), ensure_ascii=False, indent=2)[:1500])

# 用 safetensors 读几个关键张量的 shape/dtype（只读 header，不加载数据）
print("\n=== 关键张量 shape/dtype ===")
from safetensors import safe_open
import itertools
probe = []
for n in wm:
    if any(k in n.lower() for k in ("engram", "ngram", "embed", "lm_head", "shared_expert")):
        probe.append(n)
probe = probe[:12]
# 按分片分组读 header
by_shard = collections.defaultdict(list)
for n in probe:
    by_shard[wm[n]].append(n)
for shard, names in by_shard.items():
    with safe_open(M / shard, framework="pt") as f:
        for n in names:
            t = f.get_slice(n)
            print("  %-70s %s %s" % (n, tuple(t.get_shape()), t.get_dtype()))

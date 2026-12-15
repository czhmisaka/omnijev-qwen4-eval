#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""物理剔除误量化的 packed 张量（index 已删但分片里还在，vLLM 扫分片时会看到）。
根因链：
  1) 我的 ignore 用子串，llmcompressor 没匹配 ⇒ 402 个不该量化的模块被压成 4bit
  2) 修 index + config.ignore 后仍报 "no module named ...weight_packed"
     ⇒ vLLM 是**扫物理分片**发现 packed 张量，不是只看 index
  3) vLLM 源码 hyperconnection.py 注释 "raw Linear weights (checkpoint-compatible)"
     ⇒ 这些模块刻意保持裸 nn.Linear，只能给 .weight
做法：把 model-00001/00002 两个分片里所有 hyper_connection / shared_expert /
      mlp.gate / conv1d 的 packed+scale+shape 张量**物理删除**，重写分片。
"""
import json, collections
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

DST = Path("/data/models/Qwen4-35B-A3B-W4A16")
BAD = ("hyper_connection", "shared_expert", "mlp.gate", "shared_expert_gate",
       "conv1d", "ngram_embedding", "ple_embedding", "visual")

wm = json.load(open(DST / "model.safetensors.index.json"))["weight_map"]
# 以 index 为准：不在 index 里的张量都要从分片删掉
keep_names = set(wm)

changed = {}
for shard in sorted(set(wm.values())):
    p = DST / shard
    with safe_open(p, framework="pt") as f:
        keys = list(f.keys())
    drop = [k for k in keys if k not in keep_names]
    # 即使在 index 里，名字命中 BAD 的 packed/scale/shape 也要删
    drop += [k for k in keys if k in keep_names and any(b in k for b in BAD)
             and k.endswith((".weight_packed", ".weight_scale", ".weight_shape"))]
    drop = sorted(set(drop))
    if not drop:
        print("%s: 无需改" % shard, flush=True)
        continue
    print("%s: 删 %d 个张量" % (shard, len(drop)), flush=True)
    for d in drop[:6]:
        print("    -", d, flush=True)
    tensors = {}
    with safe_open(p, framework="pt") as f:
        for k in keys:
            if k in drop:
                continue
            tensors[k] = f.get_tensor(k)
    bak = p.with_suffix(".safetensors.bak-purged")
    if not bak.exists():
        p.rename(bak)
        print("  备份 ->", bak.name, flush=True)
    save_file(tensors, str(p), metadata={"format": "pt"})
    changed[shard] = len(drop)
    print("  重写 %s  %.2f GB" % (shard, p.stat().st_size / 1e9), flush=True)
    del tensors

print("\n=== 校验：分片里还有 BAD packed 吗 ===", flush=True)
left = 0
for shard in sorted(set(wm.values())):
    with safe_open(DST / shard, framework="pt") as f:
        for k in f.keys():
            if any(b in k for b in BAD) and k.endswith((".weight_packed", ".weight_scale", ".weight_shape")):
                left += 1
                if left <= 3:
                    print("  残留:", shard, k, flush=True)
print("残留总数:", left, flush=True)
print("DONE", flush=True)

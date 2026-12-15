#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把视觉塔（model.visual.*，333 个张量，BF16）从 BF16 源补回 W4A16 产物。
背景：llmcompressor 用 AutoModelForCausalLM 加载多模态模型时**只保留语言塔**，
      视觉塔整个被丢出 checkpoint ⇒ vLLM 初始化视觉塔时找不到权重，
      报 `visual.blocks.0.mlp.linear_fc2 input_size 4304 not divisible by group_size=128`。
做法：产物只有 2 个分片（41GB + 19.6GB）。新建一个分片装视觉张量，追加进 index.json。
视觉保持 BF16 不量化（3-bit 视觉损坏的教训 + 视觉塔只 ~1.7GB）。
"""
import json, shutil
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

SRC = Path("/data/models/Qwen4-35B-A3B-BF16-NOMTP")
DST = Path("/data/models/Qwen4-35B-A3B-W4A16")

src_wm = json.load(open(SRC / "model.safetensors.index.json"))["weight_map"]
out_idx = json.load(open(DST / "model.safetensors.index.json"))
out_wm = out_idx["weight_map"]

vis_names = [n for n in src_wm if n.startswith("model.visual.")]
missing = [n for n in vis_names if n not in out_wm]
print("源视觉张量 %d，产物缺失 %d" % (len(vis_names), len(missing)), flush=True)
if not missing:
    print("无需补", flush=True)
    raise SystemExit(0)

# 按源分片读
by_shard = {}
for n in missing:
    by_shard.setdefault(src_wm[n], []).append(n)

tensors = {}
for shard, names in by_shard.items():
    with safe_open(SRC / shard, framework="pt") as f:
        for n in names:
            tensors[n] = f.get_tensor(n)
print("读入 %d 个张量" % len(tensors), flush=True)

# 写到新分片（不碰产物现有 2 个分片）
new_shard = "model-visual-tower.safetensors"
save_file(tensors, str(DST / new_shard), metadata={"format": "pt"})
sz = (DST / new_shard).stat().st_size
print("写入 %s  %.2f GB" % (new_shard, sz / 1e9), flush=True)

# 追加 index
for n in missing:
    out_wm[n] = new_shard
out_idx["weight_map"] = out_wm
json.dump(out_idx, open(DST / "model.safetensors.index.json", "w"), indent=1)
print("index 追加 %d 条，总张量 %d" % (len(missing), len(out_wm)), flush=True)

# 校验：产物现在应有 visual
chk = json.load(open(DST / "model.safetensors.index.json"))["weight_map"]
print("校验 visual 张量:", len([n for n in chk if n.startswith("model.visual.")]), flush=True)
tot = sum(p.stat().st_size for p in DST.glob("*.safetensors"))
print("产物总大小 %.1f GB" % (tot / 1e9), flush=True)
print("DONE", flush=True)

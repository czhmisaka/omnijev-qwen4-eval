#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""产出「无 MTP」的量化源：剔除 mtp.* 张量 + config 置 mtp_num_hidden_layers=0。
为什么：llmcompressor 对「源量化态的 MTP 权重」直接报错
      （Cannot copy source-quantized MTP weights without their serving scheme），
      而 Transformers 侧不会给这个模型建 mtp 属性 ⇒ load_with_mtp_model 无效。
      r2 三查不用投机解码，MTP 头（1565 张量 / 8.1GB）本来就不需要。
做法：用 safetensors 逐分片读写，只保留非 mtp.* 张量；同步重写 index.json。
"""
import json, shutil, time
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

SRC = Path("/data/models/Qwen4-35B-A3B-FP8")
DST = Path("/data/models/Qwen4-35B-A3B-FP8-NOMTP")
DST.mkdir(parents=True, exist_ok=True)

idx = json.load(open(SRC / "model.safetensors.index.json"))
wm = idx["weight_map"]
keep = {n: s for n, s in wm.items() if not (n.startswith("mtp.") or ".mtp." in n)}
drop = set(wm) - set(keep)
print("保留 %d 张量，剔除 %d（MTP）" % (len(keep), len(drop)), flush=True)

# 按分片重写
by_shard = {}
for n, s in keep.items():
    by_shard.setdefault(s, []).append(n)

t0 = time.time()
tot = 0
for shard, names in sorted(by_shard.items()):
    tensors = {}
    with safe_open(SRC / shard, framework="pt") as f:
        for n in names:
            tensors[n] = f.get_tensor(n)
    save_file(tensors, str(DST / shard), metadata={"format": "pt"})
    sz = (DST / shard).stat().st_size
    tot += sz
    print("  %-45s %d 张量 %6.2f GB" % (shard, len(names), sz / 1e9), flush=True)
    del tensors
print("权重重写 %.0fs，合计 %.1f GB" % (time.time() - t0, tot / 1e9), flush=True)

# 重写 index.json
new_idx = {"metadata": idx.get("metadata", {}), "weight_map": keep}
json.dump(new_idx, open(DST / "model.safetensors.index.json", "w"), indent=1)

# config：关掉 MTP 声明
cfg = json.load(open(SRC / "config.json"))
tc = cfg.get("text_config", {})
tc["mtp_num_hidden_layers"] = 0
tc.pop("mtp", None)
cfg["text_config"] = tc
json.dump(cfg, open(DST / "config.json", "w"), ensure_ascii=False, indent=2)
print("config: mtp_num_hidden_layers=0, 已删 text_config.mtp", flush=True)

# 其它文件照拷（含 tokenizer-compat 的 chat template 已在上次手动拷到 SRC 根）
SKIP = set(by_shard) | {"model.safetensors.index.json", "config.json"}
for f in sorted(SRC.iterdir()):
    if f.name in SKIP or f.is_dir():
        continue
    shutil.copy2(f, DST / f.name)
print("拷贝非权重文件 %d 个" % (len(list(DST.iterdir())) - len(by_shard) - 2), flush=True)
print("DONE →", DST, flush=True)

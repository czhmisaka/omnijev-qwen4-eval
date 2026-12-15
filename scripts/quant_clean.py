#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""干净重跑 W4A16：ignore 用官方完整路径，不做任何手工还原。
之前所有问题都源于第一版 ignore 用子串（llmcompressor match_name 要完整路径），
导致 604 个模块被误量化，然后我手工还原 + 物理清理 = 补丁链，
无法排除「补丁本身弄坏了元数据」这类可能。
这次：
  · ignore = 官方 FP8 config 的 modules_to_not_convert（非 mtp，789 条全路径）
           + visual 塔 + ngram_embedding（engram 是 Embedding 形态，不能当 Linear）
  · 量化后不做任何手工干预，直接用
源：/data/models/Qwen4-35B-A3B-BF16-NOMTP
出：/data/models/Qwen4-35B-A3B-W4A16-CLEAN
"""
import os, json, time, shutil
from pathlib import Path

SRC = "/data/models/Qwen4-35B-A3B-BF16-NOMTP"
DST = "/data/models/Qwen4-35B-A3B-W4A16-CLEAN"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModelForCausalLM, AutoProcessor

# ── ignore：官方完整路径（权威），不自己拼
off = json.load(open("/data/models/Qwen4-35B-A3B-FP8/config.json")) \
        ["quantization_config"]["modules_to_not_convert"]
ignore = sorted({x for x in off if not x.startswith("mtp.")})
# 视觉塔 + engram 追加（这两类官方列表里没有，但都不是可量化的 Linear）
ignore += [
    "model.visual", "visual",
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
    "ngram_embedding", "ple_embedding",
]
ignore = sorted(set(ignore))
print("ignore %d 条" % len(ignore), flush=True)
print("样例:", [x for x in ignore if "visual" in x or "ngram" in x][:4], flush=True)

recipe = QuantizationModifier(targets=["Linear"], scheme="W4A16", ignore=ignore)

t0 = time.time()
print("\n=== 载入 BF16 源 ===", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    SRC, trust_remote_code=True, dtype="auto",
    device_map=None, low_cpu_mem_usage=True,
)
print("载入 %.0fs" % (time.time() - t0), flush=True)

print("=== oneshot W4A16（无手工干预）===", flush=True)
oneshot(model=model, recipe=recipe, output_dir=DST,
        save_compressed=True, max_seq_length=2048,
        num_calibration_samples=0)
print("量化+保存 %.0fs" % (time.time() - t0), flush=True)

# 只补 tokenizer / chat template 这类非权重文件（权重一个字节都不动）
try:
    AutoProcessor.from_pretrained(SRC, trust_remote_code=True).save_pretrained(DST)
except Exception as e:
    print("processor 跳过:", str(e)[:80], flush=True)
for f in ("tokenizer_config.json", "chat_template.jinja", "tokenizer.json",
          "tiktoken.model", "vocab.json", "merges.txt", "preprocessor_config.json",
          "processing_qwen4.py", "configuration.json", "video_preprocessor_config.json",
          "generation_config.json"):
    s = Path(SRC) / f
    if s.exists() and not (Path(DST) / f).exists():
        shutil.copy2(s, Path(DST) / f)

# 校验
c = json.load(open(Path(DST) / "config.json"))
print("\narchitectures:", c.get("architectures"), "| model_type:", c.get("model_type"), flush=True)
wm = json.load(open(Path(DST) / "model.safetensors.index.json"))["weight_map"]
pk = {n[:-len(".weight_packed")] for n in wm if n.endswith(".weight_packed")}
print("packed 模块 %d" % len(pk), flush=True)
# 关键校验：不该量化的一个都不能在里面
bad = [m for m in pk if m in set(ignore)]
print("误量化(在 ignore 里却 packed):", len(bad), flush=True)
if bad:
    print("  样例:", bad[:3], flush=True)
vis = [n for n in wm if n.startswith("model.visual.")]
print("visual 张量:", len(vis), flush=True)
ng = [n for n in wm if "ngram_embedding" in n]
print("ngram 张量:", len(ng), flush=True)
tot = sum(p.stat().st_size for p in Path(DST).glob("*.safetensors"))
print("总大小 %.1f GB" % (tot / 1e9), flush=True)
print("DONE", flush=True)

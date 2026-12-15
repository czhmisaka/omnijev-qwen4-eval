#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen4-35B-A3B FP8 → W4A16 量化（llmcompressor）。
关键结构事实（实测）：
  · engram 表 = model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_N.weight
    是 F8_E4M3 的 Embedding 形态（1250028×128 × 25 shard），**不是 Linear**
    ⇒ 保持 FP8 不动（vLLM 本来就把它放主机内存），只压 Linear/MoE 专家
  · modules_to_not_convert 里官方已排除 lm_head / embed_tokens / conv1d / 各种 hyper_connection /
    shared_expert / gate 等 ⇒ 量化目标要避开这些
目标：Linear（含 MoE 专家 gate/up/down）→ W4A16 group128
"""
import os, sys, json, time
from pathlib import Path

SRC = "/data/models/Qwen4-35B-A3B-FP8"
DST = "/data/models/Qwen4-35B-A3B-W4A16"

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModelForCausalLM, AutoConfig, AutoProcessor

print("=== 载入 config（不载权重）===", flush=True)
cfg = AutoConfig.from_pretrained(SRC, trust_remote_code=True)
print("model_type:", cfg.model_type, flush=True)

# 量化目标：只压 Linear；排除 engram（Embedding）、lm_head、embed_tokens、conv1d、norm、gate
IGNORE = [
    "lm_head",
    "embed_tokens",
    "ngram_embedding",          # engram 表：Embedding 形态，保持 FP8
    "ple_embedding",            # 保险起见整个 ple 模块都不动
    "conv1d",                   # Gated DeltaNet 的卷积
    "hyper_connection",         # 官方 modules_to_not_convert 里的
    "shared_expert",            # 共享专家保持高精度
    "mlp.gate",                 # MoE router
    "shared_expert_gate",
    "vision",                   # 视觉编码器保持精度（3-bit 教训：视觉最脆）
    "norm",
]

recipe = QuantizationModifier(
    targets=["Linear"],
    scheme="W4A16",
    ignore=IGNORE,
)

print("=== oneshot 量化（FP8 → W4A16）===", flush=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    SRC,
    trust_remote_code=True,
    dtype="auto",
    device_map=None,          # CPU 上做，省显存
    low_cpu_mem_usage=True,
)
print("权重载入完成 %.0fs" % (time.time() - t0), flush=True)

oneshot(
    model=model,
    recipe=recipe,
    output_dir=DST,
    save_compressed=True,
    max_seq_length=2048,
    num_calibration_samples=0,     # RTN，无需校准数据
)
print("量化完成 %.0fs" % (time.time() - t0), flush=True)

print("=== 保存 processor/tokenizer ===", flush=True)
try:
    proc = AutoProcessor.from_pretrained(SRC, trust_remote_code=True)
    proc.save_pretrained(DST)
    print("processor 已存", flush=True)
except Exception as e:
    print("processor 跳过:", str(e)[:120], flush=True)
    # 至少把 tokenizer 与 chat template 拷过去
    import shutil
    for f in ("tokenizer_config.json", "chat_template.jinja", "tokenizer.json",
              "tiktoken.model", "vocab.json", "merges.txt", "preprocessor_config.json",
              "processing_qwen4.py", "configuration.json", "video_preprocessor_config.json"):
        s = Path(SRC) / f
        if s.exists():
            shutil.copy2(s, Path(DST) / f)
            print("  拷贝", f, flush=True)

# config 的 architectures/model_type 已是 qwen4_exp 补丁版，直接沿用
print("\n=== 产物 ===", flush=True)
tot = 0
for p in sorted(Path(DST).glob("*")):
    sz = p.stat().st_size if p.is_file() else 0
    tot += sz
    if sz > 1e8:
        print("  %8.2f GB  %s" % (sz / 1e9, p.name))
print("总计 %.1f GB" % (tot / 1e9), flush=True)

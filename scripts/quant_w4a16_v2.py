#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen4-35B-A3B FP8 → W4A16（llmcompressor），第二版。
修掉第一版的 MTP 校验失败：
  源 MTP 权重是 FP8 ⇒ oneshot 走「复制源量化 MTP 权重」分支会 ValueError。
  解法：用 load_context(load_mtp=True) 把 MTP 层一起加载 ⇒ 不走那个分支。
结构事实（实测）：
  · engram 表 = layers.1.ple.ple_embedding.ngram_embedding.shard_N.weight
    F8_E4M3 的 Embedding 形态（1250028×128 × 25 shard）⇒ 不是 Linear，保持 FP8（vLLM 本就放主机内存）
  · 官方 modules_to_not_convert 已排除 lm_head / embed_tokens / conv1d / hyper_connection /
    shared_expert / gate ⇒ 量化目标避开这些
"""
import os, time, shutil, json
from pathlib import Path

SRC = "/data/models/Qwen4-35B-A3B-BF16-NOMTP"
DST = "/data/models/Qwen4-35B-A3B-W4A16"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.transformers.compression.mtp import load_with_mtp_model
from transformers import AutoModelForCausalLM, AutoProcessor

IGNORE = [
    "lm_head", "embed_tokens",
    "ngram_embedding", "ple_embedding",      # engram：Embedding 形态，保持 FP8
    "conv1d",                                 # Gated DeltaNet 卷积
    "hyper_connection",                       # 官方已排除
    "shared_expert", "mlp.gate", "shared_expert_gate",
    "visual", "vision",                      # 视觉编码器：模块名是 visual（不是 vision！），且 4304 维不能被 group 128 整除
    "norm",
]
recipe = QuantizationModifier(targets=["Linear"], scheme="W4A16", ignore=IGNORE)

print("=== 用 load_context(load_mtp=True) 载入（带 MTP 层）===", flush=True)
t0 = time.time()
with load_with_mtp_model(AutoModelForCausalLM):
    model = AutoModelForCausalLM.from_pretrained(
        SRC, trust_remote_code=True, dtype="auto",
        device_map=None, low_cpu_mem_usage=True,
    )
print("权重载入 %.0fs，has mtp attr: %s" % (time.time() - t0, hasattr(model, "mtp")), flush=True)

print("=== oneshot 量化 W4A16 ===", flush=True)
oneshot(
    model=model, recipe=recipe, output_dir=DST,
    save_compressed=True, max_seq_length=2048,
    num_calibration_samples=0,            # RTN，无校准数据
)
print("量化+保存 %.0fs" % (time.time() - t0), flush=True)

print("=== 补齐 tokenizer / chat template / processor 侧文件 ===", flush=True)
try:
    AutoProcessor.from_pretrained(SRC, trust_remote_code=True).save_pretrained(DST)
    print("processor 已存", flush=True)
except Exception as e:
    print("processor 跳过:", str(e)[:100], flush=True)
for f in ("tokenizer_config.json", "chat_template.jinja", "tokenizer.json", "tiktoken.model",
          "vocab.json", "merges.txt", "preprocessor_config.json", "processing_qwen4.py",
          "configuration.json", "video_preprocessor_config.json", "generation_config.json"):
    s = Path(SRC) / f
    if s.exists() and not (Path(DST) / f).exists():
        shutil.copy2(s, Path(DST) / f)
        print("  拷贝", f, flush=True)

# 确认 config 里 architectures/model_type 仍是补丁后的 qwen4_exp
c = json.load(open(Path(DST) / "config.json"))
print("\narchitectures:", c.get("architectures"), "model_type:", c.get("model_type"), flush=True)
print("quantization_config:", json.dumps(c.get("quantization_config"), ensure_ascii=False)[:300], flush=True)

tot = 0
print("\n=== 产物 ===", flush=True)
for p in sorted(Path(DST).glob("*")):
    if p.is_file():
        sz = p.stat().st_size; tot += sz
        if sz > 1e8:
            print("  %8.2f GB  %s" % (sz / 1e9, p.name))
print("总计 %.1f GB" % (tot / 1e9), flush=True)

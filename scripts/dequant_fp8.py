#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""路线 A 第一步：FP8(block128) → BF16 反量化，产出 llmcompressor 能吃的全精度源。
用 compressed_tensors.entrypoints.convert 的 FP8BlockDequantizer（checkpoint 是
weight_block_size=[128,128]，正是它对应的格式）。逐 safetensors 文件处理，不整模型入内存。
源：/data/models/Qwen4-35B-A3B-FP8-NOMTP（已剔除 MTP）
出：/data/models/Qwen4-35B-A3B-BF16-NOMTP
"""
import json, shutil, time
from pathlib import Path

SRC = Path("/data/models/Qwen4-35B-A3B-FP8-NOMTP")
DST = Path("/data/models/Qwen4-35B-A3B-BF16-NOMTP")

from compressed_tensors.entrypoints.convert.convert_checkpoint import convert_checkpoint
from compressed_tensors.entrypoints.convert.converters.fp8block_dequantizer import FP8BlockDequantizer

DST.mkdir(parents=True, exist_ok=True)
t0 = time.time()
print("=== FP8 block128 → BF16 反量化 ===", flush=True)
convert_checkpoint(
    model_stub=str(SRC),
    save_directory=str(DST),
    converter=FP8BlockDequantizer(),
    max_workers=4,          # 主机内存 251G，4 线程稳
    device="cpu",
)
print("反量化完成 %.0fs" % (time.time() - t0), flush=True)

# 确认 config 的 quantization_config 已被清掉（否则 oneshot 仍会拒绝）
c = json.load(open(DST / "config.json"))
qc = c.get("quantization_config")
print("quantization_config:", json.dumps(qc, ensure_ascii=False)[:200] if qc else "(已清除 ✓)", flush=True)
print("architectures:", c.get("architectures"), "model_type:", c.get("model_type"), flush=True)

tot = sum(p.stat().st_size for p in DST.glob("*.safetensors"))
print("权重合计 %.1f GB" % (tot / 1e9), flush=True)
print("DONE →", DST, flush=True)

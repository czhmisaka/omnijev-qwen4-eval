#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""路线 A 第一步（v2）：FP8 block128 → BF16 反量化。
关键：必须用 FP8BlockDequantizer.from_pretrained()——它扫描 weight map，
**只把真正带 weight_scale_inv 的模块设为 target**，自动跳过 lm_head /
embed_tokens / conv1d 等未量化的 BF16 模块。
（v1 直接 FP8BlockDequantizer() targets 为空 ⇒ 对所有 .weight 都要 scale_inv
  ⇒ 报 "Dependency weight lm_head.weight_scale_inv not found"）
源：/data/models/Qwen4-35B-A3B-FP8-NOMTP → /data/models/Qwen4-35B-A3B-BF16-NOMTP
"""
import json, time
from pathlib import Path

SRC = Path("/data/models/Qwen4-35B-A3B-FP8-NOMTP")
DST = Path("/data/models/Qwen4-35B-A3B-BF16-NOMTP")

from compressed_tensors.entrypoints.convert.convert_checkpoint import convert_checkpoint
from compressed_tensors.entrypoints.convert.converters.fp8block_dequantizer import FP8BlockDequantizer

DST.mkdir(parents=True, exist_ok=True)
t0 = time.time()
print("=== 用 from_pretrained 构造 converter（自动识别已量化模块）===", flush=True)
conv = FP8BlockDequantizer.from_pretrained(
    SRC, weight_block_size=(128, 128))
n_t = len(getattr(conv, "_checkpoint_targets", ()) or ())
print("target 模块数:", n_t, flush=True)
print("前 3 个:", list(getattr(conv, "_checkpoint_targets", ()) or ())[:3], flush=True)

print("=== FP8 block128 → BF16 ===", flush=True)
convert_checkpoint(
    model_stub=str(SRC),
    save_directory=str(DST),
    converter=conv,
    max_workers=4,
    device="cpu",
)
print("反量化完成 %.0fs" % (time.time() - t0), flush=True)

c = json.load(open(DST / "config.json"))
qc = c.get("quantization_config")
print("quantization_config:", json.dumps(qc, ensure_ascii=False)[:180] if qc else "(已清除 ✓)", flush=True)
print("architectures:", c.get("architectures"), "| model_type:", c.get("model_type"), flush=True)

# 校验：不该再有 weight_scale_inv
wm = json.load(open(DST / "model.safetensors.index.json"))["weight_map"]
left = [n for n in wm if n.endswith("weight_scale_inv")]
print("残留 weight_scale_inv:", len(left), flush=True)
tot = sum(p.stat().st_size for p in DST.glob("*.safetensors"))
print("权重合计 %.1f GB" % (tot / 1e9), flush=True)
print("DONE →", DST, flush=True)

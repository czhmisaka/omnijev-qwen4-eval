#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 BF16-NOMTP 的反量化是否正确 —— 这是之前验证的盲区。
之前只验证了 W4A16(int4) vs BF16-NOMTP，两者都源自我的反量化 ⇒ 反量化有 bug 也会一致。
这次：FP8 源 → 独立实现的 block128 反量化 → 与 BF16-NOMTP 的 .weight 比对。
覆盖所有 FP8 量化的模块（不只 MoE 专家，重点看注意力投影）。
"""
import json, collections, torch
from pathlib import Path
from safetensors import safe_open

FP8 = Path("/data/models/Qwen4-35B-A3B-FP8-NOMTP")
BF = Path("/data/models/Qwen4-35B-A3B-BF16-NOMTP")

fwm = json.load(open(FP8 / "model.safetensors.index.json"))["weight_map"]
bwm = json.load(open(BF / "model.safetensors.index.json"))["weight_map"]


def load(D, wm, name):
    with safe_open(D / wm[name], framework="pt") as f:
        return f.get_tensor(name)


def dequant_fp8_block(W, S, bh=128, bw=128):
    """独立实现：FP8 e4m3 block(128,128) 反量化 = W * scale_inv。"""
    Wf = W.float()
    pr = (-Wf.shape[0]) % bh
    pc = (-Wf.shape[1]) % bw
    Wp = torch.nn.functional.pad(Wf, (0, pc, 0, pr))
    rb, cb = Wp.shape[0] // bh, Wp.shape[1] // bw
    B = Wp.reshape(rb, bh, cb, bw).transpose(1, 2)
    out = (B * S.float().unsqueeze(-1).unsqueeze(-1)).transpose(1, 2).reshape(Wp.shape)
    return out[:Wf.shape[0], :Wf.shape[1]]


# 找出所有 FP8 量化的模块（有 weight_scale_inv）
qmods = sorted({n[:-len(".weight_scale_inv")] for n in fwm if n.endswith(".weight_scale_inv")})
print("FP8 量化模块数:", len(qmods), flush=True)
c = collections.Counter()
for m in qmods:
    if ".experts." in m: c["MoE 专家"] += 1
    elif "self_attn" in m: c["self_attn"] += 1
    elif "linear_attn" in m: c["linear_attn"] += 1
    elif "indexer" in m: c["indexer"] += 1
    else: c["其它"] += 1
print("分类:", dict(c), flush=True)

# 抽样比对：每类取 3 个
picked = collections.defaultdict(list)
for m in qmods:
    if ".experts." in m: k = "MoE 专家"
    elif "self_attn" in m: k = "self_attn"
    elif "linear_attn" in m: k = "linear_attn"
    elif "indexer" in m: k = "indexer"
    else: k = "其它"
    if len(picked[k]) < 3:
        picked[k].append(m)

for k, mods in picked.items():
    print("\n=== %s ===" % k, flush=True)
    for m in mods:
        wn, sn = m + ".weight", m + ".weight_scale_inv"
        if wn not in bwm:
            print("  %-58s BF16 里无 .weight" % m[-56:], flush=True)
            continue
        Wf = load(FP8, fwm, wn)
        Sf = load(FP8, fwm, sn)
        ref = dequant_fp8_block(Wf, Sf)
        got = load(BF, bwm, wn).float()
        if got.shape != ref.shape:
            print("  %-58s 形状 %s vs %s" % (m[-56:], tuple(got.shape), tuple(ref.shape)), flush=True)
            continue
        err = (got - ref).abs().mean().item()
        rel = err / max(ref.abs().mean().item(), 1e-9)
        n = min(20000, got.numel())
        corr = torch.corrcoef(torch.stack([got.flatten()[:n], ref.flatten()[:n]]))[0, 1].item()
        flag = "   <== 异常！" if (rel > 0.3 or corr < 0.9) else ""
        print("  %-58s rel=%.4f corr=%.5f%s" % (m[-56:], rel, corr, flag), flush=True)

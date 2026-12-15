#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""定位 W4A16 乱码：逐类比对 int4 packed 权重与 FP8 源的数值一致性。
思路：W4A16 的每个 packed 模块手工反量化后，应与 FP8 源反量化值接近。
若某类模块误差异常大（或解包假设不对），就是它导致乱码。
关键：这次对比的是 **FP8 原始源**（不是我自己反量化的 BF16-NOMTP），避免循环论证。
"""
import json, collections, torch
from pathlib import Path
from safetensors import safe_open

FP8 = Path("/data/models/Qwen4-35B-A3B-FP8-NOMTP")
W4 = Path("/data/models/Qwen4-35B-A3B-W4A16")

fwm = json.load(open(FP8 / "model.safetensors.index.json"))["weight_map"]
wwm = json.load(open(W4 / "model.safetensors.index.json"))["weight_map"]

packed = sorted({n[:-len(".weight_packed")] for n in wwm if n.endswith(".weight_packed")})
print("W4A16 packed 模块数:", len(packed), flush=True)

def load(D, wm, name):
    with safe_open(D / wm[name], framework="pt") as f:
        return f.get_tensor(name)

def dequant_int4(P, Sc, shape, group=128, offset=8):
    """int32 拆 8 个 4bit，按 group 还原。"""
    un = torch.stack([(P >> s) & 0xF for s in range(0, 32, 4)], dim=-1).reshape(P.shape[0], -1)
    un = un[:, :shape[1]].float()
    U = un.reshape(un.shape[0], -1, group)
    deq = (U - offset) * Sc.float().unsqueeze(-1)
    return deq.reshape(un.shape[0], -1)

def dequant_fp8(W, S):
    """FP8 block128：W * scale_inv，按 (128,128) 块。"""
    bh = bw = 128
    pad_r = (-W.shape[0]) % bh
    pad_c = (-W.shape[1]) % bw
    Wp = torch.nn.functional.pad(W.float(), (0, pad_c, 0, pad_r))
    rb, cb = Wp.shape[0] // bh, Wp.shape[1] // bw
    B = Wp.reshape(rb, bh, cb, bw).transpose(1, 2)
    Sx = S.float().unsqueeze(-1).unsqueeze(-1)
    out = (B * Sx).transpose(1, 2).reshape(Wp.shape)
    return out[:W.shape[0], :W.shape[1]]

# 按类别抽样比对
groups = collections.defaultdict(list)
for m in packed:
    if ".experts." in m:
        groups["MoE 专家"].append(m)
    elif "self_attn" in m:
        groups["QSA 注意力"].append(m)
    else:
        groups["其它"].append(m)
print({k: len(v) for k, v in groups.items()}, flush=True)

for gname, mods in groups.items():
    print("\n=== %s（抽样 4 个）===" % gname, flush=True)
    for m in mods[:4]:
        # FP8 侧
        fw = m + ".weight"
        fs = m + ".weight_scale_inv"
        if fw not in fwm or fs not in fwm:
            print("  %-62s FP8 源无此张量（可能是未量化层）" % m[-60:], flush=True)
            continue
        Wf = load(FP8, fwm, fw)
        Sf = load(FP8, fwm, fs)
        ref = dequant_fp8(Wf, Sf)
        # W4A16 侧
        P = load(W4, wwm, m + ".weight_packed")
        Sc = load(W4, wwm, m + ".weight_scale")
        Sh = load(W4, wwm, m + ".weight_shape")
        got = dequant_int4(P, Sc, Sh.tolist())
        if got.shape != ref.shape:
            print("  %-62s 形状不符 %s vs %s" % (m[-60:], tuple(got.shape), tuple(ref.shape)), flush=True)
            continue
        err = (got - ref).abs().mean().item()
        rel = err / max(ref.abs().mean().item(), 1e-9)
        corr = torch.corrcoef(torch.stack([got.flatten()[:20000], ref.flatten()[:20000]]))[0, 1].item()
        flag = "  <== 异常" if (rel > 0.5 or corr < 0.8) else ""
        print("  %-62s rel=%.3f corr=%.4f%s" % (m[-60:], rel, corr, flag), flush=True)

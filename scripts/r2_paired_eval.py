#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen4-35B-A3B vs Qwen3.8-27B · runtime_only2 三查管线配对评测
================================================================

🔴 方法论（来自 scan-25g-4090/sec35_data.json 的血泪教训，务必先读）：
  ① 跨臂差异必须配「同腿底噪」：同配置重跑两次的差异 = 底噪。
     实测 27B 同配置重跑：命中 3→3 / 码不符 7→5 / 漏报 12→14
     ⇒ 「漏报差」是抖动最敏感的指标，不能作为任何改动的判据。
  ② 纯噪声 16% · 信号 20% ⇒ 同量级 ⇒ 单次真实链路 A/B 不可信。
  ③ 干预效果要用配对口径：同一批帧 + 同一批裁剪 + 只换模型。

本脚本的设计：
  - 每条 clip 跑 N 轮（N≥2），模型内先算自己的 run-to-run 抖动（= 底噪）
  - 报告「模型间差异」时，必须同时给出「各自底噪」；差异 < 底噪 ⇒ 判「不可分辨」
  - 不报「Qwen4 比 27B 好 X 片」，只报「差异 X 片 vs 底噪 Y 片 ⇒ 可分辨/不可分辨」

用法：
  python3 r2_paired_eval.py --clips <tsv> --arms qwen4,27b --rounds 2 \
      --out /data/q4eval/paired.json
"""
import argparse, json, os, subprocess, sys, time, glob, shutil
from pathlib import Path

R2_ROOT = "/data/site_data"
PY = "/data/py312/bin/python3.12"

# 两个臂的端点（都在 s169 本机回环）
ARMS = {
    "qwen4": {
        "base": "http://127.0.0.1:8096/v1",
        "model": "qwen4-35b-a3b",
        "key": "<LOCAL-API-KEY>",
    },
    "27b": {
        "base": "http://127.0.0.1:8086/v1",
        "model": "qwen3.8-27b",
        "key": "oYyvjE8TWxA_6E9sUOxFUewWfPe9v3FQqb1Hg2-Ark8",
    },
    # qwen4 关思考臂：同端点同模型，靠 LLM_THINKING_OFF_MODELS 让 r2 发
    # chat_template_kwargs.enable_thinking=False（模型名含 qwen4 即命中）
    "q4nt": {
        "base": "http://127.0.0.1:8096/v1",
        "model": "qwen4-35b-a3b",   # 复用已起的 served-model-name，不重启服务
        "key": "<LOCAL-API-KEY>",
    },
}

BASE_ENV = {
    "R2_LLM_MAX_TOKENS": "4096",       # 🔴 必须 ≤ 端点 max_model_len，否则每次 400 → 假安全
    "R2_LLM_MAX_INFLIGHT": "8",
    "R2_JEV_HOST": "127.0.0.1",
    "R2_JEV_PORT": "8886",
    "LLM_REASONING_EFFORT": "off",     # 🔴 27B 上思考不是瓶颈，别开
    "SAM_READ_TIMEOUT": "120",
    "R2_IMAGE_MAX_SIDE": "0",           # 不缩放（与 11-23 标定一致）
    "RT_CAPTURE_IO": "1",              # 抓 calls.jsonl 才能看谁慢
    # 白名单扩到 qwen4：off 档下走 _is_local_thinkoff → enable_thinking=False
    "LLM_REASONING_EFFORT_MODELS": "glm,qwen3.8,qwen4,deepseek",
    "LLM_THINKING_OFF_MODELS": "qwen3.8-27b,qwen3.8-9b,qwen3.5-9b,nvfp4,gguf,qwen4-35b-a3b",
}


def run_one(clip, arm, round_idx, outdir, interval, max_samples):
    """跑一条 clip 的一个臂的一轮。返回 (rc, 报告路径, 墙钟)。"""
    a = ARMS[arm]
    od = Path(outdir) / f"{arm}_r{round_idx}"
    od.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(BASE_ENV)
    env["LLM_API_KEY"] = a["key"]
    env["RT_CAPTURE_DIR"] = str(od / "_io_capture")

    cmd = [
        PY, "-m", "runtime_only2.main",
        "--mp4", clip,
        "--output-dir", str(od),
        "--strategy", "interval", "--interval", str(interval),
        "--llm-base-url", a["base"], "--llm-model", a["model"],
        "--sam-api", "http://127.0.0.1:31900/segment",
        "--pose-api", "http://127.0.0.1:8001/detect",
        "--no-export-video",
    ]
    if max_samples:
        cmd += ["--max-samples", str(max_samples)]

    t0 = time.time()
    p = subprocess.run(cmd, cwd=R2_ROOT, env=env,
                       capture_output=True, text=True, timeout=1800)
    wall = time.time() - t0
    return p.returncode, od, wall, (p.stdout or "")[-1500:], (p.stderr or "")[-800:]


def load_frames(od):
    """读一个输出目录的全部逐帧 JSON。"""
    out = []
    for f in sorted(glob.glob(str(Path(od) / "_frames" / "*.json"))):
        try:
            out.append(json.load(open(f)))
        except Exception:
            pass
    return out


def summarize(frames):
    """把逐帧产物压成一条 clip 的判定摘要。"""
    codes, risks, reasons = [], [], []
    llm_calls = 0
    prescreen_kept = 0
    prescreen_total = 0
    for fr in frames:
        llm = fr.get("llm") or {}
        if llm.get("is_risk"):
            codes.append(llm.get("code") or "")
            risks.append(True)
        else:
            risks.append(False)
        if llm.get("reason"):
            reasons.append(llm["reason"][:80])
        if fr.get("status") == "ok":
            llm_calls += 1
        ps = fr.get("person_prescreen") or []
        prescreen_total += len(ps)
        prescreen_kept += sum(1 for p in ps if p.get("keep"))
    return {
        "n_frames": len(frames),
        "n_ok": llm_calls,
        "n_risk": sum(risks),
        "codes": sorted(set(c for c in codes if c)),
        "reason_head": reasons[:3],
        "prescreen_kept": prescreen_kept,
        "prescreen_total": prescreen_total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True, help="TSV：clip_id<TAB>期望码<TAB>绝对路径")
    ap.add_argument("--arms", default="qwen4,27b")
    ap.add_argument("--rounds", type=int, default=2, help="每臂跑几轮（≥2 才能算底噪）")
    ap.add_argument("--interval", type=float, default=3.0)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟）")
    args = ap.parse_args()

    clips = []
    for line in open(args.clips, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        clips.append({"id": parts[0], "exp": parts[1], "path": parts[2]})
    if args.limit:
        clips = clips[:args.limit]

    arms = [a for a in args.arms.split(",") if a]
    print(f"clips={len(clips)} arms={arms} rounds={args.rounds} interval={args.interval}")

    outroot = Path(args.out).parent / (Path(args.out).stem + "_runs")
    outroot.mkdir(parents=True, exist_ok=True)

    results = {"meta": {"arms": arms, "rounds": args.rounds,
                        "interval": args.interval,
                        "started": time.strftime("%Y-%m-%d %H:%M:%S")},
               "clips": []}

    for ci, c in enumerate(clips, 1):
        entry = {"id": c["id"], "exp": c["exp"], "path": c["path"], "runs": {}}
        for arm in arms:
            entry["runs"][arm] = []
        print(f"\n[{ci}/{len(clips)}] {c['id']}  期望={c['exp']}")
        for arm in arms:
            for r in range(args.rounds):
                rc, od, wall, so, se = run_one(
                    c["path"], arm, r, outroot / c["id"], args.interval, args.max_samples)
                frames = load_frames(od) if rc == 0 else []
                s = summarize(frames)
                s.update({"round": r, "rc": rc, "wall_s": round(wall, 1)})
                if rc != 0:
                    s["stderr_tail"] = se[-400:]
                entry["runs"][arm].append(s)
                print(f"   {arm:6s} r{r}: rc={rc} 帧={s['n_frames']} 违规={s['n_risk']} "
                      f"码={s['codes']} 预筛={s['prescreen_kept']}/{s['prescreen_total']} "
                      f"{wall:.0f}s")
        results["clips"].append(entry)
        # 每条 clip 跑完就落盘（防中断丢全部）
        json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=2)

    results["meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(results, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(f"\n→ {args.out}")


if __name__ == "__main__":
    main()

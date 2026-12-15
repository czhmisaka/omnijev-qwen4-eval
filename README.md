# OmniJev 场景：Qwen4-35B-A3B 替换 27B 的配对评测

工业安全视频告警管线（内部代号 OmniJev/r2：Pose → 视觉大模型复核 → 规则聚合）里，
把复核端的 **Qwen3.5-27B** 换成 **Qwen4-35B-A3B-FP8**（同为 4090 单卡 vLLM）是否可行 —— 本仓库是那次的评测 harness 与结果。

> 结论先行：**可以替换，且更好**。真违规稳定命中 4/5 vs 3/5，误报组稳定再报警 0/5 vs 1/5，
> 推理吞吐约 2.5×。原始视频帧（13k 张现场监控）未开源，路径已脱敏；结果 JSON 中的模型理由文本不含可识别信息。

## 评测设计（2026-12-05）

- 数据集：10 个真实告警片段 —— 5 个 `risk_TP-*`（已确认真违规）+ 5 个 `safe_FP-*`（已确认误报）。
- 三臂：`q4`（Qwen4 thinking on）、`q4nt`（Qwen4 thinking off）、`27b`；**同一管线、同一帧输入**，逐 clip × **3 轮**（测稳定性）。
- 判定口径（`scripts/analyze3.py`）：**稳定命中 = 3 轮中 ≥2 轮报警**。
- 管线按 3s 间隔抽帧复核；报警码表见管线（#6 登高 / #13 面罩 / #14 双钩 …）。

## 结果（实测，可从 `results/paired_full.json` + `paired_nt*.json` 复算）

| 稳定口径（≥2/3 轮报警） | Qwen4-35B (thinking off) | Qwen3.5-27B |
|---|---|---|
| 真违规组命中 | **4 / 5** | 3 / 5 |
| 误报组再报警 | **0 / 5** | 1 / 5 |

逐 clip 明细（n_risk = 该轮报警次数，[r0,r1,r2]）：

```
risk_TP-0006   confirmed    q4-off [5,5,5]   27b [10,10,10]
risk_TP-0007   confirmed    q4-off [5,5,5]   27b [10,10,10]
risk_TP-0008   confirmed    q4-off [1,0,1]   27b [1,1,1]
risk_TP-0009   confirmed    q4-off [0,0,0]   27b [0,0,0]     ← 双方都漏（该 clip 现场证据不足）
risk_TP-0016   confirmed    q4-off [4,2,3]   27b [0,0,0]     ← Qwen4 找回了 27B 漏掉的 #14 双钩
safe_FP-0005   false-alarm  q4-off [0,0,0]   27b [0,1,0]
safe_FP-0007   false-alarm  q4-off [0,0,0]   27b [0,0,0]
safe_FP-0009   false-alarm  q4-off [0,0,0]   27b [0,0,0]
safe_FP-0014   false-alarm  q4-off [0,0,0]   27b [0,0,0]
safe_FP-0051   false-alarm  q4-off [0,0,0]   27b [2,2,2]     ← 27B 稳定误报，Qwen4 稳定不报
```

⚠️ 边界：n=10 clip、3 轮，样本小；`q4-think` 臂只有 1 轮（无稳定性底噪），不参与上表对比。
结论是方向性的：Qwen4 在本场景**不差于且多数点上优于** 27B；`risk_TP-0016` 一例说明差距来源是**证据理解**而非管线。

## 性能（同机各占一张 RTX 4090，thinking off 对齐口径，实测）

| 指标 | Qwen4-35B-A3B | Qwen3.5-27B |
|---|---|---|
| decode | 154–167 tok/s | 61–63 tok/s |
| 并发 c=8 聚合 | 504 tok/s | 301 tok/s |
| prefill(9K) | 5309 tok/s | 2804 tok/s |
| 管线逐调用 p50 | 1.7 s | 2.9 s |

Qwen4 是 A3B（256 专家取 8），35B 总参、约 3B 激活 —— 吞吐优势主要来自架构。

## 在 4090 上跑 Qwen4-35B-FP8 的坑（都实际踩过，见 `scripts/q4_serve.sh`）

- ModelScope 包把 `chat_template.jinja`/`tokenizer.json` 放在 `tokenizer-compat/`，**必须拷到模型根**（否则 400）。
- `--kv-cache-dtype nvfp4` 在 Ada（SM89）被拒 ⇒ 用 `fp8_e4m3`。
- 不带 `--enable-auto-tool-choice --tool-call-parser` 时**请求带 tools 直接 400**。
- 网关（shim）负责 `max_completion_tokens→max_tokens` 等兼容改写；引擎只绑 127.0.0.1。
- 所有 key 已替换为 `<LOCAL-API-KEY>`。

## 目录

```
scripts/   评测 harness：r2_paired_eval.py（配对跑）、analyze*.py（口径）、
           fullbench/bench_24g/ladder32/quant_*（部署与量化试验）、q4_serve.sh（启动参数）
results/   聚合结果：paired_*.json（三臂逐 clip×轮）、text_q4_*.json、vision_battery.json、
           *_runs/（逐 clip 的 report_*.json，管线侧结论与理由文本；不含图像）
```

## 复现说明

- 管线本体（检测/聚合）与原始片段不在本仓库（私有数据）。`r2_paired_eval.py` 里的管线调用点
  指向脱敏路径 `/data/site-clips/`；在本机重跑需要自备管线服务（Pose/SAM/LLM 端点见 report json 的 config）。
- `python3 scripts/analyze3.py`（改一下 P= 路径到 `results/`）即可复算上表。

## 隐私

原始监控帧（≈13,451 张）与视频**未上传**；结果 JSON 中的位置/项目名已脱敏（`site_data`）。

---

## 引用（被替换对象的出处）

本评测所在的复核环节使用 **OmniJev** —— 面向工业安全判识（JEV）的视觉小模型（Qwen3.5-2B 底座 + 决策适配器）：

- OmniJev 代码与发布：<https://github.com/tinnel123666888/OmniJev>（v1.1）
- 权重（我们管线所用）：<https://huggingface.co/tinnel123/OmniJev-2B>（本地锚定 adapter commit `52838b37003f`，base `Qwen/Qwen3.5-2B`）

⚠️ 撞名提示：HuggingFace/GitHub 上另有一个新加坡团队的 `OmniJev/OneJev` 项目与本管线**无关**（零血缘，已逐文件核对）。

对照臂的两个通用 VLM 均来自 Qwen 团队（<https://huggingface.co/Qwen>）：Qwen3.5-27B 与 Qwen4-35B-A3B（FP8 量化为本地自做）。
Serving 使用 vLLM（<https://github.com/vllm-project/vllm>）。

## 致谢

- 感谢 **OmniJev 作者 Tianrun Xu**（`tinnel123666888`）开源了模型、训练配方与 v1.1 评测报告 ——
  本仓库的三臂对照正是在「OmniJev 小模型 / 27B 通用大模型 / Qwen4-35B」这条取舍线上做决策的延伸。
- 感谢社区第三方评测工作台 `shapsider/OmniJev` 的独立对照数据（与我们结论方向一致）。
- 评测数据为工业现场安全视频，因隐私未随仓库发布；结果 JSON 已脱敏（无人员/公司标识）。

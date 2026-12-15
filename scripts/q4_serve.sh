#!/bin/bash
# s169 GPU3: Qwen4-35B-A3B FP8 on vLLM nightly (0.35.0rc1.dev259)
# FP8 权重 39.7GB + 20.5GB N-gram 表（vLLM 放主机内存）+ FP8 KV cache
# 🔴 architectures 已从 Qwen4MoeForConditionalGeneration 改成 Qwen4ExpForConditionalGeneration
#    （vLLM nightly 只注册了 Qwen4Exp*；config.json.orig 是原文件）
#
# 2026-12-09 变更（为接入本机 DSH）：
#   + --enable-auto-tool-choice --tool-call-parser qwen3_xml
#     没有这两个参数时，只要请求带 tools，vLLM 直接 400：
#       "auto tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set"
#     DSH 每轮必带工具 schema ⇒ 不开就完全没法用。
#     为什么是 qwen3_xml 而不是 qwen4：本 nightly 没有 qwen4 解析器
#     （注册表只有 qwen3_coder / qwen3_json / qwen3_xml 等，见 tool_parsers/__init__.py）。
#     Qwen4 的模板吐的是 <function=NAME><parameter=X>值</parameter></function>，
#     与 qwen3_xml 语法一致（且 vllm/parser/qwen3.py 里有「无 <tool_call> 包裹」的
#     fallback 分支：CONTENT + FUNC_PREFIX → TOOL_NAME）。已离线实测解析成功。
#   + --reasoning-parser qwen3：把 <think>…</think> 的思考内容拆到 reasoning_content，
#     否则思考会混进 content，DSH 显示正文时全是思考过程。
#   - 对外不绑 0.0.0.0：引擎只绑 127.0.0.1，由 qwen4-shim 网关（0.0.0.0:8097）
#     统一做 Bearer 鉴权（与同机 27B 的 llama27b-shim 同一套模式）。
export CUDA_VISIBLE_DEVICES=3
V=/data/venvs/vllm-qwen4
M=/data/models/Qwen4-35B-A3B-FP8

exec "$V/bin/vllm" serve "$M" \
  --host 127.0.0.1 --port 8096 \
  --served-model-name qwen4-35b-a3b qwen4-35b-a3b-fp8 \
  --api-key <LOCAL-API-KEY> \
  --trust-remote-code \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 32 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8_e4m3 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'

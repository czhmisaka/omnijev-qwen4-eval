#!/usr/bin/env python3
# 给 r2_paired_eval.py 打补丁：新增 q4nt（qwen4 关思考）臂 + 扩两个白名单 env
p = "/data/q4eval/r2_paired_eval.py"
s = open(p).read()

anchor = '''    "27b": {
        "base": "http://127.0.0.1:8086/v1",
        "model": "qwen3.8-27b",
        "key": "oYyvjE8TWxA_6E9sUOxFUewWfPe9v3FQqb1Hg2-Ark8",
    },
}'''
new_arm = '''    "27b": {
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
}'''
assert anchor in s, "锚点 1 没找到"
s = s.replace(anchor, new_arm)

env_anchor = '''    "RT_CAPTURE_IO": "1",              # 抓 calls.jsonl 才能看谁慢
}'''
env_new = '''    "RT_CAPTURE_IO": "1",              # 抓 calls.jsonl 才能看谁慢
    # 白名单扩到 qwen4：off 档下走 _is_local_thinkoff → enable_thinking=False
    "LLM_REASONING_EFFORT_MODELS": "glm,qwen3.8,qwen4,deepseek",
    "LLM_THINKING_OFF_MODELS": "qwen3.8-27b,qwen3.8-9b,qwen3.5-9b,nvfp4,gguf,qwen4-35b-a3b",
}'''
assert env_anchor in s, "锚点 2 没找到"
s = s.replace(env_anchor, env_new)

open(p, "w").write(s)
print("PATCH_OK")

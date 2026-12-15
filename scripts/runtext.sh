#!/bin/bash
for m in off on; do
  /data/py312/bin/python3.12 /data/eval.py --base http://127.0.0.1:8096/v1 --key <LOCAL-API-KEY> --model qwen4-35b-a3b --label qwen4-fp8-$m --out /data/q4eval/text_q4_$m.json --max-model-len 32768 --thinking $m --skip throughput,concurrency >> /data/q4eval/text_suites.log 2>&1
done
echo ALLTEXT_DONE >> /data/q4eval/text_suites.log

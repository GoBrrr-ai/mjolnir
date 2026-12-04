# Thor-tuned Triton fused-MoE tables

The Dockerfile copies every `*.json` here into vLLM's built-in
`model_executor/layers/fused_moe/configs/` folder, which ships no `sm_110`
tables. vLLM reads a table from `VLLM_TUNED_CONFIG_FOLDER` first (the CLI
mounts `<data>/kernels-cache` there), so a locally tuned table still wins.

| table | model | tuned with |
|---|---|---|
| `E=256,N=512,device_name=NVIDIA_Thor,dtype=fp8_w8a8,block_shape=[128,128].json` | `Qwen/Qwen4-35B-A3B-FP8` routed experts (block-FP8, top-8) | `docker/vllm-thor/qwen4-moe-ab/tune_fused_moe_thor.py` for M = 1–64 (decode and verify); M ≥ 96 keeps vLLM's default tiles (the tuned M=64 tiles were slower for prefill) |

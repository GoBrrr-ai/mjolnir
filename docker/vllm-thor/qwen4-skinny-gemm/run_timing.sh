#!/bin/bash
# Skinny-GEMM microbench timing on Thor under thor.lock; drops caches after.
set -u
cd ~/thor-lab/qwen4/skinny
exec 9>~/thor-lab/thor.lock
echo "waiting for lock $(date)"
flock 9
while docker ps --format "{{.Names}}" | grep -q skinny-precompile; do sleep 10; done
echo "lock held $(date)"
docker ps --format '{{.Names}} {{.Status}}' > timing-docker-ps.txt
IMG=narandill/mjolnir-vllm:v0.35.0rc0.dev-qwen4-all
run() { local n=$1; shift; docker run --rm --name skinny-time-$n -v $PWD:/k -e TRITON_CACHE_DIR=/k/.triton --entrypoint python3 $IMG "$@"; }
run fp8 /k/bench_fp8.py --time --shapes hc_down,mix_down,sh_gu,sh_down --ms 1,2,4,8,16 > out_fp8.txt 2>&1
run mx /k/bench_mxfp8.py --time --ms 1,2,4,8,16 > out_mx.txt 2>&1
sudo -n sync; sudo -n sysctl -w vm.drop_caches=3
echo "done $(date)"

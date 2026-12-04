#!/bin/bash
# Skinny-GEMM serving A/B on FP8_SFP8_DFLASH2_FG + adaptive verify. Runs while the
# caller's lock holder (skinny/HOLD) owns thor.lock. Leaves the fastest c1 config up.
set -u
R=$HOME/mjolnir-run; Q=$HOME/thor-lab/qwen4; W=$HOME/thor-lab/inkling-moe; M=Qwen/Qwen4-35B-A3B
SK=narandill/mjolnir-vllm:v0.35.0rc0.dev-qwen4-skinny; DF=narandill/mjolnir-vllm:v0.35.0rc0.dev-qwen4-df
cli() { docker run --rm --network host --runtime runc -e NVIDIA_VISIBLE_DEVICES=void -v $Q:/q -v $W:/w:ro -e MODEL=$M python:3.12-slim "$@"; }
dropc() { sudo -n sync; sudo -n sysctl -w vm.drop_caches=3 >/dev/null; }
down() { docker stop -t 30 mjolnir-vllm >/dev/null 2>&1; docker rm -f mjolnir-vllm >/dev/null 2>&1; dropc; }
c1() { python3 -c "import json,sys;print(json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])['mean_decode_tps'])" "$1" 2>/dev/null || echo 0; }
serve() { local img=$1 lab=$2; shift 2; down; echo "[$(date +%T)] serve $lab $img $*"
  ( cd $R && ./qwen4.sh serve up --model $M --config FP8_SFP8_DFLASH2_FG --image $img --env HF_HUB_OFFLINE=1 \
      --env MJOLNIR_ADAPTIVE_VERIFY=1 --env VLLM_MOE_SKIP_PADDING=1 "$@" -- --max-num-seqs 4 ) > $Q/$lab-serve.log 2>&1
  local rc=$?; docker logs mjolnir-vllm > $Q/$lab-vllm.log 2>&1
  if [ $rc -ne 0 ] || ! curl -sf localhost:6001/v1/models >/dev/null; then echo "[$(date +%T)] SERVE FAILED $lab rc=$rc"; down; return 1; fi
  echo "[$(date +%T)] UP $lab"; grep -h "skinny-gemm" $Q/$lab-vllm.log | cut -c1-250 | head -2; }
measure() { local lab=$1
  cli python3 -I /q/greedy.py http://127.0.0.1:6001 $M /q/greedy-$lab.json > /dev/null 2>&1
  cli python3 -I -c "import json;a=json.load(open('/q/greedy-df-av.json'));b=json.load(open('/q/greedy-$lab.json'));print('greedy equal to df-av:',[x==y for x,y in zip(a,b)])"
  for c in 1 2 4; do cli python3 -I /w/quick_decode.py http://127.0.0.1:6001 512 0 $c > $Q/$lab-c$c.txt 2>&1; echo "[$(date +%T)] $lab c$c: $(tail -1 $Q/$lab-c$c.txt)"; done; }
best=base; bv=90.0
if serve $SK sk-hc --env QWEN4EXP_SKINNY_GEMM=hc_down,hc_up; then measure sk-hc; v=$(c1 $Q/sk-hc-c1.txt); python3 -c "import sys;sys.exit(0 if $v>$bv else 1)" && { best=sk-hc; bv=$v; }; fi
if [ "${SHARED:-1}" = 1 ] && serve $SK sk-sh --env QWEN4EXP_SKINNY_GEMM=hc_down,hc_up,shared; then measure sk-sh; v=$(c1 $Q/sk-sh-c1.txt); python3 -c "import sys;sys.exit(0 if $v>$bv else 1)" && { best=sk-sh; bv=$v; }; fi
echo "[$(date +%T)] BEST c1: $best ($bv tok/s)"
case $best in
  sk-sh) echo "keeping sk-sh up" ;;
  sk-hc) serve $SK final --env QWEN4EXP_SKINNY_GEMM=hc_down,hc_up ;;
  base)  serve $DF final ;;
esac
echo "[$(date +%T)] AB DONE ($best up on :6001)"

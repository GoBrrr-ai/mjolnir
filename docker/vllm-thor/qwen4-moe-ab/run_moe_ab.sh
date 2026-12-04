#!/bin/bash
# Qwen4-35B-A3B-FP8 routed-expert backend A/B on Thor (sm_110). Runs on Thor, as the
# Thor user, from a copy of this directory (e.g. ~/thor-lab/qwen4-moe-ab). Every GPU
# step holds ~/thor-lab/thor.lock; nothing here runs while another job holds it.
#
#   ./run_moe_ab.sh tune [--quick] [--prefill] [--batch-sizes 1 2 4 8]   Triton tuning -> $OUT/tuned/
#   ./run_moe_ab.sh bench [--m 1 2 4 8] [--arms ...]                     kernel microbench (~3-5 min)
#   ./run_moe_ab.sh serve-ab [arm ...]                                    end-to-end, one server per arm x K
#        arms: triton_default triton_tuned marlin humming   (default: all four)
#        env:  KS="1 3" (MTP K values), CONCS="1 2 4", MAXTOK=512
#
# The serve-ab arms ran on the bring-up MTP config FP8_SFP8 (not shipped); to rerun them,
# point --config at FP8_SFP8_DFLASH2_FG and drop the MTP --speculative-config override.
#
# The tuned JSON is written to $OUT/tuned/, never straight into the live kernels-cache:
# serve-ab installs it into ~/mjolnir-run/data/kernels-cache only for the triton_tuned arm
# and removes it afterwards (a pre-existing file of that name is backed up and restored).
# To adopt it permanently afterwards: cp "$OUT/tuned/$FN" ~/mjolnir-run/data/kernels-cache/
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
IMG=${IMG:-narandill/mjolnir-vllm:v0.35.0rc0.dev-qwen4}
OUT=${OUT:-$HERE/out}
R=$HOME/mjolnir-run
KC=$R/data/kernels-cache
FN='E=256,N=512,device_name=NVIDIA_Thor,dtype=fp8_w8a8,block_shape=[128,128].json'
QD=${QD:-$HOME/thor-lab/inkling-moe/quick_decode.py}
KS=${KS:-1}
CONCS=${CONCS:-1 2 4}
MAXTOK=${MAXTOK:-512}
mkdir -p "$OUT/tuned" "$OUT/home"

lock() { exec 9>"$HOME/thor-lab/thor.lock"; echo "[$(date +%T)] waiting for thor.lock"; flock 9; echo "[$(date +%T)] lock held"; }
dropc() { sudo -n sync; sudo -n sysctl -w vm.drop_caches=3 >/dev/null; }

gpu_py() {  # python3 inside the Mjolnir image with the GPU; this dir at /w (ro), $OUT at /out
  docker run --rm --name qwen4-moe-ab --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all --ipc=host \
    -u "$(id -u):$(id -g)" -e HOME=/out/home -e TRITON_CACHE_DIR=/out/triton-cache \
    -e PYTHONUNBUFFERED=1 -e VLLM_LOGGING_LEVEL=INFO \
    -v "$HERE":/w:ro -v "$OUT":/out --entrypoint python3 "$IMG" "$@"
}

case "${1:-}" in
tune)
  shift; lock; dropc
  gpu_py /w/tune_fused_moe_thor.py --out /out/tuned "$@" 2>&1 | tee -a "$OUT/tune-$(date +%m%d-%H%M).log"
  dropc ;;
bench)
  shift; lock; dropc
  T=(); [ -f "$OUT/tuned/$FN" ] && T=(--tuned "/out/tuned/$FN")
  gpu_py /w/bench_moe_backends.py "${T[@]}" --jsonl /out/bench.jsonl "$@" 2>&1 | tee "$OUT/bench-$(date +%m%d-%H%M).log"
  dropc ;;
serve-ab)
  shift; ARMS=("$@"); [ ${#ARMS[@]} -eq 0 ] && ARMS=(triton_default triton_tuned marlin humming)
  lock
  BK=""; if [ -f "$KC/$FN" ]; then BK="$OUT/kc-backup-$(date +%s).json"; cp -p "$KC/$FN" "$BK"; rm -f "$KC/$FN"; fi
  restore() { rm -f "$KC/$FN"; [ -n "$BK" ] && cp -p "$BK" "$KC/$FN"; }
  trap 'docker stop -t 30 mjolnir-vllm >/dev/null 2>&1; docker rm -f mjolnir-vllm >/dev/null 2>&1; restore; dropc' EXIT
  S="$OUT/serve-ab-$(date +%m%d-%H%M)"; mkdir -p "$S"
  for arm in "${ARMS[@]}"; do
    case $arm in
      triton_default) EXTRA=(); rm -f "$KC/$FN" ;;
      triton_tuned)   EXTRA=(); [ -f "$OUT/tuned/$FN" ] || { echo "no tuned file, skip $arm"; continue; }; cp "$OUT/tuned/$FN" "$KC/$FN" ;;
      marlin|humming) EXTRA=(--moe-backend "$arm"); rm -f "$KC/$FN" ;;
      *) echo "unknown arm $arm"; continue ;;
    esac
    for K in $KS; do
      # the BF16 MTP drafter's MoE has no Marlin/Humming path: keep it on Triton explicitly
      SPEC="{\"method\":\"mtp\",\"num_speculative_tokens\":$K,\"moe_backend\":\"triton\"}"
      tag="$arm-k$K"; dropc
      echo "[$(date +%T)] serve $tag: ${EXTRA[*]:-} spec=$SPEC"
      (cd "$R" && ./qwen4.sh serve up --model Qwen/Qwen4-35B-A3B --config FP8_SFP8 --image "$IMG" --env HF_HUB_OFFLINE=1 \
        -- --max-num-seqs 4 --speculative-config "$SPEC" "${EXTRA[@]}") > "$S/$tag-serve.log" 2>&1
      rc=$?
      docker logs mjolnir-vllm > "$S/$tag-vllm.log" 2>&1
      grep -h -E "Using configuration from .*MoE|Using default MoE config|does not have native support for FP8|humming moe|[Hh]umming|Marlin|moe_backend|MoE backend" "$S/$tag-vllm.log" | sort | uniq -c | head -8
      if [ $rc -ne 0 ] || ! curl -sf localhost:6001/v1/models >/dev/null; then
        echo "[$(date +%T)] SERVE FAILED $tag rc=$rc (see $S/$tag-vllm.log)"; tail -5 "$S/$tag-vllm.log"
      else
        for c in $CONCS; do
          docker run --rm --network host --runtime runc -e NVIDIA_VISIBLE_DEVICES=void -e MODEL=Qwen/Qwen4-35B-A3B \
            -v "$(dirname "$QD")":/qd:ro python:3.12-slim python3 -I "/qd/$(basename "$QD")" http://127.0.0.1:6001 "$MAXTOK" 0 "$c" \
            > "$S/$tag-c$c.txt" 2>&1
          echo "[$(date +%T)] $tag c$c: $(tail -1 "$S/$tag-c$c.txt")" | tee -a "$S/summary.txt"
        done
        docker logs mjolnir-vllm > "$S/$tag-vllm.log" 2>&1
      fi
      docker stop -t 30 mjolnir-vllm >/dev/null 2>&1; docker rm -f mjolnir-vllm >/dev/null 2>&1
    done
  done
  echo "[$(date +%T)] serve-ab done: $S/summary.txt" ;;
*) sed -n '2,16p' "$0"; exit 2 ;;
esac
